# <NOT_REVIEWED>
"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). A caller prices an estimate with the budget's
pricing, reserves it until the call finishes, is refused with
BudgetExceededError before a billable request, and settles from Usage after
the call. The day's totals live in the ledger the budget drives.

A budget is in force for a block of the call path, not held by a model:
cost_budget_scope opens it, and current_cost_budget reads it, so one model
serves concurrent runs that each pay their own.
"""

from __future__ import annotations

import asyncio
import math
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Deque,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

from fairlib.core._wait_out import wait_out
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
    FairlibError,
)
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.interfaces.cost_ledger import AbstractCostLedger
from fairlib.core.interfaces.pricing import Pricing
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    optional_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage

if TYPE_CHECKING:
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus

logger = get_logger(__name__)

_T = TypeVar("_T")

__all__ = [
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "cost_budget_scope",
    "current_cost_budget",
    "require_cost_budget",
]


class BudgetScope(Enum):
    """Which ceiling BudgetExceededError / BudgetExceededEvent names."""

    SESSION = "session"
    DAY = "day"
    EXTERNAL_TOOL = "external_tool"


@dataclass(frozen=True)
class CostRates:
    """The shipped Pricing: one flat USD rate per prompt and per completion token.

    A rate is a finite number of 0 or more, and one of the two is above 0. A free
    model has no rates: its budget takes pricing=None.
    """

    usd_per_prompt_token: float = 0.0
    usd_per_completion_token: float = 0.0

    def __post_init__(self) -> None:
        prompt = optional_float(self.usd_per_prompt_token)
        completion = optional_float(self.usd_per_completion_token)
        if prompt is None or completion is None or prompt < 0.0 or completion < 0.0:
            raise ConfigurationError(
                "CostRates must be finite numbers of 0 or more; got "
                f"{type_name(self.usd_per_prompt_token)} and "
                f"{type_name(self.usd_per_completion_token)}."
            )
        if prompt == 0.0 and completion == 0.0:
            raise ConfigurationError(
                "CostRates of zero charge nothing; a free model has pricing=None "
                "on its CostBudget."
            )

    async def __call__(self, usage: Usage) -> float:
        """The usage's USD at these rates; a count it does not carry is 0.

        Raises:
            ConfigurationError: When a count is not a plain int of 0 or more, since
                Usage does not check its fields, or the charge is too large to state.
        """
        charge = (
            _count_to_price(usage.prompt_tokens, "prompt_tokens")
            * self.usd_per_prompt_token
            + _count_to_price(usage.completion_tokens, "completion_tokens")
            * self.usd_per_completion_token
        )
        if not math.isfinite(charge):
            raise ConfigurationError("CostRates: this usage's charge is too large.")
        return charge


def _count_to_price(count: object, name: str) -> float:
    """A usage's count as the number to multiply: None is 0, and any plain int prices.

    One too large for a float is infinite, which __call__ refuses.
    """
    if count is None:
        return 0.0
    if type(count) is not int or count < 0:
        raise ConfigurationError(
            f"CostRates: {name} must be a plain int of 0 or more; got "
            f"{type_name(count)}."
        )
    try:
        return float(count)
    except OverflowError:
        return math.inf


def require_cost_budget(budget: object) -> Optional[CostBudget]:
    """Return None or a real CostBudget instance, including subclasses.

    Raise ConfigurationError for any other type, without consulting the
    object's __class__ property.
    """
    if budget is None or exact_isinstance(budget, CostBudget):
        return budget
    raise ConfigurationError(
        f"budget must be a CostBudget or None; got {type_name(budget)}"
    )


# The budget every model call the current run causes is charged to.
_RUN_BUDGET: ContextVar[Optional["CostBudget"]] = ContextVar(
    "fairlib_run_cost_budget", default=None
)


def current_cost_budget() -> Optional[CostBudget]:
    """The budget a model call made here is charged to, or None when there is none."""
    return _RUN_BUDGET.get()


@contextmanager
def cost_budget_scope(budget: Optional[CostBudget]) -> Iterator[None]:
    """Charge every model call the block causes to budget.

    SimpleAgent opens this around each run, so nothing on the agent path names
    it; it is for a model call made outside a run. None leaves the enclosing
    budget in force, so a delegated worker with no budget of its own is charged
    to its parent's run, and one with its own is charged to that alone. The
    scope is a context variable: one model serves concurrent runs, and each is
    charged to its own budget. It follows the block's tasks and asyncio.to_thread,
    and is restored on every exit. A thread started without a copy of the context
    (a bare threading.Thread, an executor submit) runs outside the scope.

    Raises:
        ConfigurationError: When budget is neither None nor a CostBudget.
    """
    checked = require_cost_budget(budget)
    if checked is None:
        yield
        return
    token = _RUN_BUDGET.set(checked)
    try:
        yield
    finally:
        _RUN_BUDGET.reset(token)


def _messages_tokens(llm: "ChatModel", messages: Sequence[Message]) -> int:
    """Sum estimate_token_count over message contents; never raises on bad content."""
    total = 0
    for message in messages:
        try:
            content = (
                exact_str(message.text) if exact_isinstance(message, Message) else ""
            )
        except Exception:  # noqa: BLE001 - message is caller data
            content = ""
        try:
            total += int(llm.estimate_token_count(content))
        except Exception:  # noqa: BLE001 - estimator is adapter code
            total += len(content) // 4
    return max(0, total)


class _ProcessLedger(AbstractCostLedger):
    """The day totals of a budget given no ledger, in this process's memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._days: Dict[str, float] = {}

    async def spent(self, day: str) -> float:
        with self._lock:
            return self._days.get(day, 0.0)

    async def reserve(self, day: str, usd: float, ceiling: float) -> Optional[float]:
        with self._lock:
            total = self._days.get(day, 0.0) + usd
            if ceiling > 0.0 and total > ceiling:
                return None
            self._days[day] = total
            return total

    async def apply(self, deltas: Mapping[str, float]) -> Mapping[str, float]:
        with self._lock:
            totals = {
                day: max(0.0, self._days.get(day, 0.0) + delta)
                for day, delta in deltas.items()
            }
            self._days.update(totals)
            return totals


async def _run_to_end(
    call: Callable[[], Awaitable[_T]],
) -> Tuple["asyncio.Task[_T]", bool]:
    """Run call as a task and wait for it to end, whatever happens to the caller.

    It returns the ended task and whether the caller was cancelled meanwhile. No
    cancel of the caller reaches the task, and the contract of what is called bounds
    the wait. What the task did comes back for the caller to account for, and the
    caller raises CancelledError afterward, so the books never depend on where a
    cancel landed. An event loop shutting down cancels the task directly, which
    comes back as the task's failure.
    """

    async def run() -> _T:
        return await call()

    task = asyncio.ensure_future(run())
    return task, await wait_out(task)


def _failure_of(task: "asyncio.Task[Any]") -> Optional[BaseException]:
    """What an ended task raised, or None; the budget itself never cancels one."""
    if task.cancelled():
        return asyncio.CancelledError(
            "cancelled from outside the budget, so its effect is unknown"
        )
    return task.exception()


def _raise_cancelled(failure: Optional[BaseException]) -> NoReturn:
    """End a step whose caller was cancelled; a failure meanwhile is logged and chained."""
    if failure is None or exact_isinstance(failure, asyncio.CancelledError):
        raise asyncio.CancelledError
    logger.warning(
        "A CostBudget step raised while its caller was being cancelled: %s: %s",
        exception_type_name(failure),
        exception_text(failure),
    )
    raise asyncio.CancelledError from failure


def _raise_refusal(failure: BaseException) -> NoReturn:
    """End a failed reserve or read: a ledger's raw failure is ConfigurationError."""
    if exact_isinstance(
        failure, (DayLedgerBusyError, ConfigurationError, asyncio.CancelledError)
    ):
        raise failure
    raise ConfigurationError(
        "a cost ledger raised "
        f"{exception_type_name(failure)}: {exception_text(failure)}"
    ) from failure


def _a_total(answer: object, member: str) -> float:
    """A total a ledger answered, which is a finite number of 0 or more.

    A total too large for a float answers as an infinity, so it is refused here.

    Raises:
        ConfigurationError: When the answer is anything else.
    """
    total = optional_float(answer)
    if total is None or total < 0.0:
        raise ConfigurationError(
            f"a cost ledger's {member} must answer a finite number of 0 or more."
        )
    return total


def _merged(*parts: Mapping[str, float]) -> Dict[str, float]:
    """The parts as one delta per day, so a floor at 0 applies once; 0.0 is no delta."""
    deltas: Dict[str, float] = {}
    for part in parts:
        for day, delta in part.items():
            deltas[day] = deltas.get(day, 0.0) + delta
    return {day: delta for day, delta in deltas.items() if delta != 0.0}


def _charges(deltas: Mapping[str, float]) -> Dict[str, float]:
    """The deltas that add to their day."""
    return {day: delta for day, delta in deltas.items() if delta > 0.0}


def _total_of(totals: object, day: str) -> Optional[float]:
    """A day's total out of an apply's answer; None when the answer does not state it."""
    try:
        return optional_float(totals[day])  # type: ignore[index]
    except Exception:  # noqa: BLE001 - the answer is a plugin's
        return None


def _the_floor_after(floor: float, failure: BaseException) -> float:
    """The floor, logged, for a usage that could not be priced."""
    logger.warning(
        "CostBudget could not price a settled call's usage; charging its floor "
        "of %s USD: %s: %s",
        floor,
        exception_type_name(failure),
        exception_text(failure),
    )
    return floor


class _Applied(NamedTuple):
    """How a write ended.

    totals holds the ledger's answer when it landed, and cancelled says the caller
    was cancelled meanwhile.
    """

    totals: object
    cancelled: bool


class CostBudget:
    """Session and calendar-day USD ceilings with a pre-call gate.

    Attach to an event bus so BudgetExceededEvent is published on ceiling
    crossings. Pass to SimpleAgent, or open cost_budget_scope around a bare
    model call, so ChatModel reserves against the exact transported messages
    before provider I/O, on ainvoke and astream alike. One budget may serve
    several agents and several event loops. gate_before_* is check-only;
    reserve_before_* is the enforced gate and holds headroom until release or
    settle.

    pricing prices a usage (CostRates, or any async callable), and with none the
    budget charges 0, so a ceiling needs one. ledger holds the day's totals, shared
    with whoever else holds it; with none they live in this budget, for this
    process. The constructor does no I/O, so a ledger that cannot be trusted is
    refused at the first step.

    A step runs to its end whatever happens to its caller: money is charged at most
    once, and a hold goes back on every path. It waits out a ledger or pricing call
    under a cancel, which it raises once that call has ended, and it cancels nothing.
    An event loop shutting down may cancel a ledger call, whose outcome is then
    unknown, so the budget never writes it again. An amount a step is handed that
    is no finite number of 0 or more is refused with ConfigurationError. What it
    hands a ledger is finite and of 0 or more where the contract says so, and what
    a ledger answers is checked. Money not yet on the ledger counts in every figure
    and gate: a charge at once, a release once it has landed.

    A reserve or a read that the ledger refuses reaches the caller. A settle or
    release accounts for a call that has already ended, so it never fails that
    call, and session spend advances by the charge whatever the ledger does. A busy
    ledger leaves its deltas with the budget, which writes them before the next
    reserve and with the next write. Any other failure of the write, a cancel
    included, is logged, its deltas are dropped, and the next reserve refuses until
    the ledger can be read. A reserve cancelled so takes its hold back in this budget
    and undoes nothing on the ledger: a hold that landed stays on the day, since the
    undo of one that never landed would take another's money.

    session_spent_usd, reserved_usd and attach read a short lock never held across
    an await, and show the figures of the last step that ended. A reserve's hold
    counts from before its ledger call, so a concurrent reserve can be refused for
    a hold that is then handed back.
    """

    def __init__(
        self,
        *,
        session_usd_ceiling: float = 0.0,
        day_usd_ceiling: float = 0.0,
        pricing: Optional[Pricing] = None,
        ledger: Optional[AbstractCostLedger] = None,
        estimated_completion_tokens: int = 0,
        events: Optional["AgentEventBus"] = None,
    ) -> None:
        session_ceiling = self._finite_usd(
            session_usd_ceiling, what="session_usd_ceiling"
        )
        day_ceiling = self._finite_usd(day_usd_ceiling, what="day_usd_ceiling")
        if session_ceiling < 0 or day_ceiling < 0:
            raise ConfigurationError(
                "budget ceilings must be >= 0 (0 means unlimited)."
            )
        if pricing is not None and not callable(pricing):
            raise ConfigurationError(
                f"pricing must be an async callable or None; got {type_name(pricing)}"
            )
        # A finite USD ceiling that nothing prices never fires: refuse that silent
        # no-op rather than advertise spend protection that cannot work.
        if (session_ceiling > 0.0 or day_ceiling > 0.0) and pricing is None:
            raise ConfigurationError(
                "A finite session_usd_ceiling or day_usd_ceiling requires a pricing."
            )
        if ledger is not None and not exact_isinstance(ledger, AbstractCostLedger):
            raise ConfigurationError(
                f"ledger must be an AbstractCostLedger or None; got {type_name(ledger)}"
            )
        self._session_ceiling = session_ceiling
        self._day_ceiling = day_ceiling
        self._pricing = pricing
        self._ledger: AbstractCostLedger = (
            ledger if ledger is not None else _ProcessLedger()
        )
        self._estimated_completion_tokens = exact_int(
            estimated_completion_tokens, "CostBudget estimated_completion_tokens"
        )
        # Guards every figure below and is never held across an await.
        self._lock = threading.Lock()
        self._session_spent = 0.0
        self._reserved = 0.0
        # FIFO holds the ledger has answered, tagged with the UTC day that received them.
        self._holds: Deque[Tuple[str, float]] = deque()
        # Reserves counted in _reserved whose ledger call has not ended.
        self._holds_landing = 0
        # Settles and releases whose holds have left _holds and not yet _reserved.
        self._handing_back = 0
        # Deltas a busy ledger could not take, written before the next reserve.
        self._pending_day_deltas: Dict[str, float] = {}
        # The charges of the writes running now, in neither of the figures above.
        self._writing_day_usd: Dict[str, float] = {}
        self._writes_running = 0
        self._day_key = utc_day_key()
        self._session_crossed = False
        self._day_crossed = False
        # A settle's or release's write failed: keep paid replies, refuse next reserve.
        self._ledger_unusable = False
        # Weak set of emitter buses; shared/factory-reused budgets must not pin agents.
        self._attachments: "weakref.WeakSet[AgentEventBus]" = weakref.WeakSet()
        if events is not None:
            self.attach(events)

    def is_unbounded(self) -> bool:
        """True when neither session nor day ceiling gates spend (0 = unlimited)."""
        return self._session_ceiling <= 0.0 and self._day_ceiling <= 0.0

    @classmethod
    def from_settings(cls, *, events: Optional["AgentEventBus"] = None) -> "CostBudget":
        """Build from limits.budget.*; all ceilings default to unlimited (0)."""
        from fairlib.core.config import settings

        budget = settings.limits.budget
        prompt_rate = budget.usd_per_prompt_token
        completion_rate = budget.usd_per_completion_token
        return cls(
            session_usd_ceiling=budget.session_usd_ceiling,
            day_usd_ceiling=budget.day_usd_ceiling,
            pricing=CostRates(
                usd_per_prompt_token=prompt_rate,
                usd_per_completion_token=completion_rate,
            )
            if prompt_rate or completion_rate
            else None,
            ledger=FileCostLedger(budget.day_ledger_path)
            if budget.day_ledger_path
            else None,
            estimated_completion_tokens=budget.estimated_completion_tokens,
            events=events,
        )

    @property
    def session_spent_usd(self) -> float:
        with self._lock:
            return self._session_spent

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved

    async def day_spent_usd(self) -> float:
        """Today's total: the ledger's, holds included, and what this budget has unwritten."""
        today = utc_day_key()
        with self._lock:
            self._roll_day_locked(today)
        return await self._day_figure(today)

    def attach(self, events: "AgentEventBus") -> None:
        """Register a bus so BudgetExceededEvent is published on crossings.

        Re-attach of a known bus is a no-op. A second distinct bus adds another
        emitter so a factory-shared CostBudget can emit on every agent's bus
        without replacing the caller's. Buses are held weakly so build-per-request
        reuse does not pin dead agent buses.
        """
        with self._lock:
            self._attachments.add(events)

    async def cost_usd(
        self, usage: Optional[Usage], *, floor_usd: float = 0.0
    ) -> float:
        """What a call that has ended is charged: its usage's price, or floor_usd.

        The floor is the charge of a usage with no token count, and, logged, of one
        that cannot be priced. A budget with no pricing prices at 0.

        Raises:
            ConfigurationError: When floor_usd is no finite number of 0 or more.
        """
        floor = self._require_finite_usd(floor_usd, what="cost_usd")
        if not exact_isinstance(usage, Usage) or all(
            count is None or (type(count) is int and count == 0)
            for count in (usage.prompt_tokens, usage.completion_tokens)
        ):
            return floor
        try:
            return await self._price(usage)
        except Exception as exc:  # noqa: BLE001 - the call being charged has ended
            return _the_floor_after(floor, exc)

    async def _price(self, usage: Usage) -> float:
        """What the pricing answers for usage, for an estimate that may refuse.

        Raises:
            FairlibError: What the pricing refused with.
            ConfigurationError: When the pricing raises anything else, or answers
                other than a finite number of 0 or more.
        """
        pricing = self._pricing
        if pricing is None:
            return 0.0
        task, cancelled = await _run_to_end(lambda: pricing(usage))
        failure = _failure_of(task)
        if cancelled:
            _raise_cancelled(failure)
        if failure is not None:
            if exact_isinstance(failure, FairlibError) or not exact_isinstance(
                failure, Exception
            ):
                raise failure
            raise ConfigurationError(
                f"CostBudget pricing raised {exception_type_name(failure)}: "
                f"{exception_text(failure)}"
            ) from failure
        price = optional_float(task.result())
        if price is None or price < 0.0:
            raise ConfigurationError(
                "CostBudget pricing must answer a finite number of USD of 0 or more."
            )
        return price

    async def estimate_call_usd(
        self,
        llm: "ChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> float:
        """Pre-call estimate: the pricing's answer for the messages' tokens on this model.

        The usage it prices carries the model's name, so a pricing can route, and
        the completion_tokens given, or the budget's estimated_completion_tokens.

        Raises:
            ConfigurationError: When llm is not a ChatModel.
        """
        # chat_model imports this module for current_cost_budget.
        from fairlib.core.chat_model import checked_chat_model

        checked_chat_model(llm, "CostBudget")
        if self._pricing is None:
            return 0.0
        completion = (
            self._estimated_completion_tokens
            if completion_tokens is None
            else exact_int(completion_tokens, "CostBudget completion_tokens")
        )
        return await self._price(
            Usage(
                prompt_tokens=_messages_tokens(llm, messages),
                completion_tokens=completion,
                model=_model_name(llm),
            )
        )

    async def gate_before_call(self, estimated_usd: float) -> None:
        """Check-only refuse when estimate would cross a ceiling; does not reserve.

        Advisory only: reserve_before_call is the enforced gate.
        """
        await self._gate(
            self._require_finite_usd(estimated_usd, what="gate_before_call")
        )

    async def gate_before_model(
        self,
        llm: "ChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> None:
        """Estimate the next model call and check ceilings without reserving."""
        await self._gate(
            await self.estimate_call_usd(
                llm, messages, completion_tokens=completion_tokens
            )
        )

    async def reserve_before_call(self, estimated_usd: float) -> float:
        """Reserve estimate against session/day ceilings; return reserved USD.

        The ledger holds the estimate, so whoever shares it sees in-flight
        headroom. A hold orphaned by a crash stays in the day's total, since only
        the budget that took it can hand it back.
        """
        return await self._reserve(
            self._require_finite_usd(estimated_usd, what="reserve_before_call")
        )

    async def reserve_before_model(
        self,
        llm: "ChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> float:
        """Estimate transported messages and reserve that USD."""
        return await self._reserve(
            await self.estimate_call_usd(
                llm, messages, completion_tokens=completion_tokens
            )
        )

    async def release_reservation(self, estimated_usd: float) -> None:
        """Drop a prior reserve (call failed before settle)."""
        amount = self._require_finite_usd(estimated_usd, what="release_reservation")
        await self._account(amount, 0.0, "release")

    async def settle_usage(
        self, usage: Optional[Usage], *, floor_usd: float = 0.0
    ) -> None:
        """Add actual provider usage to session and day spend.

        Missing or unusable usage (None, token-less, or zero tokens) charges
        floor_usd (the reserved estimate) so a completed billable call never
        settles as silent $0, and so does a usage that cannot be priced.
        """
        floor = self._require_finite_usd(floor_usd, what="settle_usage")
        await self._settle(0.0, usage, floor)

    async def consume_reservation(
        self, reserved_usd: float, usage: Optional[Usage]
    ) -> None:
        """Atomically convert a prior reserve into spend (closes the race window).

        Missing or unusable usage, or one that cannot be priced, charges the
        reserved estimate (floor). Day-ledger provisionals are undone on the day
        that received them; actual spend lands on the current UTC day. Post-spend
        ceiling cross emits and marks crossed without raising so successful replies
        are not discarded.
        """
        reserve = self._require_finite_usd(reserved_usd, what="consume_reservation")
        await self._settle(reserve, usage, reserve)

    async def settle_usd(self, usd: float) -> None:
        """Add a USD amount of 0 or more to the ledgers; mark hard-stop if crossed.

        Crossing a ceiling emits BudgetExceededEvent and sets the crossed
        flag, but does not raise: callers that already hold paid output must
        keep it. The next gate_before_call / reserve_before_call refuses.
        A negative or non-finite amount raises, so inf cannot permanently lock
        the budget and NaN or a negative cannot settle as a silent $0.
        """
        await self._account(
            0.0, self._require_finite_usd(usd, what="settle_usd"), "settle"
        )

    async def _settle(
        self, reserve: float, usage: Optional[Usage], floor: float
    ) -> None:
        """Hand back reserve and charge what the usage costs, in one write."""
        amount, cancelled = await self._settled_charge(usage, floor)
        await self._account(reserve, amount, "settle", cancelled=cancelled)

    async def _settled_charge(
        self, usage: Optional[Usage], floor: float
    ) -> Tuple[float, bool]:
        """What a call that has ended is charged, and whether a cancel came meanwhile.

        cost_usd runs to its end whatever happens to the caller. What it lets
        through, a pricing's own cancel or a failure that is no Exception, charges
        the floor as well.
        """
        task, cancelled = await _run_to_end(
            lambda: self.cost_usd(usage, floor_usd=floor)
        )
        failure = _failure_of(task)
        if failure is None:
            return task.result(), cancelled
        return _the_floor_after(floor, failure), cancelled

    async def _gate(self, estimate: float) -> None:
        await self._require_usable()
        today = utc_day_key()
        with self._lock:
            self._roll_day_locked(today)
            session_observed = self._session_spent + self._reserved
        if self._would_cross(self._session_ceiling, session_observed, estimate):
            raise self._refused(
                BudgetScope.SESSION,
                self._session_ceiling,
                session_observed,
                estimate,
                today,
            )
        day_observed = await self._day_figure(today)
        if self._would_cross(self._day_ceiling, day_observed, estimate):
            raise self._refused(
                BudgetScope.DAY, self._day_ceiling, day_observed, estimate, today
            )

    async def _reserve(self, estimate: float) -> float:
        await self._require_usable()
        await self._write_pending()
        today = utc_day_key()
        with self._lock:
            self._roll_day_locked(today)
            session_observed = self._session_spent + self._reserved
            over_session = self._would_cross(
                self._session_ceiling, session_observed, estimate
            )
            ceiling = self._ceiling_to_ask_locked(today)
            if not over_session and ceiling is not None:
                self._holds_landing += 1
                self._reserved += estimate
        if over_session:
            raise self._refused(
                BudgetScope.SESSION,
                self._session_ceiling,
                session_observed,
                estimate,
                today,
            )
        if ceiling is None:
            raise await self._day_refusal(today, estimate)
        task, cancelled = await _run_to_end(
            lambda: self._reserve_on_ledger(today, estimate, ceiling)
        )
        failure = _failure_of(task)
        answered = failure is None and task.result() is not None
        with self._lock:
            self._holds_landing -= 1
            if answered and not cancelled:
                # A settle takes only holds that have landed, so a hold joins here.
                if estimate > 0.0:
                    self._holds.append((today, estimate))
                else:
                    self._reserved = self._reserved_after_locked(0.0)
                return estimate
            self._reserved = self._reserved_after_locked(estimate)
        if answered:
            # It took effect, and the caller will never hold what it reserved.
            await self._write({today: -estimate}, "release")
            raise asyncio.CancelledError
        if exact_isinstance(failure, asyncio.CancelledError):
            logger.warning(
                "CostBudget reserve was cancelled from outside the budget, so its "
                "effect is unknown; a hold that landed stays on the day."
            )
        if cancelled:
            _raise_cancelled(failure)
        if failure is not None:
            _raise_refusal(failure)
        raise await self._day_refusal(today, estimate)

    async def _reserve_on_ledger(
        self, day: str, estimate: float, ceiling: float
    ) -> Optional[float]:
        """The ledger's reserve, whose answer is None or a total."""
        answer = await self._ledger.reserve(day, estimate, ceiling)
        return None if answer is None else _a_total(answer, "reserve")

    def _ceiling_to_ask_locked(self, day: str) -> Optional[float]:
        """The ceiling to ask the ledger with, or None with nothing left; the lock is held.

        A day ceiling of 0 means none. The ledger's total leaves out what is unwritten,
        so the ceiling is lowered by it, and a ceiling lowered to nothing is never asked
        with, since 0 would mean none.
        """
        if self._day_ceiling <= 0.0:
            return self._day_ceiling
        left = self._day_ceiling - self._unwritten_locked(day)
        return left if left > 0.0 else None

    def _unwritten_locked(self, day: str) -> float:
        """The day's charges kept pending or being written, which the ledger's total leaves out.

        A release counts for nothing here, since it may yet not land. The lock is held.
        """
        return max(0.0, self._pending_day_deltas.get(day, 0.0)) + max(
            0.0, self._writing_day_usd.get(day, 0.0)
        )

    async def _day_refusal(self, day: str, estimate: float) -> BudgetExceededError:
        """The error a refusal on the day's ceiling raises, with the day's figure."""
        return self._refused(
            BudgetScope.DAY,
            self._day_ceiling,
            await self._figure_of_a_refusal(day),
            estimate,
            day,
        )

    async def _figure_of_a_refusal(self, day: str) -> float:
        """The day's total for a refusal's figures; unknown, it is stated as the ceiling."""
        try:
            return await self._day_figure(day)
        except (DayLedgerBusyError, ConfigurationError) as exc:
            logger.warning(
                "CostBudget could not read the day's total for a refusal: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
            return self._day_ceiling

    async def _account(
        self, reserve: float, amount: float, action: str, *, cancelled: bool = False
    ) -> None:
        """Hand a hold back and charge amount, in one write.

        Reserved and session spend change together once the write has ended.
        """
        if reserve <= 0.0 and amount <= 0.0:
            if cancelled:
                raise asyncio.CancelledError
            return
        today = utc_day_key()
        with self._lock:
            self._roll_day_locked(today)
            holds = self._take_holds_locked(reserve)
            self._handing_back += 1
        deltas = _merged(*({day: -part} for day, part in holds), {today: amount})
        written = await self._write(deltas, action)
        with self._lock:
            self._handing_back -= 1
            self._reserved = self._reserved_after_locked(reserve)
            session_before = self._session_spent
            self._session_spent += amount
        if amount > 0.0:
            self._note_crossing(session_before, written.totals, today, amount)
        if cancelled or written.cancelled:
            raise asyncio.CancelledError

    async def _apply_on_ledger(self, deltas: Mapping[str, float]) -> object:
        """The ledger's apply, which is handed finite deltas.

        A merged delta can add past a float, the only delta not already checked.

        Raises:
            ConfigurationError: When one has, with nothing asked of the ledger.
        """
        if not all(math.isfinite(delta) for delta in deltas.values()):
            raise ConfigurationError("a day's deltas add up past what a float holds.")
        return await self._ledger.apply(deltas)

    async def _write(self, deltas: Mapping[str, float], action: str) -> _Applied:
        """One apply of deltas and of what this budget keeps pending, merged per day.

        A busy ledger took no effect, so all of it stays pending. Any other failure
        is logged, marks the ledger unusable, and drops deltas; what was pending stays
        pending, since the ledger never took it. A call cancelled from outside the
        budget may have landed, so what was pending goes with it: written twice is
        the one thing that can charge twice or take another's money.
        """
        with self._lock:
            taken, merged = self._begin_write_locked(deltas)
        if not merged:
            return _Applied(None, False)
        task, cancelled = await _run_to_end(lambda: self._apply_on_ledger(merged))
        failure = _failure_of(task)
        if failure is None:
            self._end_write(merged, {})
            return _Applied(task.result(), cancelled)
        if exact_isinstance(failure, DayLedgerBusyError):
            self._end_write(merged, merged)
            logger.warning(
                "CostBudget day ledger write deferred; the spend is kept in process "
                "for the next write: %s: %s",
                exception_type_name(failure),
                exception_text(failure),
            )
            return _Applied(None, cancelled)
        unknown = exact_isinstance(failure, asyncio.CancelledError)
        self._end_write(merged, {} if unknown else taken)
        self._mark_unusable(action, failure)
        return _Applied(None, cancelled)

    def _mark_unusable(self, action: str, failure: BaseException) -> None:
        """Refuse the next reserve until the ledger can be read, and log why."""
        with self._lock:
            self._ledger_unusable = True
        logger.warning(
            "CostBudget %s failed; marking ledger unusable: %s: %s",
            action,
            exception_type_name(failure),
            exception_text(failure),
        )

    async def _write_pending(self) -> None:
        """Write what this budget keeps pending; a refusal reaches the caller and keeps it.

        A call cancelled from outside the budget may have landed, so it is not kept.
        """
        with self._lock:
            _taken, merged = self._begin_write_locked({})
        if not merged:
            return
        task, cancelled = await _run_to_end(lambda: self._apply_on_ledger(merged))
        failure = _failure_of(task)
        if failure is None:
            self._end_write(merged, {})
        elif exact_isinstance(failure, asyncio.CancelledError):
            self._end_write(merged, {})
            self._mark_unusable("pending write", failure)
        else:
            self._end_write(merged, merged)
        if cancelled:
            _raise_cancelled(failure)
        if failure is not None:
            _raise_refusal(failure)

    def _begin_write_locked(
        self, deltas: Mapping[str, float]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """What is pending, and that merged with deltas, now counted as being written.

        A caller with something to write ends it with _end_write; the lock is held.
        """
        taken, self._pending_day_deltas = self._pending_day_deltas, {}
        merged = _merged(taken, deltas)
        if merged:
            self._writes_running += 1
            self._writing_day_usd = _merged(self._writing_day_usd, _charges(merged))
        return taken, merged

    def _end_write(
        self, merged: Mapping[str, float], keep: Mapping[str, float]
    ) -> None:
        """A write has ended: it is no longer being written, and keep stays pending."""
        with self._lock:
            self._writes_running -= 1
            undone = {day: -usd for day, usd in _charges(merged).items()}
            self._writing_day_usd = (
                _merged(self._writing_day_usd, undone) if self._writes_running else {}
            )
            self._pending_day_deltas = _merged(self._pending_day_deltas, keep)

    async def _day_figure(self, day: str) -> float:
        """The ledger's total for day plus what this budget has unwritten for it.

        What is unwritten is read first, so a write that lands during the read counts
        twice rather than not at all.
        """
        with self._lock:
            unwritten = self._unwritten_locked(day)
        task, cancelled = await _run_to_end(lambda: self._read_on_ledger(day))
        failure = _failure_of(task)
        if cancelled:
            _raise_cancelled(failure)
        if failure is not None:
            _raise_refusal(failure)
        return task.result() + unwritten

    async def _read_on_ledger(self, day: str) -> float:
        """The ledger's spent, whose answer is a total."""
        return _a_total(await self._ledger.spent(day), "spent")

    async def _require_usable(self) -> None:
        """Refuse while a failed write's mark stands; a ledger that reads again clears it."""
        with self._lock:
            if not self._ledger_unusable:
                return
        try:
            await self._day_figure(utc_day_key())
        except ConfigurationError as exc:
            raise ConfigurationError(
                "CostBudget day ledger previously failed during settle/release; "
                "refusing further reserves until the ledger is repaired."
            ) from exc
        with self._lock:
            self._ledger_unusable = False

    def _reserved_after_locked(self, amount: float) -> float:
        """The reserved total once amount is handed back; the caller holds the lock.

        Reservations come back in any order, so subtracting floats leaves a
        residue; with no hold left open (none, or only parts below the
        tolerance _take_holds_locked matches within) and none still on its way
        in or back, the total is exactly 0.
        """
        if (
            self._handing_back == 0
            and self._holds_landing == 0
            and sum(part for _day_key, part in self._holds) <= 1e-12
        ):
            return 0.0
        return max(0.0, self._reserved - amount)

    def _take_holds_locked(self, amount: float) -> List[Tuple[str, float]]:
        """Remove FIFO holds totaling amount; the caller holds the lock."""
        remaining = max(0.0, float(amount))
        removed: List[Tuple[str, float]] = []
        while remaining > 1e-12 and self._holds:
            day_key, part = self._holds.popleft()
            if part <= remaining + 1e-12:
                removed.append((day_key, part))
                remaining = max(0.0, remaining - part)
            else:
                removed.append((day_key, remaining))
                self._holds.appendleft((day_key, part - remaining))
                remaining = 0.0
        return removed

    @staticmethod
    def _finite_usd(usd: object, *, what: str) -> float:
        """Return usd as a float or raise when the value is no finite number."""
        amount = optional_float(usd)
        if amount is None:
            raise ConfigurationError(
                f"CostBudget.{what} refuses a USD amount that is no finite number: "
                f"a {type_name(usd)}."
            )
        return amount

    @staticmethod
    def _require_finite_usd(usd: object, *, what: str) -> float:
        """Return usd as a float or raise when it is no finite number of 0 or more."""
        amount = CostBudget._finite_usd(usd, what=what)
        if amount < 0.0:
            raise ConfigurationError(
                f"CostBudget.{what} refuses a negative USD amount: {amount}."
            )
        return amount

    def _note_crossing(
        self, session_before: float, totals: object, today: str, amount: float
    ) -> None:
        """Mark and publish a ceiling this spend crossed; it does not raise.

        The day is measured from the total the ledger answered, so a charge that
        was only kept pending is measured by the next step instead.
        """
        if self._would_cross(self._session_ceiling, session_before, amount):
            self._mark_crossed(
                BudgetScope.SESSION,
                self._session_ceiling,
                session_before,
                amount,
                today,
            )
            return
        after = _total_of(totals, today)
        if after is not None and self._would_cross(
            self._day_ceiling, after - amount, amount
        ):
            self._mark_crossed(
                BudgetScope.DAY, self._day_ceiling, after - amount, amount, today
            )

    @staticmethod
    def _would_cross(ceiling: float, observed: float, estimate: float) -> bool:
        return ceiling > 0.0 and (observed + estimate) > ceiling

    def _refused(
        self,
        scope: BudgetScope,
        ceiling: float,
        observed: float,
        estimate: float,
        day: str,
    ) -> BudgetExceededError:
        """Mark the ceiling crossed and return the error a refusal raises."""
        self._mark_crossed(scope, ceiling, observed, estimate, day)
        return BudgetExceededError(
            (
                f"{scope.value} budget exceeded: spent {observed:.6f} USD, "
                f"estimate {estimate:.6f} USD, ceiling {ceiling:.6f} USD."
            ),
            scope=scope,
            limit=ceiling,
            observed=observed,
            estimate=estimate,
        )

    def _mark_crossed(
        self,
        scope: BudgetScope,
        ceiling: float,
        observed: float,
        estimate: float,
        day: str,
    ) -> None:
        """Mark the ceiling crossed; the first crossing publishes the event.

        A crossing of a day the budget has rolled past publishes and leaves the
        current day's mark alone.
        """
        with self._lock:
            if scope is BudgetScope.SESSION:
                first = not self._session_crossed
                self._session_crossed = True
            elif day != self._day_key:
                first = True
            else:
                first = not self._day_crossed
                self._day_crossed = True
            buses = list(self._attachments)
        if not first:
            return
        event = BudgetExceededEvent(
            scope=scope, limit=ceiling, observed=observed, estimate=estimate
        )
        if not buses:
            logger.warning(
                "BudgetExceededEvent with no live attached bus "
                "(scope=%s limit=%s observed=%s estimate=%s)",
                event.scope,
                event.limit,
                event.observed,
                event.estimate,
            )
            return
        for bus in buses:
            bus.emit(event)

    def _roll_day_locked(self, today: str) -> None:
        """Move to the new UTC day, arming its event; the caller holds the lock."""
        if today != self._day_key:
            self._day_key = today
            self._day_crossed = False


def _model_name(llm: "ChatModel") -> str:
    """The model's name from describe_config, so that a pricing can route on it."""
    try:
        return llm.describe_config().model_name
    except FairlibError:
        raise
    except Exception as exc:  # noqa: BLE001 - describe_config is adapter code
        raise ConfigurationError(
            f"describe_config() failed: {exception_type_name(exc)}: "
            f"{exception_text(exc)}"
        ) from exc


def utc_day_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()
