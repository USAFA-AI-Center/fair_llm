# <NOT_REVIEWED>
"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). Callers estimate with estimate_token_count times
configured USD rates, reserve the estimate until the call finishes, refuse
with BudgetExceededError before a billable request, then settle from Usage
after the call.

A budget is in force for a block of the call path, not held by a model:
cost_budget_scope opens it, and current_cost_budget reads it, so one model
serves concurrent runs that each pay their own.

budget_step_off_loop is how fairlib's async paths run one budget step:
inline for a budget without a day ledger, and on the ledger's own thread
for one with a ledger, so the ledger's file work never blocks the event
loop. It is fairlib's plumbing; an adapter reaches it through async with
on ModelInvocation.
"""

from __future__ import annotations

import asyncio
import contextvars
import errno
import json
import logging
import math
import os
import re
import threading
import uuid
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Deque,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)

from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
)
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    optional_float,
    optional_int,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import Message, Usage
from fairlib.core.persistence import (
    _fsync_directory_confirmed,
    _read_json_document_no_follow,
    write_text_atomic,
)
from fairlib.core.posix_file_lock import PosixFileLock
from fairlib.core.text_hygiene import log_safe

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.interfaces.llm import AbstractChatModel

logger = get_logger(__name__)

_T = TypeVar("_T")
_R = TypeVar("_R")

__all__ = [
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "cost_budget_scope",
    "current_cost_budget",
    "estimate_messages_tokens",
    "require_cost_budget",
]


class BudgetScope(Enum):
    """Which ceiling BudgetExceededError / BudgetExceededEvent names."""

    SESSION = "session"
    DAY = "day"
    EXTERNAL_TOOL = "external_tool"


@dataclass(frozen=True)
class CostRates:
    """USD charged per prompt and completion token. 0 means free / unpriced."""

    usd_per_prompt_token: float = 0.0
    usd_per_completion_token: float = 0.0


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


def estimate_messages_tokens(
    llm: "AbstractChatModel", messages: Sequence[Message]
) -> int:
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


def _setting_int(group: object, name: str) -> int:
    """An integer setting under limits.budget as an exact int; unset reads as 0."""
    value = getattr(group, name, 0)
    return exact_int(0 if value is None else value, f"limits.budget.{name}")


class CostBudget:
    """Session and calendar-day USD ceilings with a pre-call gate.

    Attach to an event bus so BudgetExceededEvent is published on ceiling
    crossings. Pass to SimpleAgent, or open cost_budget_scope around a bare
    model call, so ModelInvocation and consume_model_stream reserve against the
    exact transported messages before provider I/O. Agents sharing one model
    may hold different budgets, and one budget may serve several agents.
    gate_before_* is check-only (day figures can be stale during ledger I/O
    trouble); reserve_before_* is the enforced gate and holds headroom until
    release or settle.

    The shared day ledger (opt-in via day_ledger_path) is durable: every
    write fsyncs the file, and the directory once the lock is released.
    Each reserve, settle and release is one read-modify-write of it, under
    the budget's own lock, then an in-process gate for the ledger path
    (an unbounded wait, so budgets in one process take turns), then a
    cross-process flock that waits up to 30 s for another process, so
    concurrent charges never lose an update and DayLedgerBusyError means a
    peer process held the lock that long. That wait is paid once per queue
    of steps waiting behind it: the steps queued on the ledger path while a
    wait ran out, on any budget of the path, try the lock once each, so a
    reserve among them is refused at once. A step that arrives after the
    wait ran out waits in full again, so a peer that stays stuck costs each
    later arrival a whole wait.
    The settle and release a busy or failing write cannot land are written,
    one file per deferral, to <ledger>.deferred/, and the next ledger
    transaction of any budget in any process folds each such file into the
    ledger exactly once, on the day it was deferred for (see
    _fold_side_files); a deferral whose file cannot be written is kept in
    process, logged, and written by this budget's next transaction. The
    ledger records the files it folded under the key "folded" until they
    are removed, and counts its writes under the key "seq". Reads that only
    advise (the constructor, a day roll, gate_before_call) take no lock:
    every write is an atomic rename, so a read sees a whole file, and a
    read whose two reads of the ledger see different counts was crossed by
    a transaction and is read again (see _read_day_spent_unlocked). The
    ledger, its side files and its lock file are opened without following
    a symbolic link: a ledger path that is a link is refused, and so is a
    ledger holding a negative day value. Durable writes make one ledger a
    serial resource of roughly one write per two fsyncs.

    The figures (session_spent_usd, reserved_usd, day_spent_usd) and attach
    never wait on a ledger step: they use a short lock that is never held
    across file work, and return the figures as of the last completed step,
    since a step publishes reserved, session and day spend together once
    its write has landed or been deferred. A step whose write raises hands
    back only its hold: session and day spend are not advanced. The other
    exception is a UTC day roll while a step holds the budget: day_spent_usd
    then reads the new day's figure from the ledger file.

    The methods are synchronous. The async paths (ModelInvocation under
    async with, and consume_model_stream) run them through
    budget_step_off_loop: on the ledger's own thread, in order, with
    BudgetExceededEvent published on the event-loop thread, so the loop
    never waits on the ledger. A ledger write made on an event-loop thread
    (a sync with in an async adapter body, or a CostBudget method called in
    async code) blocks the loop for its fsyncs and logs one warning per
    ledger path while a budget on it is alive.
    """

    def __init__(
        self,
        *,
        session_usd_ceiling: float = 0.0,
        day_usd_ceiling: float = 0.0,
        rates: Optional[CostRates] = None,
        estimated_completion_tokens: int = 0,
        day_ledger_path: Optional[Path] = None,
        events: Optional["AgentEventBus"] = None,
    ) -> None:
        if session_usd_ceiling < 0 or day_usd_ceiling < 0:
            raise ConfigurationError(
                "budget ceilings must be >= 0 (0 means unlimited)."
            )
        rates = rates or CostRates()
        session_ceiling = float(session_usd_ceiling)
        day_ceiling = float(day_usd_ceiling)
        if not math.isfinite(session_ceiling) or not math.isfinite(day_ceiling):
            raise ConfigurationError(
                "budget ceilings must be finite (not NaN or infinity)."
            )
        if not math.isfinite(float(rates.usd_per_prompt_token)) or not math.isfinite(
            float(rates.usd_per_completion_token)
        ):
            raise ConfigurationError(
                "budget rates must be finite (not NaN or infinity)."
            )
        # A finite USD ceiling with all-zero rates never fires: refuse that
        # silent no-op rather than advertise spend protection that cannot work.
        if (session_ceiling > 0.0 or day_ceiling > 0.0) and (
            rates.usd_per_prompt_token <= 0.0 and rates.usd_per_completion_token <= 0.0
        ):
            raise ConfigurationError(
                "A finite session_usd_ceiling or day_usd_ceiling requires "
                "non-zero usd_per_prompt_token and/or usd_per_completion_token."
            )
        self._session_ceiling = session_ceiling
        self._day_ceiling = day_ceiling
        self._rates = rates
        self._estimated_completion_tokens = exact_int(
            estimated_completion_tokens, "CostBudget estimated_completion_tokens"
        )
        self._day_ledger_path = (
            Path(day_ledger_path) if day_ledger_path is not None else None
        )
        # The transaction lock: held for a whole step, ledger I/O included.
        self._lock = threading.Lock()
        # The figures and the attached buses: written under both locks, read
        # under this one alone, which is never held across I/O or while
        # taking another lock.
        self._state_lock = threading.Lock()
        self._session_spent = 0.0
        self._reserved = 0.0
        # FIFO holds tagged with the UTC day that received the provisional.
        self._holds: Deque[Tuple[str, float]] = deque()
        # Deltas a busy or failing write could not land, kept in process
        # until the next ledger transaction writes them.
        self._pending_day_deltas: dict[str, float] = {}
        # The ledger lane this budget shares with every budget on its path.
        self._lane: Optional[_LedgerLane] = None
        self._day_key = _utc_day_key()
        self._day_spent = self._load_day_spent(self._day_key)
        self._session_crossed = False
        self._day_crossed = False
        # Settle/release ledger I/O failure: keep paid replies, refuse next reserve.
        # Reserved for corrupt/unreadable ledger; transient OSError uses pending deltas.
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

        budget = getattr(getattr(settings, "limits", None), "budget", None)
        if budget is None:
            return cls(events=events)
        ledger_raw = getattr(budget, "day_ledger_path", None) or None
        return cls(
            session_usd_ceiling=float(
                getattr(budget, "session_usd_ceiling", 0.0) or 0.0
            ),
            day_usd_ceiling=float(getattr(budget, "day_usd_ceiling", 0.0) or 0.0),
            rates=CostRates(
                usd_per_prompt_token=float(
                    getattr(budget, "usd_per_prompt_token", 0.0) or 0.0
                ),
                usd_per_completion_token=float(
                    getattr(budget, "usd_per_completion_token", 0.0) or 0.0
                ),
            ),
            estimated_completion_tokens=_setting_int(
                budget, "estimated_completion_tokens"
            ),
            day_ledger_path=Path(ledger_raw) if ledger_raw else None,
            events=events,
        )

    @property
    def session_spent_usd(self) -> float:
        with self._state_lock:
            return self._session_spent

    @property
    def day_spent_usd(self) -> float:
        today = _utc_day_key()
        with self._state_lock:
            if self._day_key == today:
                return self._day_spent
        # The UTC day rolled since the last step: roll now when no step holds
        # the budget, else read today's figure as the constructor does.
        if not self._lock.acquire(blocking=False):
            return self._load_day_spent(today)
        try:
            self._roll_day_if_needed()
            with self._state_lock:
                return self._day_spent
        finally:
            self._lock.release()

    @property
    def reserved_usd(self) -> float:
        with self._state_lock:
            return self._reserved

    def attach(self, events: "AgentEventBus") -> None:
        """Register a bus so BudgetExceededEvent is published on crossings.

        Re-attach of a known bus is a no-op. A second distinct bus adds another
        emitter so a factory-shared CostBudget can emit on every agent's bus
        without replacing the caller's. Buses are held weakly so build-per-request
        reuse does not pin dead agent buses.
        """
        with self._state_lock:
            self._attachments.add(events)

    def cost_usd(self, prompt_tokens: int, completion_tokens: int = 0) -> float:
        """USD for the given token counts at configured rates.

        Each count is an exact non-negative int, or ConfigurationError.
        """
        prompt = exact_int(prompt_tokens, "CostBudget prompt_tokens")
        completion = exact_int(completion_tokens, "CostBudget completion_tokens")
        return (
            prompt * self._rates.usd_per_prompt_token
            + completion * self._rates.usd_per_completion_token
        )

    def estimate_call_usd(
        self,
        llm: "AbstractChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> float:
        """Pre-call estimate: prompt tokens from messages, plus completion hint."""
        prompt_tokens = estimate_messages_tokens(llm, messages)
        if completion_tokens is None:
            completion_tokens = self._estimated_completion_tokens
        return self.cost_usd(prompt_tokens, completion_tokens)

    def mark_ledger_unusable(self, reason: object = None) -> None:
        """Fail closed after settle/release ledger I/O failed (paid reply kept).

        The flag is set under the short figures lock, so this returns at
        once even while a step holds the budget across a ledger wait.
        """
        with self._state_lock:
            self._ledger_unusable = True

    @contextmanager
    def ledger_fail_soft(self, action: str) -> Iterator[None]:
        """Run a post-call ledger step without failing the call it accounts for.

        The one statement of the fail-soft policy for settle and release at
        the model-invocation and streaming seams. A busy day ledger defers:
        the spend is kept in-process and the budget stays open. Any other
        failure is logged and marks the ledger unusable, so the paid reply or
        the original provider error survives and the next reserve refuses.
        """
        try:
            yield
        except DayLedgerBusyError as exc:
            logger.warning(
                "CostBudget %s deferred on busy day ledger: %s: %s",
                action,
                exception_type_name(exc),
                exception_text(exc),
            )
        except Exception as exc:  # noqa: BLE001 - must not discard a paid reply or mask the provider error
            logger.warning(
                "CostBudget %s failed; marking ledger unusable: %s: %s",
                action,
                exception_type_name(exc),
                exception_text(exc),
            )
            self.mark_ledger_unusable()

    def _raise_if_ledger_unusable_locked(self) -> None:
        with self._state_lock:
            unusable = self._ledger_unusable
        if not unusable:
            return
        if self._try_clear_ledger_unusable_locked():
            return
        raise ConfigurationError(
            "CostBudget day ledger previously failed during settle/release; "
            "refusing further reserves until the ledger is repaired."
        )

    def _try_clear_ledger_unusable_locked(self) -> bool:
        """Re-read the ledger; clear fail-closed state when it parses again."""
        if self._day_ledger_path is None:
            return False
        try:
            self._ledger_transaction(lambda data: None)
        # A busy lock intentionally propagates as DayLedgerBusyError.
        except (ConfigurationError, OSError):
            return False
        with self._state_lock:
            self._ledger_unusable = False
        return True

    def gate_before_call(self, estimated_usd: float) -> None:
        """Check-only refuse when estimate would cross a ceiling; does not reserve.

        Advisory only: the day figure can be stale during ledger I/O trouble.
        reserve_before_call is the enforced gate.
        """
        with self._step_lock():
            self._raise_if_ledger_unusable_locked()
        self._check_estimate(estimated_usd)

    def reserve_before_call(self, estimated_usd: float) -> float:
        """Reserve estimate against session/day ceilings; return reserved USD.

        With a shared day ledger, the estimate is written to disk under flock so
        other processes see in-flight headroom (known limitation: orphaned
        provisionals after a crash inflate day spend until the ledger is edited;
        upgrade: lease TTL on provisionals).
        """
        estimate = self._require_finite_usd(estimated_usd, what="reserve_before_call")
        event: Optional[BudgetExceededEvent] = None
        error: Optional[BudgetExceededError] = None
        with self._step_lock():
            self._raise_if_ledger_unusable_locked()
            self._roll_day_if_needed()
            if self._day_ledger_path is not None:
                path = self._day_ledger_path
                day_key = self._day_key

                def reserve_on(
                    data: dict,
                ) -> Tuple[
                    float,
                    Optional[BudgetExceededEvent],
                    Optional[BudgetExceededError],
                ]:
                    day_spent = self._require_day_usd(data, day_key, path)
                    refused = self._refuse_estimate_locked(
                        estimate, day_observed=day_spent
                    )
                    if refused[1] is None:
                        data[day_key] = day_spent + estimate
                    return day_spent + estimate, refused[0], refused[1]

                updated, event, error = self._ledger_transaction(reserve_on)
                if error is None:
                    self._holds.append((day_key, estimate))
                    with self._state_lock:
                        self._day_spent = updated
                        self._reserved += estimate
                    return estimate
            else:
                day_observed = self._day_spent + self._reserved_for_day_locked(
                    self._day_key
                )
                event, error = self._refuse_estimate_locked(
                    estimate, day_observed=day_observed
                )
                if error is None:
                    self._holds.append((self._day_key, estimate))
                    with self._state_lock:
                        self._reserved += estimate
                    return estimate
        if event is not None:
            self._publish_exceeded(event)
        if error is not None:
            raise error
        return estimate

    def release_reservation(self, estimated_usd: float) -> None:
        """Drop a prior reserve (call failed before settle)."""
        amount = self._require_finite_usd(estimated_usd, what="release_reservation")
        if amount == 0.0:
            return
        with self._step_lock():
            removed = self._take_holds_locked(amount)
            day_after: Optional[float] = None
            try:
                if self._day_ledger_path is not None and removed:
                    _before, day_after = self._apply_day_deltas_locked(
                        _undo_deltas(removed), 0.0
                    )
            finally:
                # The step's figures publish together, once its write has
                # landed or been deferred; the hold is handed back either way.
                with self._state_lock:
                    self._reserved = self._reserved_after_locked(amount)
                    if day_after is not None:
                        self._day_spent = day_after

    def gate_before_model(
        self,
        llm: "AbstractChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> None:
        """Estimate the next model call and check ceilings without reserving."""
        self.gate_before_call(
            self.estimate_call_usd(llm, messages, completion_tokens=completion_tokens)
        )

    def reserve_before_model(
        self,
        llm: "AbstractChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> float:
        """Estimate transported messages and reserve that USD."""
        return self.reserve_before_call(
            self.estimate_call_usd(llm, messages, completion_tokens=completion_tokens)
        )

    def settle_usage(self, usage: Optional[Usage], *, floor_usd: float = 0.0) -> None:
        """Add actual provider usage to session and day spend.

        Missing or unusable usage (None, token-less, or zero tokens) charges
        floor_usd (the reserved estimate) so a completed billable call never
        settles as silent $0.
        """
        amount = self._charge_usd_for_usage(usage, floor_usd=floor_usd)
        if amount > 0.0:
            self.settle_usd(amount)

    def consume_reservation(self, reserved_usd: float, usage: Optional[Usage]) -> None:
        """Atomically convert a prior reserve into spend (closes the race window).

        Missing or unusable usage charges the reserved estimate (floor). Day-ledger
        provisionals are undone on the day that received them; actual spend
        lands on the current UTC day. Post-spend ceiling cross emits and marks
        crossed without raising so successful replies are not discarded.
        """
        reserve = self._require_finite_usd(reserved_usd, what="consume_reservation")
        amount = self._charge_usd_for_usage(usage, floor_usd=reserve)
        if reserve == 0.0 and amount == 0.0:
            return
        event: Optional[BudgetExceededEvent] = None
        with self._step_lock():
            removed = self._take_holds_locked(reserve)
            day_after: Optional[float] = None
            try:
                self._roll_day_if_needed()
                session_before = self._session_spent
                # One ledger write undoes the provisionals and charges today.
                day_before, day_after = self._apply_day_deltas_locked(
                    _undo_deltas(removed), amount
                )
            finally:
                # The step's figures publish together, once its write has
                # landed or been deferred; the hold is handed back either way.
                with self._state_lock:
                    self._reserved = self._reserved_after_locked(reserve)
                    if day_after is not None:
                        self._session_spent += amount
                        self._day_spent = day_after
            event, _hard_stop = self._hard_stop_after_spend_locked(
                session_before=session_before,
                day_before=day_before,
                amount=amount,
            )
        if event is not None:
            self._publish_exceeded(event)
        # Spend already applied and the reply/stream was produced; do not raise
        # here (that would discard paid output). Next reserve/gate refuses.

    def _charge_usd_for_usage(
        self, usage: Optional[Usage], *, floor_usd: float
    ) -> float:
        """USD to charge for usage; floor when usage is missing or unusable."""
        floor = max(0.0, float(floor_usd))
        if usage is None:
            return floor
        prompt = optional_int(usage.prompt_tokens)
        completion = optional_int(usage.completion_tokens)
        if prompt is None and completion is None:
            return floor
        prompt_n = prompt or 0
        completion_n = completion or 0
        if prompt_n <= 0 and completion_n <= 0:
            return floor
        return self.cost_usd(max(0, prompt_n), max(0, completion_n))

    def settle_usd(self, usd: float) -> None:
        """Add a positive USD amount to the ledgers; mark hard-stop if crossed.

        Crossing a ceiling emits BudgetExceededEvent and sets the crossed
        flag, but does not raise: callers that already hold paid output must
        keep it. The next gate_before_call / reserve_before_call refuses.
        Non-finite values raise so inf cannot permanently lock the budget
        and NaN cannot settle as a silent $0.
        """
        amount = self._require_finite_usd(usd, what="settle_usd")
        if amount == 0.0:
            return
        event: Optional[BudgetExceededEvent] = None
        with self._step_lock():
            self._roll_day_if_needed()
            session_before = self._session_spent
            # Day first, so a corrupt ledger cannot leave session advanced
            # while the shared day ledger silently under-counts.
            day_before, day_after = self._apply_day_deltas_locked({}, amount)
            with self._state_lock:
                self._session_spent += amount
                self._day_spent = day_after
            event, _hard_stop = self._hard_stop_after_spend_locked(
                session_before=session_before,
                day_before=day_before,
                amount=amount,
            )
        if event is not None:
            self._publish_exceeded(event)
        # Post-spend hard-stop marks crossed + emits; raise on the next gate.

    def _check_estimate(self, estimated_usd: float) -> None:
        """Refuse when estimate would cross a ceiling; does not change reserved."""
        estimate = self._require_finite_usd(estimated_usd, what="gate_before_call")
        event: Optional[BudgetExceededEvent] = None
        error: Optional[BudgetExceededError] = None
        with self._lock:
            self._roll_day_if_needed()
            if self._day_ledger_path is not None:
                day_observed = self._sync_day_spent_locked()
            else:
                day_observed = self._day_spent + self._reserved_for_day_locked(
                    self._day_key
                )
            event, error = self._refuse_estimate_locked(
                estimate, day_observed=day_observed
            )
        if event is not None:
            self._publish_exceeded(event)
        if error is not None:
            raise error

    def _refuse_estimate_locked(
        self, estimate: float, *, day_observed: float
    ) -> Tuple[Optional[BudgetExceededEvent], Optional[BudgetExceededError]]:
        """Shared session/day refuse decision; caller holds self._lock.

        day_observed must already include in-flight provisionals (disk ledger
        spend, or day_spent + reserved when there is no shared ledger).
        """
        session_observed = self._session_spent + self._reserved
        if self._would_cross(self._session_ceiling, session_observed, estimate):
            first = not self._session_crossed
            self._session_crossed = True
            return self._exceeded_parts(
                scope=BudgetScope.SESSION,
                ceiling=self._session_ceiling,
                observed=session_observed,
                estimate=estimate,
                emit=first,
            )
        if self._would_cross(self._day_ceiling, day_observed, estimate):
            first = not self._day_crossed
            self._day_crossed = True
            return self._exceeded_parts(
                scope=BudgetScope.DAY,
                ceiling=self._day_ceiling,
                observed=day_observed,
                estimate=estimate,
                emit=first,
            )
        return None, None

    def _reserved_after_locked(self, amount: float) -> float:
        """The reserved total once amount is handed back; caller holds self._lock.

        Reservations come back in any order, so subtracting floats leaves a
        residue; with no hold left open (none, or only parts below the
        tolerance _take_holds_locked matches within) the total is exactly 0.
        """
        if sum(part for _day_key, part in self._holds) <= 1e-12:
            return 0.0
        return max(0.0, self._reserved - amount)

    def _take_holds_locked(self, amount: float) -> list[Tuple[str, float]]:
        """Remove FIFO holds totaling amount; caller holds self._lock."""
        remaining = max(0.0, float(amount))
        removed: list[Tuple[str, float]] = []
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

    def _reserved_for_day_locked(self, day_key: str) -> float:
        """Open holds for day_key only (UTC day-roll must ignore prior days)."""
        return sum(part for key, part in self._holds if key == day_key)

    @staticmethod
    def _require_finite_usd(usd: float, *, what: str) -> float:
        """Return max(0, usd) or raise when the value is non-finite."""
        amount = float(usd)
        if not math.isfinite(amount):
            raise ConfigurationError(
                f"CostBudget.{what} refuses non-finite USD amount: {usd!r}."
            )
        return max(0.0, amount)

    def _hard_stop_after_spend_locked(
        self,
        *,
        session_before: float,
        day_before: float,
        amount: float,
    ) -> Tuple[Optional[BudgetExceededEvent], Optional[BudgetExceededError]]:
        """Record first-cross and build error after spend is already applied."""
        if self._would_cross(self._session_ceiling, session_before, amount):
            first = not self._session_crossed
            self._session_crossed = True
            return self._exceeded_parts(
                scope=BudgetScope.SESSION,
                ceiling=self._session_ceiling,
                observed=session_before,
                estimate=amount,
                emit=first,
            )
        if self._would_cross(self._day_ceiling, day_before, amount):
            first = not self._day_crossed
            self._day_crossed = True
            return self._exceeded_parts(
                scope=BudgetScope.DAY,
                ceiling=self._day_ceiling,
                observed=day_before,
                estimate=amount,
                emit=first,
            )
        return None, None

    @staticmethod
    def _would_cross(ceiling: float, observed: float, estimate: float) -> bool:
        return ceiling > 0.0 and (observed + estimate) > ceiling

    def _exceeded_parts(
        self,
        *,
        scope: BudgetScope,
        ceiling: float,
        observed: float,
        estimate: float,
        emit: bool,
    ) -> Tuple[Optional[BudgetExceededEvent], BudgetExceededError]:
        event = None
        if emit:
            event = BudgetExceededEvent(
                scope=scope,
                limit=ceiling,
                observed=observed,
                estimate=estimate,
            )
        error = BudgetExceededError(
            (
                f"{scope.value} budget exceeded: spent {observed:.6f} USD, "
                f"estimate {estimate:.6f} USD, ceiling {ceiling:.6f} USD."
            ),
            scope=scope,
            limit=ceiling,
            observed=observed,
            estimate=estimate,
        )
        return event, error

    def _publish_exceeded(self, event: BudgetExceededEvent) -> None:
        sink = _EVENT_SINK.get()
        if sink is not None:
            # A step on the ledger thread: budget_step_off_loop publishes
            # the event on the event-loop thread once the step returns.
            sink.append((self, event))
            return
        self._deliver_exceeded(event)

    def _deliver_exceeded(self, event: BudgetExceededEvent) -> None:
        # The short lock only: the event loop calls this while a ledger step
        # of this budget may hold the transaction lock across its file work.
        with self._state_lock:
            buses = list(self._attachments)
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

    def _roll_day_if_needed(self) -> None:
        """Move to the new UTC day; the caller holds self._lock."""
        today = _utc_day_key()
        if today == self._day_key:
            return
        day_spent = self._load_day_spent(today)
        with self._state_lock:
            self._day_key = today
            self._day_spent = day_spent
        self._day_crossed = False

    def _load_day_spent(self, day_key: str) -> float:
        """Read one day's spend without a lock, deferred deltas included.

        The ledger and the side files not yet folded into it are read as
        _read_day_spent_unlocked reads them; the deltas this budget keeps in
        process are added.
        """
        if self._day_ledger_path is None:
            return 0.0
        return _read_day_spent_unlocked(self._day_ledger_path, day_key) + (
            self._pending_day_deltas.get(day_key, 0.0)
        )

    def _sync_day_spent_locked(self) -> float:
        """Refresh in-memory day spend from disk without a lock (caller holds self._lock)."""
        if self._day_ledger_path is None:
            return self._day_spent
        day_spent = self._load_day_spent(self._day_key)
        with self._state_lock:
            self._day_spent = day_spent
        return day_spent

    def _ledger_lane(self) -> "_LedgerLane":
        """This budget's ledger lane, kept alive for as long as the budget is."""
        path = self._day_ledger_path
        if path is None:
            raise ConfigurationError("this CostBudget has no day ledger.")
        lane = _ledger_lane(path)
        self._lane = lane
        return lane

    @contextmanager
    def _step_lock(self) -> Iterator[None]:
        """Hold the transaction lock for one step that may write the ledger.

        A step that budget_step_off_loop did not queue counts as queued for
        the ledger from here, before it waits for this budget's lock, so a
        step waiting behind another step of the same budget is one of the
        steps a wait that runs out fails at once.
        """
        token = None
        if self._day_ledger_path is not None:
            lane = self._ledger_lane()
            queued = _STEP_QUEUED.get()
            if queued is None or queued[0] is not lane:
                token = _STEP_QUEUED.set((lane, lane.timeouts))
        try:
            with self._lock:
                yield
        finally:
            if token is not None:
                _STEP_QUEUED.reset(token)

    def _ledger_transaction(self, change: Callable[[dict], _R]) -> _R:
        """Run one read-modify-write of the day ledger; return what change returns.

        The caller holds self._lock; the lock order is that lock, the
        ledger's in-process gate, then the cross-process flock (see
        _ledger_locks for how a wait that runs out or is abandoned ends).
        The side files of every deferral (_fold_side_files) and the deltas
        this budget keeps in process are folded into the document before
        change sees it; the in-process ones are cleared only once the write
        lands. The document is written once, when it changed, with its
        write count "seq" one higher. After both locks are released the
        ledger's directory is fsynced, and only when that sync is confirmed
        are the folded side files removed, then their directory fsynced.
        Nothing is written when change raises.
        """
        path = self._day_ledger_path
        if path is None:
            raise ConfigurationError("this CostBudget has no day ledger.")
        lane = self._ledger_lane()
        _warn_if_on_an_event_loop(lane, path)
        written = False
        with _ledger_locks(lane, path):
            data = self._read_ledger_object_unlocked(path)
            before = dict(data)
            folded_files = _fold_side_files(data, path)
            for day_key, delta in self._pending_day_deltas.items():
                data[day_key] = max(
                    0.0, self._require_day_usd(data, day_key, path) + delta
                )
            result = change(data)
            if data != before:
                data[_SEQ_KEY] = _ledger_seq(before, path) + 1
                write_text_atomic(
                    path, json.dumps(data, sort_keys=True), sync_directory=False
                )
                written = True
            self._pending_day_deltas.clear()
        if written or folded_files:
            _remove_folded_side_files(path, folded_files)
        return result

    def _apply_day_deltas_locked(
        self, undo: Dict[str, float], charge: float
    ) -> Tuple[float, float]:
        """Undo provisional holds per day, then add charge to today.

        Returns today's spend between the two, which is what the charge is
        measured against, and after both; the caller publishes the second.
        With a ledger this is one transaction. A busy lock or an OSError
        keeps every delta in process, logged, for the next transaction to
        write; a corrupt ledger raises ConfigurationError. The caller holds
        self._lock.
        """
        today = self._day_key
        path = self._day_ledger_path
        if path is None:
            before = self._day_spent
            return before, max(0.0, before + charge)

        def apply(data: dict) -> Tuple[float, float]:
            for day_key, delta in undo.items():
                data[day_key] = max(
                    0.0, self._require_day_usd(data, day_key, path) + delta
                )
            spent = self._require_day_usd(data, today, path)
            if charge > 0.0:
                data[today] = spent + charge
            return spent, self._require_day_usd(data, today, path)

        try:
            before, after = self._ledger_transaction(apply)
        except (DayLedgerBusyError, OSError) as exc:
            logger.warning(
                "CostBudget day ledger write deferred for %s; the spend is kept "
                "in process for the next write: %s: %s",
                path,
                exception_type_name(exc),
                exception_text(exc),
            )
            before = self._day_spent
            deferred: Dict[str, float] = {}
            for day_key, delta in undo.items():
                deferred[day_key] = deferred.get(day_key, 0.0) + delta
                if day_key == today:
                    before = max(0.0, before + delta)
            after = before
            if charge > 0.0:
                deferred[today] = deferred.get(today, 0.0) + charge
                after = before + charge
            self._defer_day_deltas_locked(deferred)
            return before, after
        return before, after

    def _defer_day_deltas_locked(self, deltas: Dict[str, float]) -> None:
        """Write one call's deferred deltas to a side file of their own.

        Any ledger transaction of any process folds the file exactly once.
        When the file cannot be written the deltas are kept in process and
        logged, for this budget's next transaction to write; a side-file
        directory that is a symbolic link is refused with ConfigurationError
        after the deltas are kept.
        """
        if not deltas:
            return
        path = self._day_ledger_path
        if path is None:
            raise ConfigurationError("this CostBudget has no day ledger.")
        try:
            _write_side_file(path, deltas)
        except (OSError, ConfigurationError) as exc:
            for day_key, delta in deltas.items():
                self._pending_day_deltas[day_key] = (
                    self._pending_day_deltas.get(day_key, 0.0) + delta
                )
            logger.warning(
                "CostBudget could not write the deferred day ledger deltas for "
                "%s to a side file; they are kept in process for this budget's "
                "next write: %s: %s",
                path,
                exception_type_name(exc),
                exception_text(exc),
            )
            if exact_isinstance(exc, ConfigurationError):
                raise

    @staticmethod
    def _require_day_usd(data: dict, day_key: str, path: Path) -> float:
        if day_key not in data:
            return 0.0
        parsed = optional_float(data.get(day_key))
        if parsed is None:
            raise ConfigurationError(
                f"day ledger at {path} has a non-numeric USD value for {day_key}."
            )
        if parsed < 0.0:
            raise ConfigurationError(
                f"day ledger at {path} is corrupt: a negative USD value for {day_key}."
            )
        return float(parsed)

    @staticmethod
    def _read_ledger_object_unlocked(path: Path) -> dict:
        """Read the day ledger with the strict persisted-file reader.

        A missing ledger is an empty day. One that is a symbolic link (the
        open does not follow it), is not valid UTF-8 or one JSON value,
        repeats a day, holds a number too long to read, nests too deep,
        cannot be read or is not an object is a ConfigurationError, so the
        budget fails closed on it.
        """
        try:
            data = _read_json_document_no_follow(path, what="Day ledger")
        except FileNotFoundError:
            return {}
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"day ledger at {path} is corrupt: {exception_text(exc)}"
            ) from exc
        except OSError as exc:
            raise ConfigurationError(
                f"day ledger at {path} is unreadable: {exception_text(exc)}"
            ) from exc
        if not exact_isinstance(data, dict):
            raise ConfigurationError(
                f"day ledger at {path} must be a JSON object of day to USD."
            )
        return data


class _DayLedgerFileLock(PosixFileLock):
    """The cross-process day-ledger flock.

    Budgets in one process take turns at the in-process gate first, so only
    other processes contend here, each holding the lock for one write. The
    wait is sized for a stuck peer, as the work queue's lock is, so running
    out of it means another process held the lock that long. With wait
    False it makes one try, for a step that was queued while a wait on its
    ledger ran out. A step whose caller is cancelled stops waiting at the
    next retry and raises DayLedgerBusyError saying so. The class
    attributes are what tests patch.
    """

    _LOCK_TIMEOUT_S = 30.0
    _LOCK_RETRY_S = 0.02

    def __init__(
        self,
        ledger_path: Path,
        *,
        wait: bool = True,
        cancel: Optional[threading.Event] = None,
    ) -> None:
        lock_path = _ledger_lock_path(ledger_path)
        if wait:
            message = (
                f"could not lock day ledger at {lock_path} "
                f"within {self._LOCK_TIMEOUT_S:.2f}s: another process held it"
            )
        else:
            message = (
                f"could not lock day ledger at {lock_path}: a wait on this "
                "ledger ran out while this call was queued, and the lock was "
                "busy on its one try"
            )
        super().__init__(
            lock_path,
            timeout_s=self._LOCK_TIMEOUT_S if wait else 0.0,
            retry_s=self._LOCK_RETRY_S,
            busy_error=DayLedgerBusyError,
            busy_message=message,
        )
        self._cancel = cancel
        self.abandoned = False

    def _stop_waiting(self) -> bool:
        if self._cancel is not None and self._cancel.is_set():
            self.abandoned = True
        return self.abandoned

    def __enter__(self) -> "_DayLedgerFileLock":
        try:
            super().__enter__()
        except DayLedgerBusyError:
            if self.abandoned:
                raise DayLedgerBusyError(_abandoned_message(self._lock_path)) from None
            raise
        return self


def _abandoned_message(lock_path: Path) -> str:
    return (
        f"stopped waiting for the day ledger lock at {lock_path}: "
        "the caller was cancelled"
    )


def _ledger_lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_suffix(ledger_path.suffix + ".lock")


def _undo_deltas(removed: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    """The per-day ledger deltas that undo the given provisional holds."""
    deltas: Dict[str, float] = {}
    for day_key, part in removed:
        deltas[day_key] = deltas.get(day_key, 0.0) - part
    return deltas


# The reserved keys of the ledger document: the ids of the side files folded
# and not yet known to be removed, and the count of writes made by this code.
_FOLDED_KEY = "folded"
_SEQ_KEY = "seq"
_RESERVED_KEYS = frozenset({_FOLDED_KEY, _SEQ_KEY})
_SIDE_FILE_NAME = re.compile(r"[0-9a-f]{32}\.json")
_SIDE_ID = re.compile(r"[0-9a-f]{32}")
# The record is pruned of removed files once it holds more ids than this.
_FOLDED_PRUNE_ABOVE = 64
# Reads of the ledger an unlocked read of the day's spend makes before it
# settles for its fail-closed bound.
_UNLOCKED_READ_ATTEMPTS = 3
# The ledger paths whose unlocked read has settled for that bound since its
# last exact read in this process: the fallback warns once per run of
# fallbacks on a path, and logs at debug for the rest of that run.
_UPPER_BOUND_WARNED: Set[str] = set()
_UPPER_BOUND_WARNED_LOCK = threading.Lock()
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def _side_directory(ledger_path: Path) -> Path:
    """The directory of the ledger's deferred side files, <ledger>.deferred."""
    return ledger_path.with_name(ledger_path.name + ".deferred")


def _open_side_directory(directory: Path, *, create: bool) -> Optional[int]:
    """Open the side-file directory without following a link; None when it is absent.

    With create, a missing directory is made with mode 0700 first.

    Raises:
        ConfigurationError: When the path is a symbolic link or not a
            directory.
        OSError: When the directory cannot be made or opened otherwise.
    """
    if create:
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass
    try:
        return os.open(directory, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except FileNotFoundError:
        if create:
            raise
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ConfigurationError(
                f"day ledger side-file directory {directory} is a symbolic link "
                "or not a directory; it is never followed."
            ) from exc
        raise


def _write_side_file(ledger_path: Path, deltas: Dict[str, float]) -> None:
    """Write one deferral's deltas, day key to USD, to a new side file.

    The file is named by a fresh uuid4 and written whole (write_text_atomic);
    its writer never rewrites or removes it, and takes no ledger lock.
    """
    directory = _side_directory(ledger_path)
    fd = _open_side_directory(directory, create=True)
    if fd is not None:
        os.close(fd)
    write_text_atomic(
        directory / f"{uuid.uuid4().hex}.json", json.dumps(deltas, sort_keys=True)
    )


def _ledger_seq(data: dict, path: Path) -> int:
    """The ledger's write count; 0 when a writer that keeps none wrote it."""
    seq = data.get(_SEQ_KEY, 0)
    if type(seq) is not int or seq < 0:
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: its {_SEQ_KEY} is not a whole "
            "number 0 or more."
        )
    return seq


def _folded_ids(data: dict, path: Path) -> List[str]:
    """The ids the ledger records as folded and not yet known to be removed."""
    folded = data.get(_FOLDED_KEY, [])
    if type(folded) is not list or not all(
        type(item) is str and _SIDE_ID.fullmatch(item) for item in folded
    ):
        raise ConfigurationError(
            f"day ledger at {path} is corrupt: its {_FOLDED_KEY} is not a list "
            "of side-file ids."
        )
    return list(folded)


def _side_file_deltas(data: object, where: str) -> Dict[str, float]:
    """A side file's deltas, day key to USD; anything else is ConfigurationError."""
    if not exact_isinstance(data, dict):
        raise ConfigurationError(f"{where} is corrupt: not a JSON object.")
    deltas: Dict[str, float] = {}
    for day_key, value in data.items():
        delta = optional_float(value)
        if type(day_key) is not str or day_key in _RESERVED_KEYS or delta is None:
            raise ConfigurationError(
                f"{where} is corrupt: it holds something other than day keys and "
                "finite USD values."
            )
        deltas[day_key] = delta
    return deltas


def _read_side_file(name: str, directory: Path, dir_fd: int) -> Dict[str, float]:
    where = f"day ledger side file {directory / name}"
    data = _read_json_document_no_follow(
        name, what="Day ledger side file", dir_fd=dir_fd
    )
    return _side_file_deltas(data, where)


def _fold_side_files(data: dict, path: Path) -> List[str]:
    """Fold every deferred side file into the ledger document; return the names to remove.

    Runs inside every ledger transaction, under the ledger's locks, before
    the transaction's change sees data. A listed file whose id the record
    holds was folded by an earlier transaction and is only removed, never
    folded again; every other file is read (a corrupt one is
    ConfigurationError, so the transaction fails closed) and each of its
    deltas is added to its own day key, never below 0, and its id joins the
    record. When the record holds more than 64 ids, the side directory is
    fsynced and, only when that sync is confirmed, the ids whose files are
    no longer listed leave it.

    Invariant: every delta written to a side file is applied to the ledger
    exactly once, on the day key it was deferred for, once any ledger
    transaction runs after the file's rename. A folded file is removed only
    after the ledger directory's fsync is confirmed (_remove_folded_side_files),
    and an id leaves the record only after a confirmed side-directory fsync
    shows its file absent; ids are never reused, so a removed id never comes
    back as a file to fold.
    """
    directory = _side_directory(path)
    folded = _folded_ids(data, path)
    fd = _open_side_directory(directory, create=False)
    if fd is None:
        return []
    try:
        names = sorted(
            name for name in os.listdir(fd) if _SIDE_FILE_NAME.fullmatch(name)
        )
        recorded = set(folded)
        remove = [name for name in names if name[:-5] in recorded]
        for name in names:
            side_id = name[:-5]
            if side_id in recorded:
                continue
            for day_key, delta in _read_side_file(name, directory, fd).items():
                data[day_key] = max(
                    0.0, CostBudget._require_day_usd(data, day_key, path) + delta
                )
            folded.append(side_id)
            remove.append(name)
    finally:
        os.close(fd)
    if len(folded) > _FOLDED_PRUNE_ABOVE and _fsync_directory_confirmed(directory):
        listed = {name[:-5] for name in names}
        folded = [side_id for side_id in folded if side_id in listed]
    if folded:
        data[_FOLDED_KEY] = folded
    else:
        data.pop(_FOLDED_KEY, None)
    return remove


def _remove_folded_side_files(path: Path, names: Sequence[str]) -> None:
    """After a transaction released its locks: make its ledger write durable, then remove.

    The ledger's directory is fsynced first; only when that sync is
    confirmed are the folded side files removed (a file another
    transaction already removed is skipped), then their directory is
    fsynced. Unconfirmed, nothing is removed: the files stay, their ids stay
    recorded, and a later transaction removes them without folding them
    again.
    """
    if not _fsync_directory_confirmed(path.parent) or not names:
        return
    directory = _side_directory(path)
    try:
        fd = _open_side_directory(directory, create=False)
    except (OSError, ConfigurationError) as exc:
        logger.warning(
            "Could not open the day ledger side-file directory %s to remove "
            "folded files; a later transaction removes them: %s: %s",
            log_safe(str(directory)),
            exception_type_name(exc),
            exception_text(exc),
        )
        return
    if fd is None:
        return
    try:
        for name in names:
            try:
                os.unlink(name, dir_fd=fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning(
                    "Could not remove the folded day ledger side file %s; a later "
                    "transaction removes it: %s",
                    log_safe(str(directory / name)),
                    exception_text(exc),
                )
    finally:
        os.close(fd)
    _fsync_directory_confirmed(directory)


def _read_side_files(path: Path) -> Dict[str, Dict[str, float]]:
    """Every listed side file's deltas by id, read without a lock.

    A listed file that is gone by the time it is opened was removed by a
    transaction after it folded the file, so it is skipped; a corrupt one is
    ConfigurationError.
    """
    directory = _side_directory(path)
    fd = _open_side_directory(directory, create=False)
    if fd is None:
        return {}
    try:
        deferred: Dict[str, Dict[str, float]] = {}
        for name in sorted(os.listdir(fd)):
            if not _SIDE_FILE_NAME.fullmatch(name):
                continue
            try:
                deferred[name[:-5]] = _read_side_file(name, directory, fd)
            except FileNotFoundError:
                continue
        return deferred
    finally:
        os.close(fd)


def _read_day_spent_unlocked(path: Path, day_key: str) -> float:
    """One day's spend from the ledger and its unfolded side files, without a lock.

    The ledger is read, then the side files, then the ledger again. When the
    two ledger reads carry the same write count no transaction committed in
    between, so the first read's day value plus the deltas of the files its
    record does not hold is exact. Otherwise the read is made again, at most
    three times in all; when every attempt was crossed by a transaction, the
    result is the last ledger read's day value plus only the positive deltas
    of the files its record does not hold, a bound never below the spend of
    the deferrals the read saw, so a gate deciding on it refuses early
    rather than late; that fallback is logged as a warning the first time
    it happens for a ledger path in the process, and at debug after that
    until a read of that path is exact again, so a writer storm that keeps
    crossing the reads warns once, and a later storm warns again.
    """
    last: dict = {}
    deferred: Dict[str, Dict[str, float]] = {}
    for _ in range(_UNLOCKED_READ_ATTEMPTS):
        first = CostBudget._read_ledger_object_unlocked(path)
        deferred = _read_side_files(path)
        last = CostBudget._read_ledger_object_unlocked(path)
        if _ledger_seq(first, path) == _ledger_seq(last, path):
            if str(path) in _UPPER_BOUND_WARNED:
                with _UPPER_BOUND_WARNED_LOCK:
                    _UPPER_BOUND_WARNED.discard(str(path))
            recorded = set(_folded_ids(first, path))
            spent = CostBudget._require_day_usd(first, day_key, path) + sum(
                deltas.get(day_key, 0.0)
                for side_id, deltas in deferred.items()
                if side_id not in recorded
            )
            return max(0.0, spent)
    recorded = set(_folded_ids(last, path))
    with _UPPER_BOUND_WARNED_LOCK:
        first = str(path) not in _UPPER_BOUND_WARNED
        _UPPER_BOUND_WARNED.add(str(path))
    logger.log(
        logging.WARNING if first else logging.DEBUG,
        "CostBudget day ledger %s changed during each of %d reads; the day's "
        "spend is read as an upper bound (positive deferred deltas only).",
        path,
        _UNLOCKED_READ_ATTEMPTS,
    )
    return CostBudget._require_day_usd(last, day_key, path) + sum(
        max(0.0, deltas.get(day_key, 0.0))
        for side_id, deltas in deferred.items()
        if side_id not in recorded
    )


class _LedgerLane:
    """One ledger path's in-process gate and the one thread its async steps run on.

    Every CostBudget on the path holds the same lane, so the lane, and its
    thread, live until the last of them is collected. timeouts counts the
    flock waits on the path that ran out; it is written under the gate
    only, and a step reads it once when it is queued. warned_on_loop
    records that a write on an event-loop thread was warned about for this
    path.
    """

    def __init__(self) -> None:
        self.gate = threading.Lock()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fairlib-day-ledger"
        )
        self.timeouts = 0
        self.warned_on_loop = False


@contextmanager
def _ledger_locks(lane: _LedgerLane, path: Path) -> Iterator[None]:
    """Hold the lane's gate, then the ledger's flock.

    A step waits the whole flock wait unless a wait on the path ran out
    while it was queued: then it tries the lock once, so the steps queued
    behind a stuck peer, on any budget of the path, fail together with the
    wait that ran out, and a step queued after it waits in full. Only a
    whole wait that runs out counts. A step run by budget_step_off_loop
    whose caller is cancelled stops waiting, at the gate or the flock, at
    the next retry, with DayLedgerBusyError and before any write; that
    counts as nothing.
    """
    cancel = _STEP_CANCEL.get()
    queued = _STEP_QUEUED.get()
    timeouts_when_queued = (
        queued[1] if queued is not None and queued[0] is lane else lane.timeouts
    )
    _enter_gate(lane.gate, cancel, _ledger_lock_path(path))
    try:
        wait = lane.timeouts == timeouts_when_queued
        file_lock = _DayLedgerFileLock(path, wait=wait, cancel=cancel)
        try:
            file_lock.__enter__()
        except DayLedgerBusyError:
            if wait and not file_lock.abandoned:
                lane.timeouts += 1
            raise
        try:
            yield
        finally:
            file_lock.__exit__(None, None, None)
    finally:
        lane.gate.release()


def _enter_gate(
    gate: threading.Lock, cancel: Optional[threading.Event], lock_path: Path
) -> None:
    """Take a lane's gate; a cancelled step stops waiting at the next retry."""
    if cancel is None:
        gate.acquire()
        return
    while not gate.acquire(timeout=_DayLedgerFileLock._LOCK_RETRY_S):
        if cancel.is_set():
            raise DayLedgerBusyError(_abandoned_message(lock_path))


class _LedgerRegistry:
    """The lanes of this process, keyed by the resolved path of the lock file."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lanes: "weakref.WeakValueDictionary[str, _LedgerLane]" = (
            weakref.WeakValueDictionary()
        )


_LEDGER_REGISTRY = _LedgerRegistry()


def _ledger_lane(ledger_path: Path) -> _LedgerLane:
    """The lane every budget on ledger_path in this process shares."""
    key = os.path.realpath(_ledger_lock_path(ledger_path))
    registry = _LEDGER_REGISTRY
    with registry.lock:
        lane = registry.lanes.get(key)
        if lane is None:
            lane = _LedgerLane()
            registry.lanes[key] = lane
        return lane


def _reset_ledger_registry() -> None:
    """Give a forked child lanes of its own; the parent's gates and threads are not its."""
    global _LEDGER_REGISTRY
    _LEDGER_REGISTRY = _LedgerRegistry()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_ledger_registry)


def _warn_if_on_an_event_loop(lane: _LedgerLane, path: Path) -> None:
    """Log when a ledger write runs on an event-loop thread.

    Once per ledger path while a budget on it is alive: the mark lives on
    the path's lane, which goes with the last budget on the path.
    """
    if lane.warned_on_loop:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    lane.warned_on_loop = True
    logger.warning(
        "A CostBudget write to the day ledger at %s is running on an event-loop "
        "thread and blocks the loop for its fsyncs. An adapter's ainvoke opens "
        "self._invocation(messages) with async with, and async code charges a "
        "budget through ModelInvocation or consume_model_stream, which run the "
        "ledger on its own thread.",
        log_safe(str(path)),
    )


_EVENT_SINK: ContextVar[Optional[List[Tuple[CostBudget, BudgetExceededEvent]]]] = (
    ContextVar("fairlib_budget_event_sink", default=None)
)
# Set by budget_step_off_loop in a step's context: the step's ledger waits
# poll it and stop once the step's caller is cancelled.
_STEP_CANCEL: ContextVar[Optional[threading.Event]] = ContextVar(
    "fairlib_budget_step_cancel", default=None
)
# The lane a step was queued on and its timeouts count at that moment, set
# by budget_step_off_loop when it queues the step and by a synchronous
# step before it waits for the budget's lock.
_STEP_QUEUED: ContextVar[Optional[Tuple[_LedgerLane, int]]] = ContextVar(
    "fairlib_budget_step_queued", default=None
)


async def budget_step_off_loop(
    budget: CostBudget,
    step: Callable[[], _T],
    *,
    undo: Optional[Callable[[_T], None]] = None,
) -> _T:
    """Run one step that charges budget without blocking the event loop.

    A budget with no day ledger runs the step inline. One with a ledger runs
    it on the ledger's own thread, after the steps already queued there for
    that ledger, with the caller's context variables; a BudgetExceededEvent
    the step publishes is published on the event-loop thread once the step
    returns, before its error propagates. The step runs to its end once
    queued: a cancellation that arrives meanwhile waits for it, then undo
    (when given) runs on the step's result, on the ledger thread too, and
    the cancellation propagates, so a reservation the caller never received
    is handed back. A step waiting for the ledger's locks stops waiting at
    the next retry once its caller is cancelled, before any write: a
    reserve is refused, so nothing is held, and a settle or release is kept
    in process for the next write, so the caller is released at once. Two
    waits are not cut short: a step not yet started waits for the step
    ahead of it, at most one lock wait, and a step waits for a synchronous
    call on the same budget that holds the budget across its own ledger
    wait, until that wait ends. An undo that raises is logged and the
    cancellation still propagates. An exception the step raises propagates;
    under a cancellation it is logged and becomes the cause of the
    CancelledError.
    """
    if budget._day_ledger_path is None:
        return step()
    lane = budget._ledger_lane()
    collected: List[Tuple[CostBudget, BudgetExceededEvent]] = []
    cancel = threading.Event()
    queued = (lane, lane.timeouts)

    def on_ledger_thread() -> _T:
        _EVENT_SINK.set(collected)
        _STEP_CANCEL.set(cancel)
        _STEP_QUEUED.set(queued)
        return step()

    context = contextvars.copy_context()
    future = asyncio.get_running_loop().run_in_executor(
        lane.executor, context.run, on_ledger_thread
    )
    cancelled = False
    try:
        while not future.done():
            try:
                await asyncio.wait({future})
            except asyncio.CancelledError:
                cancelled = True
                cancel.set()
    finally:
        for owner, event in collected:
            owner._deliver_exceeded(event)
    if not cancelled:
        return future.result()
    if future.cancelled():
        raise asyncio.CancelledError
    failure = future.exception()
    if failure is not None:
        logger.warning(
            "A CostBudget step raised while its caller was being cancelled: %s: %s",
            exception_type_name(failure),
            exception_text(failure),
        )
        raise asyncio.CancelledError from failure
    if undo is not None:
        result = future.result()
        try:
            await budget_step_off_loop(budget, lambda: undo(result))
        except Exception as exc:  # noqa: BLE001 - the cancellation must still propagate
            logger.warning(
                "Handing back a CostBudget step after a cancellation failed: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
    raise asyncio.CancelledError


def _utc_day_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()
