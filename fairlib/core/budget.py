"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). Callers estimate with estimate_token_count times
configured USD rates, reserve the estimate until the call finishes, refuse
with BudgetExceededError before a billable request, then settle from Usage
after the call.

budget_step_off_loop is how fairlib's async paths run one budget step:
inline for a budget without a day ledger, and on the ledger's own thread
for one with a ledger, so the ledger's file work never blocks the event
loop. It is fairlib's plumbing; an adapter reaches it through async with
on ModelInvocation.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import os
import threading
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
    fsync_directory,
    read_json_document,
    write_text_atomic,
)
from fairlib.core.posix_file_lock import PosixFileLock

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
    from fairlib.core.interfaces.llm import AbstractChatModel

logger = get_logger(__name__)

_T = TypeVar("_T")
_R = TypeVar("_R")

__all__ = [
    "BudgetScope",
    "CostBudget",
    "CostRates",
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


def estimate_messages_tokens(
    llm: "AbstractChatModel", messages: Sequence[Message]
) -> int:
    """Sum estimate_token_count over message contents; never raises on bad content."""
    total = 0
    for message in messages:
        try:
            content = (
                exact_str(message.content) if exact_isinstance(message, Message) else ""
            )
        except Exception:  # noqa: BLE001 - message is caller data
            content = ""
        try:
            total += int(llm.estimate_token_count(content))
        except Exception:  # noqa: BLE001 - estimator is adapter code
            total += len(content) // 4
    return max(0, total)


class CostBudget:
    """Session and calendar-day USD ceilings with a pre-call gate.

    Attach to an event bus so BudgetExceededEvent is published on ceiling
    crossings. Bind to a chat model (bind_cost_budget) so ModelInvocation
    and consume_model_stream reserve against the exact transported messages
    before provider I/O. gate_before_* is check-only (day figures can be
    stale during ledger I/O trouble); reserve_before_* is the enforced gate
    and holds headroom until release or settle.

    The shared day ledger (opt-in via day_ledger_path) is durable: every
    write fsyncs the file, and the directory once the lock is released.
    Each reserve, settle and release is one read-modify-write of it, under
    the budget's own lock, then an in-process gate for the ledger path
    (an unbounded wait, so budgets in one process take turns), then a
    cross-process flock that waits up to 30 s for another process, so
    concurrent charges never lose an update and DayLedgerBusyError means a
    peer process held the lock that long. The settle and release a busy or
    failing write cannot land are kept in process, logged, and written by
    the next transaction. Reads that only advise (the constructor, a day
    roll, gate_before_call) take no lock: every write is an atomic rename,
    so a read sees a whole file. Durable writes make one ledger a serial
    resource of roughly one write per two fsyncs.

    The methods are synchronous. The async paths (ModelInvocation under
    async with, and consume_model_stream) run them through
    budget_step_off_loop: on the ledger's own thread, in order, with
    BudgetExceededEvent published on the event-loop thread, so the loop
    never waits on the ledger. A ledger write made on an event-loop thread
    (a sync with in an async adapter body, or a CostBudget method called in
    async code) blocks the loop for its fsyncs and logs one warning per
    process.
    """

    def __init__(
        self,
        *,
        session_usd_ceiling: float = 0.0,
        day_usd_ceiling: float = 0.0,
        rates: Optional[CostRates] = None,
        estimated_completion_tokens: int = 0,
        day_ledger_path: Optional[Path] = None,
        events: Optional["AbstractEventBus"] = None,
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
        self._estimated_completion_tokens = max(0, int(estimated_completion_tokens))
        self._day_ledger_path = (
            Path(day_ledger_path) if day_ledger_path is not None else None
        )
        self._lock = threading.Lock()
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
        self._attachments: "weakref.WeakSet[AbstractEventBus]" = weakref.WeakSet()
        if events is not None:
            self.attach(events)

    def is_unbounded(self) -> bool:
        """True when neither session nor day ceiling gates spend (0 = unlimited)."""
        return self._session_ceiling <= 0.0 and self._day_ceiling <= 0.0

    @classmethod
    def from_settings(
        cls, *, events: Optional["AbstractEventBus"] = None
    ) -> "CostBudget":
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
            estimated_completion_tokens=int(
                getattr(budget, "estimated_completion_tokens", 0) or 0
            ),
            day_ledger_path=Path(ledger_raw) if ledger_raw else None,
            events=events,
        )

    @property
    def session_spent_usd(self) -> float:
        with self._lock:
            return self._session_spent

    @property
    def day_spent_usd(self) -> float:
        with self._lock:
            self._roll_day_if_needed()
            return self._day_spent

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved

    def attach(self, events: "AbstractEventBus") -> None:
        """Register a bus so BudgetExceededEvent is published on crossings.

        Re-attach of a known bus is a no-op. A second distinct bus adds another
        emitter so a factory-shared CostBudget can emit on every agent's bus
        without replacing the caller's. Buses are held weakly so build-per-request
        reuse does not pin dead agent buses.
        """
        with self._lock:
            self._attachments.add(events)

    def cost_usd(self, prompt_tokens: int, completion_tokens: int = 0) -> float:
        """USD for the given token counts at configured rates."""
        prompt = max(0, int(prompt_tokens))
        completion = max(0, int(completion_tokens))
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
        """Fail closed after settle/release ledger I/O failed (paid reply kept)."""
        with self._lock:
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
            self.mark_ledger_unusable(exc)

    def _raise_if_ledger_unusable_locked(self) -> None:
        if not self._ledger_unusable:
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
        self._ledger_unusable = False
        return True

    def gate_before_call(self, estimated_usd: float) -> None:
        """Check-only refuse when estimate would cross a ceiling; does not reserve.

        Advisory only: the day figure can be stale during ledger I/O trouble.
        reserve_before_call is the enforced gate.
        """
        with self._lock:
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
        with self._lock:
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
                    self._day_spent = updated
                    self._holds.append((day_key, estimate))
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
        with self._lock:
            removed = self._take_holds_locked(amount)
            self._reserved = max(0.0, self._reserved - amount)
            if self._day_ledger_path is not None and removed:
                self._apply_day_deltas_locked(_undo_deltas(removed), 0.0)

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
        with self._lock:
            removed = self._take_holds_locked(reserve)
            self._reserved = max(0.0, self._reserved - reserve)
            self._roll_day_if_needed()
            session_before = self._session_spent
            # One ledger write undoes the provisionals and charges today.
            day_before = self._apply_day_deltas_locked(_undo_deltas(removed), amount)
            if amount > 0.0:
                self._session_spent += amount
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
        return self.cost_usd(prompt_n, completion_n)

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
        with self._lock:
            self._roll_day_if_needed()
            session_before = self._session_spent
            # Day first, so a corrupt ledger cannot leave session advanced
            # while the shared day ledger silently under-counts.
            day_before = self._apply_day_deltas_locked({}, amount)
            self._session_spent += amount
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
        with self._lock:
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
        today = _utc_day_key()
        if today == self._day_key:
            return
        self._day_key = today
        self._day_spent = self._load_day_spent(today)
        self._day_crossed = False

    def _load_day_spent(self, day_key: str) -> float:
        """Read one day's spend without a lock, deferred deltas included.

        Every ledger write is an atomic rename, so the read sees a whole
        file; the deferred deltas are written by the next transaction.
        """
        if self._day_ledger_path is None:
            return 0.0
        path = self._day_ledger_path
        data = self._read_ledger_object_unlocked(path)
        return self._require_day_usd(data, day_key, path) + (
            self._pending_day_deltas.get(day_key, 0.0)
        )

    def _sync_day_spent_locked(self) -> float:
        """Refresh in-memory day spend from disk without a lock (caller holds self._lock)."""
        if self._day_ledger_path is None:
            return self._day_spent
        self._day_spent = self._load_day_spent(self._day_key)
        return self._day_spent

    def _ledger_lane(self) -> "_LedgerLane":
        """This budget's ledger lane, kept alive for as long as the budget is."""
        path = self._day_ledger_path
        if path is None:
            raise ConfigurationError("this CostBudget has no day ledger.")
        lane = _ledger_lane(path)
        self._lane = lane
        return lane

    def _ledger_transaction(self, change: Callable[[dict], _R]) -> _R:
        """Run one read-modify-write of the day ledger; return what change returns.

        The caller holds self._lock; the lock order is that lock, the
        ledger's in-process gate, then the cross-process flock. Deferred
        deltas are folded into the document before change sees it, and are
        cleared only once the write lands. The document is written once,
        when it changed, and the directory is fsynced after both locks are
        released. Nothing is written when change raises.
        """
        _warn_if_on_an_event_loop()
        path = self._day_ledger_path
        if path is None:
            raise ConfigurationError("this CostBudget has no day ledger.")
        written = False
        with self._ledger_lane().gate, _DayLedgerFileLock(path):
            data = self._read_ledger_object_unlocked(path)
            before = dict(data)
            for day_key, delta in self._pending_day_deltas.items():
                data[day_key] = max(
                    0.0, self._require_day_usd(data, day_key, path) + delta
                )
            result = change(data)
            if data != before:
                write_text_atomic(
                    path, json.dumps(data, sort_keys=True), sync_directory=False
                )
                written = True
            self._pending_day_deltas.clear()
        if written:
            fsync_directory(path.parent)
        return result

    def _apply_day_deltas_locked(self, undo: Dict[str, float], charge: float) -> float:
        """Undo provisional holds per day, then add charge to today.

        Returns today's spend between the two: what the charge is measured
        against. With a ledger this is one transaction. A busy lock or an
        OSError keeps every delta in process, logged, for the next
        transaction to write; a corrupt ledger raises ConfigurationError.
        The caller holds self._lock.
        """
        today = self._day_key
        path = self._day_ledger_path
        if path is None:
            before = self._day_spent
            self._day_spent = max(0.0, self._day_spent + charge)
            return before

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
            for day_key, delta in undo.items():
                self._defer_day_delta_locked(day_key, delta)
            before = self._day_spent
            if charge > 0.0:
                self._defer_day_delta_locked(today, charge)
            return before
        self._day_spent = after
        return before

    def _defer_day_delta_locked(self, day_key: str, delta: float) -> None:
        """Keep a delta in process until the next ledger transaction writes it."""
        self._pending_day_deltas[day_key] = (
            self._pending_day_deltas.get(day_key, 0.0) + delta
        )
        if day_key == self._day_key:
            self._day_spent = max(0.0, self._day_spent + delta)

    @staticmethod
    def _require_day_usd(data: dict, day_key: str, path: Path) -> float:
        if day_key not in data:
            return 0.0
        parsed = optional_float(data.get(day_key))
        if parsed is None:
            raise ConfigurationError(
                f"day ledger at {path} has a non-numeric USD value for {day_key}."
            )
        return float(parsed)

    @staticmethod
    def _read_day_spent_unlocked(path: Path, day_key: str) -> float:
        data = CostBudget._read_ledger_object_unlocked(path)
        return CostBudget._require_day_usd(data, day_key, path)

    @staticmethod
    def _read_ledger_object_unlocked(path: Path) -> dict:
        """Read the day ledger with the strict persisted-file reader.

        A missing ledger is an empty day. One that is not valid UTF-8 or one
        JSON value, repeats a day, holds a number too long to read, nests
        too deep, cannot be read or is not an object is a ConfigurationError,
        so the budget fails closed on it.
        """
        if not path.is_file():
            return {}
        try:
            data = read_json_document(path, what="Day ledger")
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
    out of it means another process held the lock that long. The class
    attributes are what tests patch.
    """

    _LOCK_TIMEOUT_S = 30.0
    _LOCK_RETRY_S = 0.02

    def __init__(self, ledger_path: Path) -> None:
        lock_path = _ledger_lock_path(ledger_path)
        super().__init__(
            lock_path,
            timeout_s=self._LOCK_TIMEOUT_S,
            retry_s=self._LOCK_RETRY_S,
            busy_error=DayLedgerBusyError,
            busy_message=(
                f"could not lock day ledger at {lock_path} "
                f"within {self._LOCK_TIMEOUT_S:.2f}s: another process held it"
            ),
        )


def _ledger_lock_path(ledger_path: Path) -> Path:
    return ledger_path.with_suffix(ledger_path.suffix + ".lock")


def _undo_deltas(removed: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    """The per-day ledger deltas that undo the given provisional holds."""
    deltas: Dict[str, float] = {}
    for day_key, part in removed:
        deltas[day_key] = deltas.get(day_key, 0.0) - part
    return deltas


class _LedgerLane:
    """One ledger path's in-process gate and the one thread its async steps run on.

    Every CostBudget on the path holds the same lane, so the lane, and its
    thread, live until the last of them is collected.
    """

    def __init__(self) -> None:
        self.gate = threading.Lock()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fairlib-day-ledger"
        )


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


_on_loop_warned = False


def _warn_if_on_an_event_loop() -> None:
    """Log once per process when a ledger write runs on an event-loop thread."""
    global _on_loop_warned
    if _on_loop_warned:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    _on_loop_warned = True
    logger.warning(
        "A CostBudget day-ledger write is running on an event-loop thread and "
        "blocks the loop for its fsyncs. An adapter's ainvoke opens "
        "self._invocation(messages) with async with, and async code charges a "
        "budget through ModelInvocation or consume_model_stream, which run the "
        "ledger on its own thread."
    )


_EVENT_SINK: ContextVar[Optional[List[Tuple[CostBudget, BudgetExceededEvent]]]] = (
    ContextVar("fairlib_budget_event_sink", default=None)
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
    is handed back. An undo that raises is logged and the cancellation still
    propagates. An exception the step raises propagates; under a
    cancellation it is logged and becomes the cause of the CancelledError.
    """
    if budget._day_ledger_path is None:
        return step()
    lane = budget._ledger_lane()
    collected: List[Tuple[CostBudget, BudgetExceededEvent]] = []

    def on_ledger_thread() -> _T:
        _EVENT_SINK.set(collected)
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
