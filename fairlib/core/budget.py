"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). Callers estimate with estimate_token_count times
configured USD rates, reserve the estimate until the call finishes, refuse
with BudgetExceededError before a billable request, then settle from Usage
after the call.
"""

from __future__ import annotations

import json
import math
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Deque, Iterator, Optional, Sequence, Tuple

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
from fairlib.core.persistence import read_json_document, write_text_atomic
from fairlib.core.posix_file_lock import PosixFileLock

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
    from fairlib.core.interfaces.llm import AbstractChatModel

logger = get_logger(__name__)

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
    write goes through write_text_atomic, which fsyncs the file and its
    directory. Each reserve, settle and release reads, changes and writes
    it under a cross-process flock (a bounded worst-case 0.5 s wait) and
    the budget's own lock, so concurrent charges never lose an update. The
    methods are synchronous; the async paths (ModelInvocation under async
    with, and consume_model_stream) call them in a worker thread, so the
    ledger is written off the event loop.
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
        # Lock-timeout deltas kept in-process until the next successful flock.
        self._pending_day_deltas: dict[str, float] = {}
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
        path = self._day_ledger_path
        try:
            with self._ledger_file_lock():
                data = self._read_ledger_object_unlocked(path)
                self._flush_pending_into_unlocked(data, path)
            self._ledger_unusable = False
            return True
        # A busy lock intentionally propagates as DayLedgerBusyError.
        except (ConfigurationError, OSError):
            return False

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
                path.parent.mkdir(parents=True, exist_ok=True)
                with self._ledger_file_lock():
                    data = self._read_ledger_object_unlocked(path)
                    self._flush_pending_into_unlocked(data, path)
                    day_spent = self._require_day_usd(data, self._day_key, path)
                    event, error = self._refuse_estimate_locked(
                        estimate, day_observed=day_spent
                    )
                    if error is None:
                        updated = day_spent + estimate
                        data[self._day_key] = updated
                        write_text_atomic(path, json.dumps(data, sort_keys=True))
                        self._day_spent = updated
                        self._holds.append((self._day_key, estimate))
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
            if self._day_ledger_path is not None:
                for day_key, part in removed:
                    self._persist_day_delta_for_key_locked(day_key, -part)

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
            if self._day_ledger_path is not None:
                for day_key, part in removed:
                    self._persist_day_delta_for_key_locked(day_key, -part)
            self._roll_day_if_needed()
            session_before = self._session_spent
            day_before = (
                self._sync_day_spent_locked()
                if self._day_ledger_path is not None
                else self._day_spent
            )
            if amount > 0.0:
                self._day_spent = self._persist_day_delta_locked(amount)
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
            day_before = (
                self._sync_day_spent_locked()
                if self._day_ledger_path is not None
                else self._day_spent
            )
            # Persist day first so a disk failure cannot leave session advanced
            # while the shared day ledger silently under-counts.
            self._day_spent = self._persist_day_delta_locked(amount)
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
        if self._day_ledger_path is None:
            return 0.0
        path = self._day_ledger_path
        if not path.is_file():
            return self._pending_day_deltas.get(day_key, 0.0)
        data: Optional[dict] = None
        try:
            with self._ledger_file_lock():
                data = self._read_ledger_object_unlocked(path)
                self._flush_pending_into_unlocked(data, path)
                return self._require_day_usd(data, day_key, path)
        except DayLedgerBusyError:
            # Lock never acquired: keep pending/in-process totals only.
            return self._pending_day_deltas.get(day_key, 0.0)
        except OSError as exc:
            # Keep the already-read total (may already include a pending delta).
            logger.warning(
                "day ledger load deferred for %s after I/O error: %s: %s",
                path,
                exception_type_name(exc),
                exception_text(exc),
            )
            if data is not None:
                return self._require_day_usd(data, day_key, path)
            return self._pending_day_deltas.get(day_key, 0.0)

    def _sync_day_spent_locked(self) -> float:
        """Refresh in-memory day spend from disk (caller holds self._lock)."""
        if self._day_ledger_path is None:
            return self._day_spent
        path = self._day_ledger_path
        try:
            with self._ledger_file_lock():
                data = self._read_ledger_object_unlocked(path)
                self._flush_pending_into_unlocked(data, path)
                self._day_spent = self._require_day_usd(data, self._day_key, path)
        except DayLedgerBusyError:
            # Busy lock must not escape settle/release: pending map still holds
            # deferred spend; reconcile on the next healthy lock.
            pass
        except OSError as exc:
            # Flush OSError: keep prior _day_spent (do not discard a known total).
            logger.warning(
                "day ledger sync deferred for %s after I/O error: %s: %s",
                path,
                exception_type_name(exc),
                exception_text(exc),
            )
        return self._day_spent

    def _persist_day_delta_locked(self, amount: float) -> float:
        """Add amount to the current day ledger under file lock; fail closed on corrupt."""
        return self._persist_day_delta_for_key_locked(self._day_key, amount)

    def _persist_day_delta_for_key_locked(self, day_key: str, amount: float) -> float:
        """Add amount to a specific day key; return that day's updated total."""
        if self._day_ledger_path is None:
            if day_key == self._day_key:
                self._day_spent += amount
                if self._day_spent < 0.0:
                    self._day_spent = 0.0
                return self._day_spent
            return 0.0
        path = self._day_ledger_path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._ledger_file_lock():
                data = self._read_ledger_object_unlocked(path)
                self._flush_pending_into_unlocked(data, path)
                current = self._require_day_usd(data, day_key, path)
                updated = current + amount
                if updated < 0.0:
                    updated = 0.0
                data[day_key] = updated
                write_text_atomic(path, json.dumps(data, sort_keys=True))
                if day_key == self._day_key:
                    self._day_spent = updated
                return updated
        except (DayLedgerBusyError, OSError):
            # Busy lock or transient write failure: keep spend in-process and
            # flush on the next successful lock (fail-closed stays for corrupt).
            # known limitation: peers reading the shared JSON cannot see these
            # deltas until flush (brief day-ceiling overshoot risk under
            # contention); upgrade: durable sidecar / lease TTL visible under a
            # second lock.
            self._pending_day_deltas[day_key] = (
                self._pending_day_deltas.get(day_key, 0.0) + amount
            )
            if day_key == self._day_key:
                self._day_spent += amount
                if self._day_spent < 0.0:
                    self._day_spent = 0.0
                return self._day_spent
            return self._pending_day_deltas.get(day_key, 0.0)

    def _flush_pending_into_unlocked(self, data: dict, path: Path) -> None:
        """Merge lock-timeout deltas into data; clear pending only after replace."""
        if not self._pending_day_deltas:
            return
        for day_key, delta in self._pending_day_deltas.items():
            current = self._require_day_usd(data, day_key, path)
            updated = current + delta
            if updated < 0.0:
                updated = 0.0
            data[day_key] = updated
        write_text_atomic(path, json.dumps(data, sort_keys=True))
        self._pending_day_deltas.clear()

    def _ledger_file_lock(self):
        """Exclusive lock around the day-ledger file for cross-process settle."""
        if self._day_ledger_path is None:
            return _NullFileLock()
        return _DayLedgerFileLock(self._day_ledger_path)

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


class _NullFileLock:
    def __enter__(self) -> "_NullFileLock":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _DayLedgerFileLock(PosixFileLock):
    """Day-ledger flock; class attrs kept for tests that monkeypatch timeouts."""

    _LOCK_TIMEOUT_S = 0.5
    _LOCK_RETRY_S = 0.02

    def __init__(self, ledger_path: Path) -> None:
        lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
        super().__init__(
            lock_path,
            timeout_s=self._LOCK_TIMEOUT_S,
            retry_s=self._LOCK_RETRY_S,
            busy_error=DayLedgerBusyError,
            busy_message=(
                f"could not lock day ledger at {lock_path} "
                f"within {self._LOCK_TIMEOUT_S:.2f}s"
            ),
        )


def _utc_day_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()
