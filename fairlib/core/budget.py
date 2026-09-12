"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). Callers estimate with estimate_token_count times
configured USD rates, reserve the estimate until the call finishes, refuse
with BudgetExceededError before a billable request, then settle from
ModelInvocationEvent / Usage after the call.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Deque, List, Optional, Sequence, Tuple

from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
)
from fairlib.core.events import BudgetExceededEvent, ModelInvocationEvent
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    optional_float,
    optional_int,
)
from fairlib.core.message import Message, Usage

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus, SubscriptionHandle
    from fairlib.core.interfaces.llm import AbstractChatModel

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "estimate_messages_tokens",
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

    Attach to an event bus so completed ModelInvocationEvent usage settles
    the ledger. Bind to a chat model (bind_cost_budget) so ModelInvocation
    and consume_model_stream reserve against the exact transported messages
    before provider I/O. gate_before_* is check-only; reserve_before_* holds
    headroom until release or settle.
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
        # Weak refs so a shared/factory-reused budget does not pin dead agent buses.
        self._attachments: List[
            Tuple["weakref.ReferenceType[AbstractEventBus]", "SubscriptionHandle"]
        ] = []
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
        """Subscribe so completed invocations settle; one budget may use many buses.

        Re-attach of a known bus is a no-op. A second distinct bus adds another
        subscription so a factory-shared CostBudget can emit on every agent's bus
        without replacing the caller's. Buses are held weakly so build-per-request
        reuse does not grow `_attachments` without bound (S-17).
        """
        self._prune_dead_attachments()
        for bus_ref, _handle in self._attachments:
            if bus_ref() is events:
                return
        handle = events.subscribe(ModelInvocationEvent, self._on_invocation)
        self._attachments.append((weakref.ref(events), handle))

    def _prune_dead_attachments(self) -> None:
        """Drop weakrefs whose buses were collected."""
        self._attachments = [
            (bus_ref, handle)
            for bus_ref, handle in self._attachments
            if bus_ref() is not None
        ]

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
        except (ConfigurationError, OSError):
            return False

    def gate_before_call(self, estimated_usd: float) -> None:
        """Check-only refuse when estimate would cross a ceiling; does not reserve."""
        with self._lock:
            self._raise_if_ledger_unusable_locked()
        self._check_estimate(estimated_usd)

    def reserve_before_call(self, estimated_usd: float) -> float:
        """Reserve estimate against session/day ceilings; return reserved USD.

        With a shared day ledger, the estimate is written to disk under flock so
        other processes see in-flight headroom (ponytail: orphaned provisionals
        after a crash inflate day spend until the ledger is edited; upgrade:
        lease TTL on provisionals).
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
                        tmp = path.with_suffix(path.suffix + ".tmp")
                        tmp.write_text(
                            json.dumps(data, sort_keys=True), encoding="utf-8"
                        )
                        tmp.replace(path)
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

    def _on_invocation(self, event: ModelInvocationEvent) -> None:
        # ModelInvocation / consume_model_stream settle via consume_reservation
        # and emit reserved_usd=0 afterward. Only consume here when a legacy
        # emitter still places a positive reserve on the event.
        reserved = max(0.0, float(getattr(event, "reserved_usd", 0.0) or 0.0))
        if reserved > 0.0:
            self.consume_reservation(reserved, event.usage)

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
        self._prune_dead_attachments()
        for bus_ref, _handle in self._attachments:
            bus = bus_ref()
            if bus is not None:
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
        try:
            with self._ledger_file_lock():
                data = self._read_ledger_object_unlocked(path)
                self._flush_pending_into_unlocked(data, path)
                return self._require_day_usd(data, day_key, path)
        except (DayLedgerBusyError, OSError):
            # Busy or flush write failure: keep pending/in-process totals.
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
        except (DayLedgerBusyError, OSError):
            # Busy lock or flush OSError must not escape settle/release: pending
            # map still holds deferred spend; reconcile on the next healthy lock.
            pass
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
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
                tmp.replace(path)
                if day_key == self._day_key:
                    self._day_spent = updated
                return updated
        except (DayLedgerBusyError, OSError):
            # Busy lock or transient write failure: keep spend in-process and
            # flush on the next successful lock (fail-closed stays for corrupt).
            # ponytail: peers reading the shared JSON cannot see these deltas
            # until flush (brief day-ceiling overshoot risk under contention);
            # upgrade: durable sidecar / lease TTL visible under a second lock.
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
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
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
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(
                f"day ledger at {path} is unreadable or corrupt: {exc}"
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


class _DayLedgerFileLock:
    """POSIX flock on a sibling .lock file; fail closed if locking is unavailable.

    Uses LOCK_NB with a bounded retry off the event loop so a stuck peer cannot
    freeze a sync caller for an unbounded wait. On a running asyncio loop the
    first BlockingIOError raises DayLedgerBusyError immediately (no time.sleep)
    so reserve/settle under CostBudget._lock cannot stall the loop.
    """

    _LOCK_TIMEOUT_S = 0.5
    _LOCK_RETRY_S = 0.02

    def __init__(self, ledger_path: Path) -> None:
        self._lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
        self._handle = None

    @staticmethod
    def _running_on_asyncio_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    def __enter__(self) -> "_DayLedgerFileLock":
        if fcntl is None:
            raise ConfigurationError(
                "day ledger cross-process locking requires fcntl (POSIX)."
            )
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self._lock_path, "a+", encoding="utf-8")
        on_loop = self._running_on_asyncio_loop()
        deadline = time.monotonic() + self._LOCK_TIMEOUT_S
        while True:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if on_loop or time.monotonic() >= deadline:
                    self._handle.close()
                    self._handle = None
                    raise DayLedgerBusyError(
                        f"could not lock day ledger at {self._lock_path} "
                        f"within {self._LOCK_TIMEOUT_S:.2f}s"
                    )
                time.sleep(self._LOCK_RETRY_S)
            except OSError as exc:
                self._handle.close()
                self._handle = None
                raise ConfigurationError(
                    f"could not lock day ledger at {self._lock_path}: {exc}"
                ) from exc

    def __exit__(self, *args: object) -> None:
        if self._handle is not None:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None


def _utc_day_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()
