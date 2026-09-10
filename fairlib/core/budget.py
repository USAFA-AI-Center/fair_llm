"""Token and cost budgeting for billable model calls.

CostBudget is the pre-call gate and post-call settler for session and
calendar-day spend ceilings. 0 on any ceiling means unlimited (the same
convention as limits.py). Callers estimate with estimate_token_count times
configured USD rates, refuse with BudgetExceededError before a billable
request, then settle from ModelInvocationEvent / Usage after the call.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.events import BudgetExceededEvent, ModelInvocationEvent
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    optional_float,
    optional_int,
)
from fairlib.core.message import Message, Usage

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
    from fairlib.core.interfaces.llm import AbstractChatModel

__all__ = [
    "BudgetScope",
    "CostBudget",
    "CostRates",
    "default_external_call_ceiling",
    "estimate_messages_tokens",
]


class BudgetScope(str, Enum):
    """Which ceiling BudgetExceededError / BudgetExceededEvent names."""

    SESSION = "session"
    DAY = "day"
    EXTERNAL_TOOL = "external_tool"


@dataclass(frozen=True)
class CostRates:
    """USD charged per prompt and completion token. 0 means free / unpriced."""

    usd_per_prompt_token: float = 0.0
    usd_per_completion_token: float = 0.0


def default_external_call_ceiling(max_steps: int, max_actions_per_turn: int) -> int:
    """Per-run EXTERNAL tool-call ceiling implied by multi-tool turn knobs."""
    steps = max(1, int(max_steps))
    actions = max(1, int(max_actions_per_turn))
    return steps * actions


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
    the ledger. gate_before_call raises BudgetExceededError when the
    estimated cost would cross a finite ceiling.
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
        self._session_ceiling = float(session_usd_ceiling)
        self._day_ceiling = float(day_usd_ceiling)
        self._rates = rates or CostRates()
        self._estimated_completion_tokens = max(0, int(estimated_completion_tokens))
        self._day_ledger_path = (
            Path(day_ledger_path) if day_ledger_path is not None else None
        )
        self._lock = threading.Lock()
        self._session_spent = 0.0
        self._day_key = _utc_day_key()
        self._day_spent = self._load_day_spent(self._day_key)
        self._session_crossed = False
        self._day_crossed = False
        self._events = events
        self._attached = False
        if events is not None:
            self.attach(events)

    @classmethod
    def from_settings(
        cls, *, events: Optional["AbstractEventBus"] = None
    ) -> "CostBudget":
        """Build from limits.budget.*; all ceilings default to unlimited (0)."""
        from fairlib.core.config import settings

        budget = getattr(getattr(settings, "limits", None), "budget", None)
        if budget is None:
            return cls(events=events)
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

    def attach(self, events: "AbstractEventBus") -> None:
        """Subscribe once so completed invocations settle actual usage."""
        if self._attached and self._events is events:
            return
        self._events = events
        events.subscribe(ModelInvocationEvent, self._on_invocation)
        self._attached = True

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

    def gate_before_call(self, estimated_usd: float) -> None:
        """Refuse when estimated_usd would cross a finite session or day ceiling."""
        estimate = max(0.0, float(estimated_usd))
        with self._lock:
            self._roll_day_if_needed()
            if self._would_cross(self._session_ceiling, self._session_spent, estimate):
                first = not self._session_crossed
                self._session_crossed = True
                self._raise_exceeded(
                    scope=BudgetScope.SESSION,
                    ceiling=self._session_ceiling,
                    observed=self._session_spent,
                    estimate=estimate,
                    emit=first,
                )
            if self._would_cross(self._day_ceiling, self._day_spent, estimate):
                first = not self._day_crossed
                self._day_crossed = True
                self._raise_exceeded(
                    scope=BudgetScope.DAY,
                    ceiling=self._day_ceiling,
                    observed=self._day_spent,
                    estimate=estimate,
                    emit=first,
                )

    def gate_before_model(
        self,
        llm: "AbstractChatModel",
        messages: Sequence[Message],
        *,
        completion_tokens: Optional[int] = None,
    ) -> None:
        """Estimate the next model call and gate on it."""
        self.gate_before_call(
            self.estimate_call_usd(llm, messages, completion_tokens=completion_tokens)
        )

    def settle_usage(self, usage: Optional[Usage]) -> None:
        """Add actual provider usage to session and day spend."""
        if usage is None:
            return
        prompt = optional_int(usage.prompt_tokens) or 0
        completion = optional_int(usage.completion_tokens) or 0
        self.settle_usd(self.cost_usd(prompt, completion))

    def settle_usd(self, usd: float) -> None:
        """Add a positive USD amount to the ledgers."""
        amount = max(0.0, float(usd))
        if amount == 0.0:
            return
        with self._lock:
            self._roll_day_if_needed()
            self._session_spent += amount
            self._day_spent += amount
            self._persist_day_spent()

    def _on_invocation(self, event: ModelInvocationEvent) -> None:
        if event.usage is None:
            return
        self.settle_usage(event.usage)

    @staticmethod
    def _would_cross(ceiling: float, observed: float, estimate: float) -> bool:
        return ceiling > 0.0 and (observed + estimate) > ceiling

    def _raise_exceeded(
        self,
        *,
        scope: BudgetScope,
        ceiling: float,
        observed: float,
        estimate: float,
        emit: bool,
    ) -> None:
        if emit:
            self._emit_exceeded(
                scope=scope,
                limit=ceiling,
                observed=observed,
                estimate=estimate,
            )
        raise BudgetExceededError(
            (
                f"{scope.value} budget exceeded: spent {observed:.6f} USD, "
                f"estimate {estimate:.6f} USD, ceiling {ceiling:.6f} USD."
            ),
            scope=scope.value,
            limit=ceiling,
            observed=observed,
            estimate=estimate,
        )

    def _emit_exceeded(
        self,
        *,
        scope: BudgetScope,
        limit: float,
        observed: float,
        estimate: float,
    ) -> None:
        if self._events is None:
            return
        self._events.emit(
            BudgetExceededEvent(
                scope=scope.value,
                limit=limit,
                observed=observed,
                estimate=estimate,
            )
        )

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
            return 0.0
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
        return float(optional_float(data.get(day_key)) or 0.0)

    def _persist_day_spent(self) -> None:
        if self._day_ledger_path is None:
            return
        path = self._day_ledger_path
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if exact_isinstance(loaded, dict):
                    data = loaded
            except (OSError, json.JSONDecodeError):
                data = {}
        data[self._day_key] = self._day_spent
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        tmp.replace(path)


def _utc_day_key() -> str:
    return datetime.now(timezone.utc).date().isoformat()
