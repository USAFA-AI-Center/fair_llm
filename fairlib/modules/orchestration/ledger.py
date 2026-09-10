"""Per-run resource ledger that signals the first crossed limit."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

from fairlib.core.budget import CostBudget
from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.events import ResourceLimitCrossedEvent
from fairlib.core.interfaces.orchestration import AbstractResourceLedger, RunLimits

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus

__all__ = ["RunResourceLedger"]


class RunResourceLedger(AbstractResourceLedger):
    """Watches USD and EXTERNAL call counts for one supervised run.

    Optionally wraps a CostBudget so orchestration and the agent gate share
    one spend truth. Emits ResourceLimitCrossedEvent on the first cross.
    """

    def __init__(
        self,
        run_id: str,
        limits: Optional[RunLimits] = None,
        *,
        budget: Optional[CostBudget] = None,
        events: Optional["AbstractEventBus"] = None,
    ) -> None:
        if not run_id:
            raise ConfigurationError("run_id must be a non-empty string.")
        self._run_id = run_id
        self._limits = limits or RunLimits()
        self._budget = budget
        self._events = events
        self._lock = threading.Lock()
        self._usd = 0.0
        self._external_calls = 0
        self._first_crossed: Optional[str] = None

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def usd_spent(self) -> float:
        with self._lock:
            return self._usd

    @property
    def external_calls(self) -> int:
        with self._lock:
            return self._external_calls

    def record_usd(self, amount: float) -> None:
        value = max(0.0, float(amount))
        if value == 0.0:
            return
        if self._budget is not None:
            self._budget.settle_usd(value)
        with self._lock:
            self._usd += value
            self._check_locked("usd", self._usd, float(self._limits.usd_ceiling))

    def record_external_call(self, count: int = 1) -> None:
        n = max(0, int(count))
        if n == 0:
            return
        with self._lock:
            self._external_calls += n
            self._check_locked(
                "external_tool",
                float(self._external_calls),
                float(self._limits.external_call_ceiling),
            )

    def crossed(self) -> Optional[str]:
        with self._lock:
            return self._first_crossed

    def _check_locked(self, resource: str, observed: float, limit: float) -> None:
        if limit <= 0.0:
            return
        if observed <= limit:
            return
        first = self._first_crossed is None
        if first:
            self._first_crossed = resource
            if self._events is not None:
                self._events.emit(
                    ResourceLimitCrossedEvent(
                        run_id=self._run_id,
                        resource=resource,
                        limit=limit,
                        observed=observed,
                    )
                )
        raise BudgetExceededError(
            (
                f"run {self._run_id} crossed {resource} limit: "
                f"observed {observed}, limit {limit}."
            ),
            scope=resource,
            limit=limit,
            observed=observed,
            estimate=None,
        )
