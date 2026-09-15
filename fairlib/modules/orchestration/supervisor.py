"""Supervisor that records crash lineage and capped exponential backoff.

Bookkeeping only: this class does not restart a run, reclaim a queue claim,
or resume from AgentCheckpoint.
"""

from __future__ import annotations

from typing import List, Sequence

from fairlib.core.errors import ConfigurationError, RestartBudgetExceeded
from fairlib.core.interfaces.orchestration import (
    AbstractSupervisor,
    RestartRecord,
    RunLimits,
)

__all__ = ["CrashRestartSupervisor"]


class CrashRestartSupervisor(AbstractSupervisor):
    """Tracks restart lineage and computes capped exponential backoff."""

    def __init__(self, limits: RunLimits | None = None) -> None:
        self._limits = limits or RunLimits()
        if self._limits.max_restarts < 0:
            raise ConfigurationError("max_restarts must be >= 0.")
        self._history: List[RestartRecord] = []

    def record_crash(self, *, reason: str) -> RestartRecord:
        if not self.can_restart():
            raise RestartBudgetExceeded(
                (
                    f"restart budget exhausted after {len(self._history)} "
                    f"crash(es); max_restarts={self._limits.max_restarts}."
                ),
                max_restarts=self._limits.max_restarts,
                attempts=len(self._history),
            )
        attempt = len(self._history) + 1
        # Cap the exponent so 2**(attempt-1) never overflows float (AF-08).
        growth = self._limits.base_backoff_seconds
        max_backoff = self._limits.max_backoff_seconds
        if growth <= 0.0 or max_backoff <= 0.0:
            backoff = 0.0
        else:
            doublings = 0
            while doublings < (attempt - 1) and growth < max_backoff:
                next_growth = growth * 2.0
                if next_growth > max_backoff or next_growth == float("inf"):
                    growth = max_backoff
                    break
                growth = next_growth
                doublings += 1
            backoff = min(max_backoff, growth)
        record = RestartRecord(
            attempt=attempt, reason=reason, backoff_seconds=float(backoff)
        )
        self._history.append(record)
        return record

    def can_restart(self) -> bool:
        return len(self._history) < self._limits.max_restarts

    def lineage(self) -> Sequence[RestartRecord]:
        return tuple(self._history)
