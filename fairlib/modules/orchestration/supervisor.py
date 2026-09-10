"""Supervisor that restarts crashed runs with capped exponential backoff."""

from __future__ import annotations

from typing import List, Sequence

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.orchestration import (
    AbstractSupervisor,
    RestartRecord,
    RunLimits,
)

__all__ = ["CrashRestartSupervisor", "RestartBudgetExceeded"]


class RestartBudgetExceeded(FairlibError):
    """Raised when a supervised run exhausts its restart cap (a crash loop)."""

    def __init__(self, message: str, *, max_restarts: int, attempts: int) -> None:
        super().__init__(message)
        self.max_restarts = max_restarts
        self.attempts = attempts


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
        backoff = min(
            self._limits.max_backoff_seconds,
            self._limits.base_backoff_seconds * (2 ** (attempt - 1)),
        )
        record = RestartRecord(
            attempt=attempt,
            reason=reason or "crash",
            backoff_seconds=float(backoff),
        )
        self._history.append(record)
        return record

    def lineage(self) -> Sequence[RestartRecord]:
        return tuple(self._history)

    def can_restart(self) -> bool:
        return len(self._history) < self._limits.max_restarts
