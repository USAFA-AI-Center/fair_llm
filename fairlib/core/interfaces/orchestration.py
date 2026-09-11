"""Abstracts for single-node orchestration primitives.

Concrete implementations live under fairlib.modules.orchestration. These
types are durable-queue and restart-budget building blocks; they are not a
crash-resume runner. A future runner must claim with a lease, resume from
AgentCheckpoint, and charge spend through CostBudget.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class JobStatus(str, Enum):
    """Lifecycle of one queued job."""

    PENDING = "pending"
    CLAIMED = "claimed"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class JobRecord:
    """One durable work item in the orchestration queue."""

    job_id: str
    payload: Mapping[str, Any]
    status: JobStatus = JobStatus.PENDING
    attempt: int = 0
    worker_id: Optional[str] = None
    last_error: Optional[str] = None
    lineage: tuple[str, ...] = ()
    # Monotonic claim fence: reclaim issues a new token; prior workers must
    # stop when confirm_claim / complete rejects the stale token.
    lease_token: Optional[str] = None


@dataclass(frozen=True)
class RestartRecord:
    """One restart in a supervised run's lineage."""

    attempt: int
    reason: str
    backoff_seconds: float


@dataclass
class RunLimits:
    """Hard ceilings a resource ledger watches for one supervised run."""

    usd_ceiling: float = 0.0
    external_call_ceiling: int = 0
    max_restarts: int = 3
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 30.0


class AbstractWorkQueue(abc.ABC):
    """Durable work queue with atomic claim so two workers never take one job."""

    @abc.abstractmethod
    def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        """Persist a pending job and return its record."""
        ...

    @abc.abstractmethod
    def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        """Atomically claim one pending job, or None when the queue is empty."""
        ...

    @abc.abstractmethod
    def complete(
        self,
        job_id: str,
        *,
        succeeded: bool,
        error: Optional[str] = None,
        worker_id: str,
        lease_token: str,
    ) -> JobRecord:
        """Mark a claimed job finished; only the live claim generation may complete.

        ``lease_token`` is required and must match the active claim fence so a
        stale same-worker generation cannot finish a reclaimed job.
        """
        ...

    @abc.abstractmethod
    def get(self, job_id: str) -> Optional[JobRecord]:
        """Return a job by id, or None when unknown."""
        ...

    @abc.abstractmethod
    def list_jobs(self, *, status: Optional[JobStatus] = None) -> Sequence[JobRecord]:
        """Return jobs, optionally filtered by status."""
        ...


class AbstractResourceLedger(abc.ABC):
    """Per-run accumulator that signals the first time a limit is crossed."""

    @abc.abstractmethod
    def record_usd(self, amount: float) -> None:
        """Add USD spend for this run."""
        ...

    @abc.abstractmethod
    def record_external_call(self, count: int = 1) -> None:
        """Add EXTERNAL tool-call counts for this run."""
        ...

    @abc.abstractmethod
    def crossed(self) -> Optional[str]:
        """Return the resource name first crossed, or None."""
        ...


class AbstractSupervisor(abc.ABC):
    """Restarts crashed runs with capped backoff and tracks restart lineage."""

    @abc.abstractmethod
    def record_crash(self, *, reason: str) -> RestartRecord:
        """Record a crash and return the restart plan (or raise when capped)."""
        ...

    @abc.abstractmethod
    def lineage(self) -> Sequence[RestartRecord]:
        """Return the ordered restart lineage for this run."""
        ...

    @abc.abstractmethod
    def can_restart(self) -> bool:
        """True when another restart is still within the cap."""
        ...
