"""Abstracts for single-node orchestration.

Concrete implementations live under fairlib.modules.orchestration. A runner
claims with a lease, resumes from AgentCheckpoint, and charges spend through
CostBudget. The queue stays behind AbstractWorkQueue so a networked store can
replace the file backend later.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class JobStatus(Enum):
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


@dataclass(frozen=True)
class OrchestrationLimits:
    """Opt-in orchestration caps. 0 on attempt/restart ceilings means unlimited."""

    claim_lease_seconds: float = 300.0
    max_attempts: int = 0
    max_restarts: int = 0
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 30.0

    @classmethod
    def from_settings(cls) -> "OrchestrationLimits":
        """Build from settings.orchestration.*; attempt/restart 0 = unlimited."""
        from fairlib.core.config import settings

        section = getattr(settings, "orchestration", None)
        if section is None:
            return cls()
        return cls(
            claim_lease_seconds=float(
                getattr(section, "claim_lease_seconds", 300.0) or 300.0
            ),
            max_attempts=int(getattr(section, "max_attempts", 0) or 0),
            max_restarts=int(getattr(section, "max_restarts", 0) or 0),
            base_backoff_seconds=float(
                getattr(section, "base_backoff_seconds", 0.5) or 0.5
            ),
            max_backoff_seconds=float(
                getattr(section, "max_backoff_seconds", 30.0) or 30.0
            ),
        )


# Deprecated alias: RunLimits previously also held observe-only USD/EXTERNAL
# ceilings that duplicated CostBudget; those fields are gone.
RunLimits = OrchestrationLimits


class AbstractWorkQueue(abc.ABC):
    """Durable work queue with leased atomic claim across workers/processes."""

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
    def confirm_claim(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Raise LeaseLostError when this worker no longer holds the live claim."""
        ...

    @abc.abstractmethod
    def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Refresh the claim lease so a live worker is not reclaimed mid-work."""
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

        lease_token is required and must match the active claim fence so a
        stale same-worker generation cannot finish a reclaimed job.
        """
        ...

    @abc.abstractmethod
    def release(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        error: Optional[str] = None,
    ) -> JobRecord:
        """Return a live claim to pending so another worker can take it."""
        ...

    @abc.abstractmethod
    def get(self, job_id: str) -> Optional[JobRecord]:
        """Return a job by id, or None when unknown."""
        ...

    @abc.abstractmethod
    def list_jobs(self, *, status: Optional[JobStatus] = None) -> Sequence[JobRecord]:
        """Return jobs, optionally filtered by status."""
        ...


class AbstractOrchestrationRunner(abc.ABC):
    """Claims leased work, resumes AgentCheckpoint, charges one CostBudget."""

    @abc.abstractmethod
    async def run_one(
        self, agent: Any, *, goal_key: str = "goal"
    ) -> Optional[JobRecord]:
        """Claim one job, run/resume the agent, and complete or release it."""
        ...
