<NOT_REVIEWED>
"""Abstracts for single-node orchestration.

Concrete implementations live under fairlib.modules.orchestration. A runner
claims with a lease, resumes conversation state from AbstractSessionStore
keyed by job_id, and charges spend through CostBudget. The queue stays
behind AbstractWorkQueue so a networked store can replace the file backend.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

from fairlib.core.errors import ConfigurationError


class JobStatus(Enum):
    """Lifecycle of one queued job."""

    PENDING = "pending"
    CLAIMED = "claimed"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class JobRecord:
    """One durable work item in the orchestration queue.

    result is the answer the run returned when the job succeeded; it is None
    while the job is pending or claimed and on every failed record, so a
    caller reads what a finished job produced from the queue, not from the
    agent that ran it.
    """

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
    # Set when the job returns to pending after a crash/reclaim; consumed once.
    restart_reason: Optional[str] = None
    restart_backoff_seconds: Optional[float] = None
    result: Optional[str] = None


@dataclass(frozen=True)
class OrchestrationLimits:
    """Opt-in orchestration caps. 0 on max_attempts means unlimited."""

    claim_lease_seconds: float = 300.0
    max_attempts: int = 0
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 30.0

    def __post_init__(self) -> None:
        if float(self.claim_lease_seconds) <= 0:
            raise ConfigurationError("claim_lease_seconds must be > 0.")
        if int(self.max_attempts) < 0:
            raise ConfigurationError("max_attempts must be >= 0 (0 = unlimited).")
        if float(self.base_backoff_seconds) < 0:
            raise ConfigurationError("base_backoff_seconds must be >= 0.")
        if float(self.max_backoff_seconds) < 0:
            raise ConfigurationError("max_backoff_seconds must be >= 0.")

    def backoff_for_attempt(self, attempt: int) -> float:
        """Exponential backoff for the given attempt number (1-based)."""
        growth = float(self.base_backoff_seconds)
        max_backoff = float(self.max_backoff_seconds)
        if growth <= 0.0 or max_backoff <= 0.0 or attempt < 1:
            return 0.0
        doublings = 0
        while doublings < (attempt - 1) and growth < max_backoff:
            next_growth = growth * 2.0
            if next_growth > max_backoff or next_growth == float("inf"):
                growth = max_backoff
                break
            growth = next_growth
            doublings += 1
        return min(max_backoff, growth)


class AbstractWorkQueue(abc.ABC):
    """Durable work queue with leased atomic claim across workers/processes.

    max_attempts (when > 0) is enforced whenever a job returns to pending:
    both release() and lease-expiry reclaim dead-letter with JobDeadLetterEvent
    once the attempt ceiling is reached.
    """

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
        result: Optional[str] = None,
    ) -> JobRecord:
        """Mark a claimed job finished; only the live claim generation may complete.

        lease_token is required and must match the active claim fence so a
        stale same-worker generation cannot finish a reclaimed job.

        result is the answer of a succeeded run. The finished record stores
        it durably (get and list_jobs return it) and JobCompletedEvent
        carries it. A failed completion has no answer: passing result with
        succeeded=False raises ConfigurationError and leaves the claim live.
        A result is text or None: a result that is not text raises
        ConfigurationError and leaves the claim live, never stored as its
        repr.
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
        """Return a live claim to pending, or dead-letter when max_attempts is spent.

        Records restart metadata and emits JobRestartEvent when the job stays
        pending for another attempt. A capped release emits JobReleasedEvent
        followed by JobDeadLetterEvent.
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
