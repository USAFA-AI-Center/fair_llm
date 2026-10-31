# <NOT_REVIEWED>
"""Abstracts for single-node orchestration.

Concrete implementations live under fairlib.modules.orchestration. A runner
claims with a lease, resumes conversation state from AbstractSessionStore
keyed by job_id, and charges spend through CostBudget. The queue stays
behind AbstractWorkQueue so a networked store can replace the file backend.
"""

from __future__ import annotations

import abc
from typing import Any, Mapping, Optional, Sequence

from fairlib.core.types import JobRecord, JobStatus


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
