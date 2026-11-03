# <NOT_REVIEWED>
"""The contract of a durable work queue that workers claim jobs from under a lease."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from fairlib.core.types import JobRecord, JobStatus

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.session_records import InputRequest, InputResponse


class AbstractWorkQueue(abc.ABC):
    """Durable work queue with leased atomic claim across workers and processes.

    enqueue makes a job PENDING, claim makes it CLAIMED under a new lease,
    complete makes it SUCCEEDED or FAILED, and release or a lease that runs
    out returns it to PENDING, emitting JobReclaimedEvent then
    JobRestartEvent for a reclaim. park makes a live claim WAITING on a
    person's answers: it holds no lease, claim never returns it and no lease
    expiry reclaims it; resume returns it to PENDING. A token that is no
    longer the live claim raises LeaseLostError and changes nothing. When
    max_attempts is above 0, a job back to pending with its attempts spent
    is FAILED instead, with JobDeadLetterEvent. An unreadable file is set
    aside with JobQuarantinedEvent. Every member that touches the queue is
    a coroutine that never blocks the event loop. Events go to the bus bound
    last; a queue with no bus emits nothing.
    """

    @abc.abstractmethod
    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Attach the bus this queue emits its job events on; None detaches it.

        It replaces any bus bound before, so the next event goes to the new
        bus only. It does no I/O.
        """

    @abc.abstractmethod
    async def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        """Persist a pending job and return its record.

        A payload that is not JSON data raises ConfigurationError, and a
        job_id the queue holds already raises DuplicateJobError.
        """

    @abc.abstractmethod
    async def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        """Claim one pending job for worker_id, or return None when none is pending.

        Of any number of concurrent callers, in any process, one wins each job;
        its record carries a new lease_token and one more attempt, and
        JobClaimedEvent is emitted. The first claim after resume charges no
        attempt and returns resumed True with the parked requests and responses;
        every later record of the job reads resumed False and later claims
        charge, so max_attempts still dead-letters it. The requests and
        responses stay through releases and reclaims until a park or a finish.
        """

    @abc.abstractmethod
    async def confirm_claim(
        self, job_id: str, *, worker_id: str, lease_token: str
    ) -> None:
        """Raise LeaseLostError when this worker no longer holds the live claim."""

    @abc.abstractmethod
    async def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Refresh the live claim's lease so a working worker is not reclaimed."""

    @abc.abstractmethod
    async def complete(
        self,
        job_id: str,
        *,
        succeeded: bool,
        error: Optional[str] = None,
        worker_id: str,
        lease_token: str,
        result: Optional[str] = None,
    ) -> JobRecord:
        """Finish the live claim as succeeded or failed and emit JobCompletedEvent.

        result is the text answer of a succeeded run; the record and the
        event carry it. A result with succeeded=False, or one that is not
        text, raises ConfigurationError and leaves the claim live.
        """

    @abc.abstractmethod
    async def release(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        error: Optional[str] = None,
    ) -> JobRecord:
        """Return the live claim to pending, or dead-letter it when its attempts are spent.

        It emits JobReleasedEvent, then JobRestartEvent when the job stays
        pending with its restart reason and backoff on the record, or
        JobDeadLetterEvent when it is dead-lettered.
        """

    @abc.abstractmethod
    async def park(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        requests: Sequence[InputRequest],
    ) -> JobRecord:
        """Make the live claim WAITING on requests, end its lease, return the record.

        The record holds requests in order, no lease_token, no responses and
        its attempt, and JobParkedEvent is emitted. From then on the old token
        is stale: confirm_claim, renew, complete, release and park given it
        raise LeaseLostError, as for any token that is not the live claim. An
        empty requests, an item that is not an InputRequest, and two requests
        sharing a request_id raise ConfigurationError, changing nothing.
        """

    @abc.abstractmethod
    async def resume(
        self, job_id: str, responses: Sequence[InputResponse]
    ) -> JobRecord:
        """Return a WAITING job to PENDING holding responses, and return the record.

        The record keeps its requests and attempt, has resumed True, and
        JobResumedEvent is emitted; it does not judge a partial set of
        answers. An unknown job, one not WAITING, an empty responses, an item
        that is not an InputResponse and a request_id not among the parked
        requests raise ConfigurationError, changing nothing.
        """

    @abc.abstractmethod
    async def get(self, job_id: str) -> Optional[JobRecord]:
        """Return a job by id, or None when unknown."""

    @abc.abstractmethod
    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        """Return the jobs, only those of status when it is given."""
