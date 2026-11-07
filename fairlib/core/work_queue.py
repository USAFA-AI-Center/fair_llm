# <NOT_REVIEWED>
"""WorkQueue, the durable work queue fairlib drives over any AbstractJobStore."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence as SequenceABC
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional, Sequence, TypeVar, cast

from fairlib.core.config_schemas import OrchestrationSettings
from fairlib.core.errors import ConfigurationError, JobConflict, LeaseLostError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    FairlibEvent,
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobParkedEvent,
    JobReclaimedEvent,
    JobReleasedEvent,
    JobRestartEvent,
    JobResumedEvent,
)
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exact_str, type_name
from fairlib.core.persistence import strict_json_data
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus

__all__ = ["WorkQueue"]

_Item = TypeVar("_Item", InputRequest, InputResponse)


def _now() -> float:
    """The wall time in seconds since the epoch, the clock every lease is read on."""
    return time.time()


def _orchestration_limits() -> OrchestrationSettings:
    """Return a copy of settings.limits.orchestration as it stands now.

    The section's schema validates every value when settings load or an
    overlay applies them.
    """
    from fairlib.core.config import settings

    return settings.limits.orchestration.model_copy()


def _backoff_for_attempt(limits: OrchestrationSettings, attempt: int) -> float:
    """Exponential backoff for the given attempt number (1-based).

    The first attempt waits base_backoff_seconds, each later one twice the
    one before, up to max_backoff_seconds. 0 when either setting is 0 or the
    attempt is below 1.
    """
    growth = float(limits.base_backoff_seconds)
    max_backoff = float(limits.max_backoff_seconds)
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


def _text(value: object, what: str) -> str:
    """Return value as an exact str when it is a non-empty str."""
    if not exact_isinstance(value, str) or not value:
        raise ConfigurationError(
            f"{what} must be a non-empty string; got {type_name(value)}."
        )
    return exact_str(value)


def _error_text(value: object) -> Optional[str]:
    """Return a settle's error as an exact str, or None when there is none."""
    if value is None:
        return None
    if not exact_isinstance(value, str):
        raise ConfigurationError(f"error must be text or None; got {type_name(value)}.")
    return exact_str(value)


def _json_payload(payload: object) -> dict[str, Any]:
    """Return the payload as strict JSON data; anything else is refused naming its key path."""
    if not exact_isinstance(payload, Mapping):
        raise ConfigurationError(
            f"enqueue payload must be a mapping; got {type_name(payload)}."
        )
    held: Mapping[Any, Any] = payload
    for key in held:
        if not exact_isinstance(key, str):
            raise ConfigurationError(
                f"enqueue payload keys must be strings; got {type_name(key)}."
            )
    return strict_json_data(
        plain_data(dict(held), expand_dataclasses=False), what="Enqueue payload"
    )


def _checked_items(items: object, kind: type[_Item], what: str) -> tuple[_Item, ...]:
    """Return items as a tuple when it is a non-empty sequence of kind alone."""
    if exact_isinstance(items, (str, bytes)) or not exact_isinstance(
        items, SequenceABC
    ):
        raise ConfigurationError(
            f"{what} must be a sequence of {kind.__name__}; got {type_name(items)}."
        )
    held = tuple(cast(Sequence[Any], items))
    if not held:
        raise ConfigurationError(f"{what} is empty; pass at least one {kind.__name__}.")
    for index, item in enumerate(held):
        if not exact_isinstance(item, kind):
            raise ConfigurationError(
                f"{what} item {index} is a {type_name(item)}, not a {kind.__name__}."
            )
    return held


def _lost_to(worker: str, job: JobRecord) -> str:
    """The words of a LeaseLostError: the job's status now and who claimed it last."""
    words = (
        f"worker {worker!r} lost its lease on job {job.job_id!r}: "
        f"the job is {job.status.value}"
    )
    held = (JobStatus.CLAIMED, JobStatus.SUCCEEDED, JobStatus.FAILED)
    if job.status in held and job.worker_id is not None:
        words += f", claimed last by {job.worker_id!r} on attempt {job.attempt}"
    return words + "."


class WorkQueue:
    """A durable work queue whose workers claim jobs under a lease, over a job store.

    enqueue makes a job PENDING, claim makes it CLAIMED under a new lease and
    one more attempt, complete makes it SUCCEEDED or FAILED, and release or a
    lease that runs out returns it to PENDING with a restart reason and a
    backoff on the record. park makes a live claim WAITING on a person's
    answers: it holds no lease, claim never returns it and no lease expiry
    reclaims it; resume returns it to PENDING, and the first claim after it
    charges no attempt and waits no backoff. A lease token that is not the
    live claim raises LeaseLostError and changes nothing. When
    settings.limits.orchestration.max_attempts is above 0, a job back to
    pending with its attempts spent is FAILED instead, with
    JobDeadLetterEvent. The lease length, the ceiling and the backoff are
    read from settings.limits.orchestration once, when the queue is built.

    Every change is one swap of the job's record at the revision it was read
    at, so any number of queues over one store, in any number of processes,
    take each job once. A lease runs out on this queue's wall clock, written
    on the record as lease_expires_at, so queues on several hosts read leases
    correctly only while their clocks agree to well within the lease length.
    Any call cancelled while its swap is in flight can land in the store
    with no event emitted for it. A claim that lands so has no worker
    holding it; that job waits out its lease and is reclaimed, as the job
    of a worker that crashed is.

    Each job event goes, after the write it reports, to the bus bound last;
    a queue with no bus emits nothing.
    """

    def __init__(self, store: AbstractJobStore) -> None:
        if not exact_isinstance(store, AbstractJobStore):
            raise ConfigurationError(
                f"WorkQueue takes an AbstractJobStore; got {type_name(store)}."
            )
        limits = _orchestration_limits()
        self._store = store
        self._limits = limits
        self._lease_seconds = float(limits.claim_lease_seconds)
        self._max_attempts = int(limits.max_attempts)
        self._events: Optional[AgentEventBus] = None

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Send every later job event to events, in place of any bus bound before; None detaches."""
        if events is not None and not exact_isinstance(events, AgentEventBus):
            raise ConfigurationError(
                f"bind_event_bus takes an AgentEventBus or None; got {type_name(events)}."
            )
        self._events = events

    async def enqueue(
        self, payload: Mapping[str, Any], *, job_id: Optional[str] = None
    ) -> JobRecord:
        """Add a pending job and return its record.

        A payload that is not a mapping of JSON data with str keys, or a
        job_id that is not a non-empty str, raises ConfigurationError, and a
        job_id the store holds already raises DuplicateJobError. With no
        job_id a new one is made.
        """
        data = _json_payload(payload)
        jid = uuid.uuid4().hex if job_id is None else _text(job_id, "job_id")
        record = JobRecord(job_id=jid, payload=data)
        await self._store.add(record)
        return record

    async def claim(self, *, worker_id: str) -> Optional[JobRecord]:
        """Claim one pending job for worker_id, or return None when none is pending.

        Claims whose lease ran out are reclaimed first, each with
        JobReclaimedEvent then JobRestartEvent, or JobDeadLetterEvent when
        its attempts are spent. Then the pending job with the least job_id
        is claimed, whatever order the store lists in: its record carries a
        new lease_token, the lease's end and one more attempt, and
        JobClaimedEvent is emitted. The first claim after resume charges no
        attempt and returns resumed True with the parked requests and
        responses; every later record of the job reads resumed False and
        later claims charge. The requests and responses stay through
        releases and reclaims until a park or a finish.
        """
        worker = _text(worker_id, "worker_id")
        await self._reclaim_expired()
        tried: set[tuple[str, int]] = set()
        while True:
            conflicted = False
            pending = await self._store.list_jobs(status=JobStatus.PENDING)
            for job in sorted(pending, key=lambda held: held.job_id):
                if (job.job_id, job.revision) in tried:
                    continue
                tried.add((job.job_id, job.revision))
                claimed = replace(
                    job,
                    status=JobStatus.CLAIMED,
                    # The first claim after a resume charges no attempt.
                    attempt=job.attempt if job.resumed else job.attempt + 1,
                    worker_id=worker,
                    lineage=job.lineage + (worker,),
                    lease_token=uuid.uuid4().hex,
                    lease_expires_at=_now() + self._lease_seconds,
                    revision=job.revision + 1,
                )
                try:
                    await self._store.swap(claimed, revision=job.revision)
                except JobConflict:
                    # Another queue wrote the job first; try the next one.
                    conflicted = True
                    continue
                self._emit(JobClaimedEvent(claimed.job_id, worker, claimed.attempt))
                return claimed
            if not conflicted:
                return None

    async def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        """Move the live claim's lease end on by the lease length from now.

        A worker that renews within each lease is never reclaimed. A token
        that is not the live claim raises LeaseLostError.
        """
        await self._settle(
            job_id,
            _text(worker_id, "worker_id"),
            _text(lease_token, "lease_token"),
            lambda job: replace(job, lease_expires_at=_now() + self._lease_seconds),
        )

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
        event carry it. A result with succeeded=False, or a result or an
        error that is not text, raises ConfigurationError and leaves the
        claim live.
        """
        worker = _text(worker_id, "worker_id")
        token = _text(lease_token, "lease_token")
        error = _error_text(error)
        if result is not None and not succeeded:
            raise ConfigurationError(
                "a failed completion has no result; pass result only with "
                "succeeded=True."
            )
        if result is not None and not exact_isinstance(result, str):
            raise ConfigurationError(
                f"result is a {type_name(result)}, not text; pass the answer "
                "text or None."
            )
        answer = exact_str(result) if result is not None else None
        _, done = await self._settle(
            job_id,
            worker,
            token,
            lambda job: replace(
                job,
                status=JobStatus.SUCCEEDED if succeeded else JobStatus.FAILED,
                last_error=error,
                lease_token=None,
                lease_expires_at=None,
                restart_reason=None,
                restart_backoff_seconds=None,
                result=answer,
                requests=(),
                responses=(),
                resumed=False,
            ),
        )
        self._emit(
            JobCompletedEvent(job_id, worker, done.attempt, succeeded, error, answer)
        )
        return done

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
        JobDeadLetterEvent when it is dead-lettered. An error that is not
        text or None raises ConfigurationError and leaves the claim live.
        """
        worker = _text(worker_id, "worker_id")
        error = _error_text(error)
        held, after = await self._settle(
            job_id,
            worker,
            _text(lease_token, "lease_token"),
            lambda job: self._back_to_pending(
                job,
                reason=error or job.last_error or "released",
                last_error=error or job.last_error,
                dead_reason=error or job.last_error or "released",
            ),
        )
        self._emit(JobReleasedEvent(job_id, worker, held.attempt, error))
        self._emit_restart(after)
        return after

    async def park(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        requests: Sequence[InputRequest],
        error: Optional[str] = None,
    ) -> JobRecord:
        """Make the live claim WAITING on requests, end its lease, return the record.

        The record holds requests in order, no lease_token, no responses, its
        attempt and error as last_error, such as why the answers it was given
        were refused, and JobParkedEvent is emitted. From then on the old token
        is stale: renew, complete, release and park given it raise
        LeaseLostError. An empty requests, an item that is not an
        InputRequest, two requests sharing a request_id and an error that is
        not text or None raise ConfigurationError, changing nothing.
        """
        worker = _text(worker_id, "worker_id")
        error = _error_text(error)
        token = _text(lease_token, "lease_token")
        asked = _checked_items(requests, InputRequest, "park requests")
        # One answer names one request, so two requests may not share an id.
        if len({request.request_id for request in asked}) != len(asked):
            raise ConfigurationError(
                "park requests share a request_id; each request needs its own, "
                "since an answer names the request it answers."
            )
        held, waiting = await self._settle(
            job_id,
            worker,
            token,
            lambda job: replace(
                job,
                status=JobStatus.WAITING,
                worker_id=None,
                last_error=error,
                lease_token=None,
                lease_expires_at=None,
                restart_reason=None,
                restart_backoff_seconds=None,
                requests=asked,
                responses=(),
                resumed=False,
            ),
        )
        self._emit(JobParkedEvent(job_id, worker, held.attempt, len(asked)))
        return waiting

    async def resume(
        self, job_id: str, responses: Sequence[InputResponse]
    ) -> JobRecord:
        """Return a WAITING job to PENDING holding responses, and return the record.

        The record keeps its requests and attempt, has resumed True and a
        backoff of 0, and JobResumedEvent is emitted; it does not judge a
        partial set of answers. An unknown job, one not WAITING, an empty
        responses, an item that is not an InputResponse and a request_id not
        among the parked requests raise ConfigurationError, changing nothing.
        """
        answers = _checked_items(responses, InputResponse, "resume responses")
        while True:
            job = await self._store.get(job_id)
            if job is None:
                raise ConfigurationError(f"job_id {job_id!r} is not in the queue.")
            if job.status is not JobStatus.WAITING:
                raise ConfigurationError(
                    f"job_id {job_id!r} is not waiting; resume takes only a job a "
                    "worker parked."
                )
            asked = {request.request_id for request in job.requests}
            for answer in answers:
                if answer.request_id not in asked:
                    raise ConfigurationError(
                        f"job_id {job_id!r} was not parked on request_id "
                        f"{answer.request_id!r}; answer only the requests on its "
                        "record."
                    )
            pending = replace(
                job,
                status=JobStatus.PENDING,
                responses=answers,
                resumed=True,
                restart_backoff_seconds=0.0,
                revision=job.revision + 1,
            )
            if await self._swapped(pending, job):
                self._emit(
                    JobResumedEvent(pending.job_id, pending.attempt, len(answers))
                )
                return pending

    async def get(self, job_id: str) -> Optional[JobRecord]:
        """Return a job by id, or None when unknown."""
        return await self._store.get(job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        """Return the jobs, only those of status when it is given."""
        return list(await self._store.list_jobs(status=status))

    def _emit(self, event: FairlibEvent) -> None:
        if self._events is not None:
            self._events.emit(event)

    def _spent(self, job: JobRecord) -> bool:
        return self._max_attempts > 0 and job.attempt >= self._max_attempts

    def _back_to_pending(
        self,
        job: JobRecord,
        *,
        reason: str,
        last_error: Optional[str],
        dead_reason: str,
    ) -> JobRecord:
        """The record of a claimed job back to pending, or FAILED once its attempts are spent."""
        if self._spent(job):
            return replace(
                job,
                status=JobStatus.FAILED,
                last_error=dead_reason,
                lease_token=None,
                lease_expires_at=None,
                restart_reason=None,
                restart_backoff_seconds=None,
                requests=(),
                responses=(),
                resumed=False,
            )
        return replace(
            job,
            status=JobStatus.PENDING,
            worker_id=None,
            last_error=last_error,
            lease_token=None,
            lease_expires_at=None,
            restart_reason=reason,
            restart_backoff_seconds=_backoff_for_attempt(self._limits, job.attempt),
            resumed=False,
        )

    def _emit_restart(self, after: JobRecord) -> None:
        """JobRestartEvent for a job back to pending, JobDeadLetterEvent for one failed."""
        if after.status is JobStatus.FAILED:
            self._emit(
                JobDeadLetterEvent(after.job_id, after.attempt, after.last_error or "")
            )
            return
        self._emit(
            JobRestartEvent(
                after.job_id,
                after.attempt,
                after.restart_reason or "",
                float(after.restart_backoff_seconds or 0.0),
            )
        )

    async def _reclaim_expired(self) -> None:
        """Return every claim whose lease ran out to pending, or dead-letter it."""
        now = _now()
        for job in await self._store.list_jobs(status=JobStatus.CLAIMED):
            if job.status is not JobStatus.CLAIMED:
                continue
            if job.lease_expires_at is not None and now <= job.lease_expires_at:
                continue
            after = replace(
                self._back_to_pending(
                    job,
                    reason=job.last_error or "lease expired",
                    last_error=job.last_error,
                    dead_reason=job.last_error
                    or f"max_attempts ({self._max_attempts}) exceeded",
                ),
                revision=job.revision + 1,
            )
            try:
                await self._store.swap(after, revision=job.revision)
            except JobConflict:
                # Another queue reclaimed it, or its worker renewed it.
                continue
            self._emit(JobReclaimedEvent(job.job_id, job.worker_id, job.attempt))
            self._emit_restart(after)

    async def _settle(
        self,
        job_id: str,
        worker: str,
        token: str,
        change: Callable[[JobRecord], JobRecord],
    ) -> tuple[JobRecord, JobRecord]:
        """Write change of worker's live claim; return the claim as read and as written.

        A swap that finds the record moved reads it again: the same claim
        still live (its own renew wrote in between) is changed again, and
        anything else raises LeaseLostError.
        """
        while True:
            job = await self._store.get(job_id)
            if job is None:
                raise LeaseLostError(
                    f"worker {worker!r} holds no claim on job {job_id!r}: "
                    "the store holds no such job.",
                    job_id=job_id,
                )
            if (
                job.status is not JobStatus.CLAIMED
                or job.worker_id != worker
                or job.lease_token != token
            ):
                raise LeaseLostError(_lost_to(worker, job), job_id=job_id)
            after = replace(change(job), revision=job.revision + 1)
            if await self._swapped(after, job):
                return job, after

    async def _swapped(self, after: JobRecord, held: JobRecord) -> bool:
        """Swap after in for held; False when another writer moved the record first."""
        try:
            await self._store.swap(after, revision=held.revision)
        except JobConflict:
            again = await self._store.get(held.job_id)
            if again is not None and again.revision == held.revision:
                raise ConfigurationError(
                    f"the job store refused a swap of job {held.job_id!r} at "
                    f"revision {held.revision}, the revision it holds."
                ) from None
            return False
        return True
