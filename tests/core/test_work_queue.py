# tests/core/test_work_queue.py
"""The WorkQueue driver over a job store: leases, the ceiling, backoff and events."""

from __future__ import annotations

import asyncio
import inspect
import multiprocessing
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

import pytest

from fairlib.conformance.partners import MinimalJobStore
from fairlib.core.config import settings_overlay
from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    JobConflict,
    LeaseLostError,
)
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
from fairlib.core.session_records import InputRequest, InputResponse
from fairlib.core.types import JobRecord, JobStatus
from fairlib.core.work_queue import WorkQueue
from fairlib.modules.orchestration import FileJobStore
from tests.conftest import CLOCK_START

_W1 = "worker-1"
_W2 = "worker-2"
_LEASE = 300.0

_ASK = InputRequest(prompt="Deploy the build to production?", tool_name="deploy")
_ASK_TOO = InputRequest(prompt="Which region?", origin="authorizer")


def _caps(**values: float):
    """Set limits.orchestration fields for a block."""
    return settings_overlay(
        {f"limits.orchestration.{name}": value for name, value in values.items()}
    )


def _yes(request: InputRequest) -> InputResponse:
    return InputResponse(request.request_id, allowed=True)


async def _stored(queue: WorkQueue, job_id: str) -> JobRecord:
    """The record the queue holds under job_id, which the row knows exists."""
    record = await queue.get(job_id)
    assert record is not None
    return record


@pytest.fixture(params=["minimal", "file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> AbstractJobStore:
    """Each driver row runs over the dict partner and over FileJobStore."""
    if request.param == "file":
        return FileJobStore(tmp_path / "jobs")
    return MinimalJobStore()


class _Seen:
    """Every event the bus carries, in order."""

    def __init__(self) -> None:
        self.events: List[FairlibEvent] = []
        self.bus = AgentEventBus()
        self.bus.subscribe_all(self.events.append)

    def kinds(self) -> List[str]:
        return [type(event).__name__ for event in self.events]


def _queue(store: Optional[AbstractJobStore] = None) -> WorkQueue:
    return WorkQueue(store if store is not None else MinimalJobStore())


async def _claimed(queue: WorkQueue, worker: str = _W1) -> JobRecord:
    await queue.enqueue({"goal": "Summarize the report"})
    record = await queue.claim(worker_id=worker)
    assert record is not None
    return record


def _lease_of(job: JobRecord) -> dict:
    assert job.lease_token is not None and job.worker_id is not None
    return {"worker_id": job.worker_id, "lease_token": job.lease_token}


# Construction and shape


def test_the_driver_refuses_a_store_that_is_not_a_job_store():
    with pytest.raises(ConfigurationError, match="AbstractJobStore"):
        WorkQueue(object())  # type: ignore[arg-type]


def test_every_member_but_the_bus_binding_is_a_coroutine():
    members = [
        "enqueue",
        "claim",
        "renew",
        "complete",
        "release",
        "park",
        "resume",
        "get",
        "list_jobs",
    ]
    for name in members:
        assert inspect.iscoroutinefunction(getattr(WorkQueue, name)), name
    assert not inspect.iscoroutinefunction(WorkQueue.bind_event_bus)


# Enqueue


@pytest.mark.asyncio
async def test_enqueue_claim_complete(store, clock):
    queue = _queue(store)
    job = await queue.enqueue({"goal": "Summarize the report"})
    assert job.status is JobStatus.PENDING
    assert job.attempt == 0 and job.revision == 0 and job.lease_token is None
    claimed = await queue.claim(worker_id=_W1)
    assert claimed is not None
    assert claimed.job_id == job.job_id
    assert claimed.status is JobStatus.CLAIMED
    assert claimed.attempt == 1
    assert claimed.worker_id == _W1
    assert claimed.lineage == (_W1,)
    assert claimed.lease_token
    assert claimed.lease_expires_at == CLOCK_START + _LEASE
    assert claimed.revision == 1
    done = await queue.complete(
        job.job_id,
        succeeded=True,
        result="The report says yes.",
        **_lease_of(claimed),
    )
    assert done.status is JobStatus.SUCCEEDED
    assert done.result == "The report says yes."
    assert done.lease_token is None and done.lease_expires_at is None
    assert done.revision == 2
    assert await queue.get(job.job_id) == done
    assert await queue.list_jobs(status=JobStatus.SUCCEEDED) == [done]
    assert await queue.list_jobs(status=JobStatus.PENDING) == []


@pytest.mark.asyncio
async def test_an_empty_claim_is_none(store):
    assert await _queue(store).claim(worker_id=_W1) is None


@pytest.mark.asyncio
async def test_a_supplied_job_id_is_kept_and_a_held_one_refused(store):
    queue = _queue(store)
    job = await queue.enqueue({"goal": "a"}, job_id="job-7")
    assert job.job_id == "job-7"
    with pytest.raises(DuplicateJobError):
        await queue.enqueue({"goal": "b"}, job_id="job-7")
    assert (await _stored(queue, "job-7")).payload == {"goal": "a"}


@pytest.mark.asyncio
async def test_generated_job_ids_differ(store):
    queue = _queue(store)
    first = await queue.enqueue({"goal": "a"})
    second = await queue.enqueue({"goal": "a"})
    assert first.job_id and second.job_id and first.job_id != second.job_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [{"when": object()}, {1: "one"}, ["goal"], {"nan": float("nan")}],
)
async def test_enqueue_refuses_a_payload_that_is_not_json_data(store, payload):
    queue = _queue(store)
    with pytest.raises(ConfigurationError):
        await queue.enqueue(payload)  # type: ignore[arg-type]
    assert await queue.list_jobs() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("job_id", ["", 7])
async def test_enqueue_refuses_a_job_id_that_is_not_a_non_empty_str(store, job_id):
    with pytest.raises(ConfigurationError):
        await _queue(store).enqueue({"goal": "a"}, job_id=job_id)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_enqueue_holds_a_copy_of_the_payload(store):
    queue = _queue(store)
    payload = {"goal": "a", "steps": [1, 2]}
    job = await queue.enqueue(payload)
    payload["steps"].append(3)
    assert job.payload == {"goal": "a", "steps": [1, 2]}
    assert (await _stored(queue, job.job_id)).payload == {"goal": "a", "steps": [1, 2]}


# Claim


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["", 3])
async def test_claim_refuses_a_worker_id_that_is_not_a_non_empty_str(store, worker):
    queue = _queue(store)
    await queue.enqueue({"goal": "a"})
    with pytest.raises(ConfigurationError):
        await queue.claim(worker_id=worker)  # type: ignore[arg-type]
    assert (await queue.list_jobs())[0].status is JobStatus.PENDING


@pytest.mark.asyncio
async def test_each_claim_has_its_own_lease_token(store):
    queue = _queue(store)
    first = await _claimed(queue)
    released = await queue.release(first.job_id, **_lease_of(first))
    assert released.lease_token is None
    second = await queue.claim(worker_id=_W1)
    assert second is not None and second.lease_token
    assert second.lease_token != first.lease_token


class _YieldingStore(MinimalJobStore):
    """A store that yields to the loop after each read, so the record can move under it."""

    async def get(self, job_id: str) -> Optional[JobRecord]:
        held = await super().get(job_id)
        await asyncio.sleep(0)
        return held

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        held = await super().list_jobs(status=status)
        await asyncio.sleep(0)
        return held


@pytest.mark.asyncio
async def test_concurrent_claims_take_each_job_once():
    queue = _queue(_YieldingStore())
    for index in range(3):
        await queue.enqueue({"goal": index})
    claims = await asyncio.wait_for(
        asyncio.gather(*(queue.claim(worker_id=f"w{n}") for n in range(8))), 5
    )
    taken = [record for record in claims if record is not None]
    assert sorted(record.job_id for record in taken) == sorted(
        job.job_id for job in await queue.list_jobs()
    )
    assert len({record.job_id for record in taken}) == 3
    assert all(job.status is JobStatus.CLAIMED for job in await queue.list_jobs())


@pytest.mark.asyncio
async def test_a_claim_moves_past_a_job_another_worker_took():
    class _TakenUnderIt(MinimalJobStore):
        """The first swap finds the job claimed by another worker in between."""

        def __init__(self) -> None:
            super().__init__()
            self.stolen = False

        async def swap(self, record: JobRecord, *, revision: int) -> None:
            if not self.stolen and record.status is JobStatus.CLAIMED:
                self.stolen = True
                held = self._jobs[record.job_id]
                self._jobs[record.job_id] = replace(
                    record, worker_id="thief", revision=held.revision + 1
                )
            await super().swap(record, revision=revision)

    queue = _queue(_TakenUnderIt())
    first = await queue.enqueue({"goal": "a"}, job_id="a")
    second = await queue.enqueue({"goal": "b"}, job_id="b")
    claimed = await queue.claim(worker_id=_W1)
    assert claimed is not None and claimed.job_id == second.job_id
    assert (await _stored(queue, first.job_id)).worker_id == "thief"


class _ListsBackwards(MinimalJobStore):
    """A store that lists its records last first."""

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        return list(reversed(await super().list_jobs(status=status)))


@pytest.mark.asyncio
async def test_claims_take_pending_jobs_in_job_id_order_whatever_the_store_lists():
    queue = _queue(_ListsBackwards())
    for job_id in ("job-b", "job-a", "job-c"):
        await queue.enqueue({"goal": job_id}, job_id=job_id)
    taken = [await queue.claim(worker_id=_W1) for _ in range(3)]
    assert [record.job_id for record in taken if record is not None] == [
        "job-a",
        "job-b",
        "job-c",
    ]


class _ClaimLandsAfterItsCaller(MinimalJobStore):
    """A store whose first claiming swap writes once gate is set, cancelled or not."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()
        self.in_flight = asyncio.Event()
        self.write: Optional[asyncio.Task] = None

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        if self.write is not None or record.status is not JobStatus.CLAIMED:
            await super().swap(record, revision=revision)
            return

        async def write() -> None:
            await self.gate.wait()
            await MinimalJobStore.swap(self, record, revision=revision)

        self.write = asyncio.ensure_future(write())
        self.in_flight.set()
        await asyncio.shield(self.write)


@pytest.mark.asyncio
async def test_a_claim_cancelled_mid_swap_is_held_by_no_one_until_its_lease_ends(clock):
    store = _ClaimLandsAfterItsCaller()
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await queue.enqueue({"goal": "a"})
    claiming = asyncio.ensure_future(queue.claim(worker_id=_W1))
    await asyncio.wait_for(store.in_flight.wait(), 5)
    claiming.cancel()
    store.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(claiming, 5)
    assert store.write is not None
    await asyncio.wait_for(store.write, 5)
    landed = await queue.get(job.job_id)
    assert landed is not None
    assert landed.status is JobStatus.CLAIMED and landed.worker_id == _W1
    assert landed.lease_expires_at == CLOCK_START + _LEASE
    assert seen.kinds() == []
    clock.now = CLOCK_START + _LEASE
    assert await queue.claim(worker_id=_W2) is None
    clock.now = CLOCK_START + _LEASE + 1
    again = await queue.claim(worker_id=_W2)
    assert again is not None and again.job_id == job.job_id
    assert again.attempt == 2 and again.lineage == (_W1, _W2)
    assert seen.kinds() == ["JobReclaimedEvent", "JobRestartEvent", "JobClaimedEvent"]


# Leases and fencing


@pytest.mark.asyncio
async def test_a_stale_token_or_another_worker_is_refused(store):
    queue = _queue(store)
    job = await _claimed(queue)
    for lease in (
        {"worker_id": _W1, "lease_token": "not-the-token"},
        {"worker_id": _W2, "lease_token": job.lease_token},
    ):
        with pytest.raises(LeaseLostError):
            await queue.renew(job.job_id, **lease)
        with pytest.raises(LeaseLostError):
            await queue.complete(job.job_id, succeeded=True, **lease)
        with pytest.raises(LeaseLostError):
            await queue.release(job.job_id, **lease)
        with pytest.raises(LeaseLostError):
            await queue.park(job.job_id, requests=[_ASK], **lease)
    assert await queue.get(job.job_id) == job


@pytest.mark.asyncio
async def test_an_unknown_job_is_no_live_claim(store):
    with pytest.raises(LeaseLostError):
        await _queue(store).renew("missing", worker_id=_W1, lease_token="t")


async def _lost_words(queue: WorkQueue, job: JobRecord) -> str:
    with pytest.raises(LeaseLostError) as caught:
        await queue.renew(job.job_id, **_lease_of(job))
    assert caught.value.job_id == job.job_id
    return str(caught.value)


@pytest.mark.asyncio
async def test_a_lost_lease_names_what_the_worker_lost_to(clock):
    queue = _queue()
    with pytest.raises(LeaseLostError) as caught:
        await queue.renew("missing", worker_id=_W1, lease_token="t")
    assert str(caught.value) == (
        "worker 'worker-1' holds no claim on job 'missing': the store holds no such job."
    )
    first = await _claimed(queue)
    await queue.release(first.job_id, **_lease_of(first))
    assert await _lost_words(queue, first) == (
        f"worker 'worker-1' lost its lease on job {first.job_id!r}: the job is pending."
    )
    clock.now = CLOCK_START + _LEASE
    second = await queue.claim(worker_id=_W2)
    assert second is not None and second.attempt == 2
    assert await _lost_words(queue, first) == (
        f"worker 'worker-1' lost its lease on job {first.job_id!r}: the job is "
        "claimed, claimed last by 'worker-2' on attempt 2."
    )
    await queue.complete(second.job_id, succeeded=True, **_lease_of(second))
    assert await _lost_words(queue, first) == (
        f"worker 'worker-1' lost its lease on job {first.job_id!r}: the job is "
        "succeeded, claimed last by 'worker-2' on attempt 2."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lease",
    [{"worker_id": "", "lease_token": "t"}, {"worker_id": _W1, "lease_token": ""}],
)
async def test_settling_refuses_an_empty_worker_or_token(store, lease):
    queue = _queue(store)
    job = await _claimed(queue)
    with pytest.raises(ConfigurationError):
        await queue.renew(job.job_id, **lease)
    with pytest.raises(ConfigurationError):
        await queue.complete(job.job_id, succeeded=True, **lease)
    assert await queue.get(job.job_id) == job


@pytest.mark.asyncio
async def test_an_expired_lease_is_reclaimed_by_the_next_claim(store, clock):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    clock.now = CLOCK_START + _LEASE - 1
    assert await queue.claim(worker_id=_W2) is None
    clock.now = CLOCK_START + _LEASE + 1
    seen.events.clear()
    again = await queue.claim(worker_id=_W2)
    assert again is not None and again.job_id == job.job_id
    assert again.attempt == 2
    assert again.worker_id == _W2
    assert again.lineage == (_W1, _W2)
    assert again.restart_reason == "lease expired"
    assert again.lease_expires_at == clock.now + _LEASE
    assert seen.kinds() == ["JobReclaimedEvent", "JobRestartEvent", "JobClaimedEvent"]
    reclaimed = seen.events[0]
    assert isinstance(reclaimed, JobReclaimedEvent)
    assert reclaimed.previous_worker_id == _W1 and reclaimed.attempt == 1
    with pytest.raises(LeaseLostError):
        await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
    assert (await queue.get(job.job_id)) == again


@pytest.mark.asyncio
async def test_renew_moves_the_lease_on(store, clock):
    queue = _queue(store)
    job = await _claimed(queue)
    clock.now = CLOCK_START + _LEASE - 1
    await queue.renew(job.job_id, **_lease_of(job))
    held = await _stored(queue, job.job_id)
    assert held.lease_expires_at == clock.now + _LEASE
    assert held.revision == job.revision + 1
    clock.now = CLOCK_START + _LEASE + 1
    assert await queue.claim(worker_id=_W2) is None
    await queue.complete(job.job_id, succeeded=True, **_lease_of(job))


@pytest.mark.asyncio
async def test_the_lease_length_is_the_setting(store, clock):
    with _caps(claim_lease_seconds=7.0):
        queue = _queue(store)
    job = await _claimed(queue)
    assert job.lease_expires_at == CLOCK_START + 7.0


@pytest.mark.asyncio
async def test_a_settle_that_loses_its_race_to_a_reclaim_is_refused():
    class _ReclaimedUnderIt(MinimalJobStore):
        """The first settling swap finds the job reclaimed in between."""

        def __init__(self) -> None:
            super().__init__()
            self.armed = False

        async def swap(self, record: JobRecord, *, revision: int) -> None:
            if self.armed:
                self.armed = False
                held = self._jobs[record.job_id]
                self._jobs[record.job_id] = replace(
                    held,
                    status=JobStatus.PENDING,
                    worker_id=None,
                    lease_token=None,
                    revision=held.revision + 1,
                )
            await super().swap(record, revision=revision)

    seen = _Seen()
    store = _ReclaimedUnderIt()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    store.armed = True
    seen.events.clear()
    with pytest.raises(LeaseLostError):
        await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
    assert seen.events == []
    assert (await _stored(queue, job.job_id)).status is JobStatus.PENDING


@pytest.mark.asyncio
async def test_a_settle_racing_its_own_renew_is_written():
    class _RenewedUnderIt(MinimalJobStore):
        """The first settling swap finds the same claim renewed in between."""

        def __init__(self) -> None:
            super().__init__()
            self.armed = False

        async def swap(self, record: JobRecord, *, revision: int) -> None:
            if self.armed:
                self.armed = False
                held = self._jobs[record.job_id]
                self._jobs[record.job_id] = replace(held, revision=held.revision + 1)
            await super().swap(record, revision=revision)

    store = _RenewedUnderIt()
    queue = _queue(store)
    job = await _claimed(queue)
    store.armed = True
    done = await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
    assert done.status is JobStatus.SUCCEEDED
    assert done.revision == job.revision + 2


@pytest.mark.asyncio
async def test_every_write_advances_the_revision(store):
    queue = _queue(store)
    job = await _claimed(queue)
    lease = _lease_of(job)
    await queue.renew(job.job_id, **lease)
    await queue.renew(job.job_id, **lease)
    parked = await queue.park(job.job_id, requests=[_ASK], **lease)
    assert parked.revision == 4
    resumed = await queue.resume(job.job_id, [_yes(_ASK)])
    assert resumed.revision == 5


@pytest.mark.asyncio
async def test_a_store_conflict_on_a_record_it_does_not_hold_is_typed():
    store = MinimalJobStore()
    with pytest.raises(JobConflict) as caught:
        await store.swap(JobRecord(job_id="missing", payload={}), revision=0)
    assert caught.value.job_id == "missing" and caught.value.revision == 0


# Release, backoff and the ceiling


@pytest.mark.asyncio
async def test_release_returns_the_claim_to_pending(store):
    seen = _Seen()
    with _caps(base_backoff_seconds=0.5, max_backoff_seconds=30.0):
        queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    seen.events.clear()
    back = await queue.release(job.job_id, error="tool crashed", **_lease_of(job))
    assert back.status is JobStatus.PENDING
    assert back.worker_id is None and back.lease_token is None
    assert back.lease_expires_at is None
    assert back.attempt == 1
    assert back.last_error == "tool crashed"
    assert back.restart_reason == "tool crashed"
    assert back.restart_backoff_seconds == 0.5
    assert seen.kinds() == ["JobReleasedEvent", "JobRestartEvent"]
    released, restart = seen.events
    assert isinstance(released, JobReleasedEvent) and released.error == "tool crashed"
    assert isinstance(restart, JobRestartEvent)
    assert restart.reason == "tool crashed" and restart.backoff_seconds == 0.5


@pytest.mark.asyncio
async def test_release_with_no_error_says_released(store):
    queue = _queue(store)
    job = await _claimed(queue)
    back = await queue.release(job.job_id, **_lease_of(job))
    assert back.restart_reason == "released" and back.last_error is None


@pytest.mark.asyncio
async def test_the_backoff_doubles_per_attempt_up_to_the_cap(store):
    with _caps(base_backoff_seconds=0.5, max_backoff_seconds=3.0):
        queue = _queue(store)
    await queue.enqueue({"goal": "a"})
    waits = []
    for _ in range(6):
        job = await queue.claim(worker_id=_W1)
        assert job is not None
        back = await queue.release(job.job_id, **_lease_of(job))
        waits.append(back.restart_backoff_seconds)
    assert waits == [0.5, 1.0, 2.0, 3.0, 3.0, 3.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caps", [{"base_backoff_seconds": 0.0}, {"max_backoff_seconds": 0.0}]
)
async def test_the_backoff_is_zero_when_either_setting_is_zero(store, caps):
    with _caps(**caps):
        queue = _queue(store)
    for _ in range(3):
        if not await queue.list_jobs():
            await queue.enqueue({"goal": "a"})
        job = await queue.claim(worker_id=_W1)
        assert job is not None
        back = await queue.release(job.job_id, **_lease_of(job))
        assert back.restart_backoff_seconds == 0.0


@pytest.mark.asyncio
async def test_a_release_with_its_attempts_spent_dead_letters_the_job(store):
    seen = _Seen()
    with _caps(max_attempts=2):
        queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    await queue.release(job.job_id, error="first", **_lease_of(job))
    again = await queue.claim(worker_id=_W1)
    assert again is not None and again.attempt == 2
    seen.events.clear()
    dead = await queue.release(job.job_id, error="second", **_lease_of(again))
    assert dead.status is JobStatus.FAILED
    assert dead.last_error == "second"
    assert dead.lease_token is None and dead.lease_expires_at is None
    assert seen.kinds() == ["JobReleasedEvent", "JobDeadLetterEvent"]
    letter = seen.events[1]
    assert isinstance(letter, JobDeadLetterEvent)
    assert letter.attempt == 2 and letter.reason == "second"
    assert await queue.claim(worker_id=_W1) is None


@pytest.mark.asyncio
async def test_a_reclaim_with_its_attempts_spent_dead_letters_the_job(store, clock):
    seen = _Seen()
    with _caps(max_attempts=1):
        queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    clock.now = CLOCK_START + _LEASE + 1
    seen.events.clear()
    assert await queue.claim(worker_id=_W2) is None
    dead = await _stored(queue, job.job_id)
    assert dead.status is JobStatus.FAILED
    assert dead.last_error == "max_attempts (1) exceeded"
    assert seen.kinds() == ["JobReclaimedEvent", "JobDeadLetterEvent"]


@pytest.mark.asyncio
async def test_no_ceiling_when_max_attempts_is_zero(store):
    with _caps(max_attempts=0):
        queue = _queue(store)
    await queue.enqueue({"goal": "a"})
    for _ in range(5):
        job = await queue.claim(worker_id=_W1)
        assert job is not None
        back = await queue.release(job.job_id, **_lease_of(job))
        assert back.status is JobStatus.PENDING


# Complete


@pytest.mark.asyncio
async def test_a_failed_completion_records_the_error(store):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    done = await queue.complete(
        job.job_id, succeeded=False, error="bad goal", **_lease_of(job)
    )
    assert done.status is JobStatus.FAILED and done.last_error == "bad goal"
    assert done.result is None
    completed = seen.events[-1]
    assert isinstance(completed, JobCompletedEvent)
    assert (completed.succeeded, completed.error, completed.result) == (
        False,
        "bad goal",
        None,
    )


@pytest.mark.asyncio
async def test_the_result_reaches_the_record_and_the_event(store):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    await queue.complete(job.job_id, succeeded=True, result="42", **_lease_of(job))
    completed = seen.events[-1]
    assert isinstance(completed, JobCompletedEvent)
    assert completed.result == "42" and completed.worker_id == _W1
    assert (await _stored(queue, job.job_id)).result == "42"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "succeeded, result", [(False, "an answer"), (True, 42), (True, b"bytes")]
)
async def test_a_result_off_a_success_or_not_text_is_refused(store, succeeded, result):
    queue = _queue(store)
    job = await _claimed(queue)
    with pytest.raises(ConfigurationError):
        await queue.complete(
            job.job_id, succeeded=succeeded, result=result, **_lease_of(job)
        )
    assert await queue.get(job.job_id) == job
    await queue.renew(job.job_id, **_lease_of(job))


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["complete", "release"])
@pytest.mark.parametrize("error", [42, b"bytes", ["crash"], RuntimeError("crash")])
async def test_an_error_that_is_not_text_is_refused(store, member, error):
    """A settle's error is the text the record keeps, or None; nothing else is written."""
    queue = _queue(store)
    job = await _claimed(queue)
    seen = _Seen()
    queue.bind_event_bus(seen.bus)
    settle = getattr(queue, member)
    extra = {"succeeded": False} if member == "complete" else {}
    with pytest.raises(ConfigurationError, match="error"):
        await settle(job.job_id, error=error, **extra, **_lease_of(job))
    assert await queue.get(job.job_id) == job
    assert seen.events == []
    await queue.renew(job.job_id, **_lease_of(job))


@pytest.mark.asyncio
async def test_a_finished_job_is_no_live_claim(store):
    queue = _queue(store)
    job = await _claimed(queue)
    await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
    with pytest.raises(LeaseLostError):
        await queue.release(job.job_id, **_lease_of(job))
    assert await queue.claim(worker_id=_W1) is None


# Park and resume


@pytest.mark.asyncio
async def test_park_takes_a_live_claim_to_waiting(store):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    seen.events.clear()
    lease = _lease_of(job)
    waiting = await queue.park(job.job_id, requests=[_ASK, _ASK_TOO], **lease)
    assert waiting.status is JobStatus.WAITING
    assert waiting.requests == (_ASK, _ASK_TOO)
    assert waiting.responses == ()
    assert waiting.lease_token is None and waiting.worker_id is None
    assert waiting.lease_expires_at is None
    assert waiting.attempt == 1
    assert seen.kinds() == ["JobParkedEvent"]
    parked = seen.events[0]
    assert isinstance(parked, JobParkedEvent)
    assert (parked.worker_id, parked.attempt, parked.request_count) == (_W1, 1, 2)
    for call in (
        queue.renew(job.job_id, **lease),
        queue.complete(job.job_id, succeeded=True, **lease),
        queue.release(job.job_id, **lease),
        queue.park(job.job_id, requests=[_ASK], **lease),
    ):
        with pytest.raises(LeaseLostError):
            await call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requests",
    [[], "ask", [_ASK, "ask"], [_ASK, _ASK], (InputResponse("r", allowed=True),)],
)
async def test_park_refuses_requests_that_are_not_distinct_input_requests(
    store, requests
):
    queue = _queue(store)
    job = await _claimed(queue)
    with pytest.raises(ConfigurationError):
        await queue.park(job.job_id, requests=requests, **_lease_of(job))
    assert await queue.get(job.job_id) == job


@pytest.mark.asyncio
async def test_a_waiting_job_is_never_claimed_or_reclaimed(store, clock):
    queue = _queue(store)
    job = await _claimed(queue)
    await queue.park(job.job_id, requests=[_ASK], **_lease_of(job))
    clock.now = CLOCK_START + 10 * _LEASE
    assert await queue.claim(worker_id=_W2) is None
    assert (await _stored(queue, job.job_id)).status is JobStatus.WAITING


@pytest.mark.asyncio
async def test_resume_returns_a_waiting_job_to_pending_with_the_answers(store):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    await queue.park(job.job_id, requests=[_ASK, _ASK_TOO], **_lease_of(job))
    seen.events.clear()
    pending = await queue.resume(job.job_id, [_yes(_ASK)])
    assert pending.status is JobStatus.PENDING
    assert pending.requests == (_ASK, _ASK_TOO)
    assert pending.responses == (_yes(_ASK),)
    assert pending.resumed is True
    assert pending.restart_backoff_seconds == 0.0
    assert pending.attempt == 1
    assert seen.kinds() == ["JobResumedEvent"]
    resumed = seen.events[0]
    assert isinstance(resumed, JobResumedEvent)
    assert (resumed.attempt, resumed.response_count) == (1, 1)


@pytest.mark.asyncio
async def test_resume_refuses_what_it_cannot_answer(store):
    queue = _queue(store)
    job = await _claimed(queue)
    pending = await queue.enqueue({"goal": "b"})
    await queue.park(job.job_id, requests=[_ASK], **_lease_of(job))
    waiting = await queue.get(job.job_id)
    for job_id, responses in (
        ("missing", [_yes(_ASK)]),
        (pending.job_id, [_yes(_ASK)]),
        (job.job_id, []),
        (job.job_id, "yes"),
        (job.job_id, [_ASK]),
        (job.job_id, [_yes(_ASK_TOO)]),
    ):
        with pytest.raises(ConfigurationError):
            await queue.resume(job_id, responses)  # type: ignore[arg-type]
    assert await queue.get(job.job_id) == waiting
    assert await queue.get(pending.job_id) == pending


@pytest.mark.asyncio
async def test_the_first_claim_after_a_resume_charges_no_attempt(store):
    queue = _queue(store)
    job = await _claimed(queue)
    await queue.park(job.job_id, requests=[_ASK], **_lease_of(job))
    await queue.resume(job.job_id, [_yes(_ASK)])
    again = await queue.claim(worker_id=_W2)
    assert again is not None
    assert again.attempt == 1
    assert again.resumed is True
    assert again.requests == (_ASK,) and again.responses == (_yes(_ASK),)
    assert again.restart_backoff_seconds == 0.0
    back = await queue.release(again.job_id, **_lease_of(again))
    assert back.resumed is False
    assert back.requests == (_ASK,) and back.responses == (_yes(_ASK),)
    third = await queue.claim(worker_id=_W2)
    assert third is not None and third.attempt == 2 and third.resumed is False


@pytest.mark.asyncio
async def test_a_crashed_resumed_job_is_charged(store, clock):
    with _caps(max_attempts=2):
        queue = _queue(store)
    job = await _claimed(queue)
    await queue.park(job.job_id, requests=[_ASK], **_lease_of(job))
    await queue.resume(job.job_id, [_yes(_ASK)])
    resumed = await queue.claim(worker_id=_W2)
    assert resumed is not None and resumed.attempt == 1
    assert resumed.lease_expires_at is not None
    clock.now = resumed.lease_expires_at + 1
    charged = await queue.claim(worker_id=_W1)
    assert charged is not None
    assert charged.attempt == 2 and charged.resumed is False
    assert charged.lease_expires_at is not None
    clock.now = charged.lease_expires_at + 1
    assert await queue.claim(worker_id=_W1) is None
    assert (await _stored(queue, job.job_id)).status is JobStatus.FAILED


@pytest.mark.asyncio
async def test_a_finish_drops_the_requests_and_answers(store):
    queue = _queue(store)
    job = await _claimed(queue)
    await queue.park(job.job_id, requests=[_ASK], **_lease_of(job))
    await queue.resume(job.job_id, [_yes(_ASK)])
    again = await queue.claim(worker_id=_W1)
    assert again is not None
    done = await queue.complete(again.job_id, succeeded=True, **_lease_of(again))
    assert done.requests == () and done.responses == () and done.resumed is False


# The bus


@pytest.mark.asyncio
async def test_job_events_reach_the_bus_bound_last(store):
    first = _Seen()
    second = _Seen()
    queue = _queue(store)
    job = await _claimed(queue)
    queue.bind_event_bus(first.bus)
    await queue.renew(job.job_id, **_lease_of(job))
    queue.bind_event_bus(second.bus)
    await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
    assert first.events == []
    assert second.kinds() == ["JobCompletedEvent"]
    queue.bind_event_bus(None)
    await queue.enqueue({"goal": "b"})
    await queue.claim(worker_id=_W1)
    assert second.kinds() == ["JobCompletedEvent"]


@pytest.mark.asyncio
async def test_the_claim_event_names_the_worker_and_attempt(store):
    seen = _Seen()
    queue = _queue(store)
    queue.bind_event_bus(seen.bus)
    job = await _claimed(queue)
    claimed = seen.events[-1]
    assert isinstance(claimed, JobClaimedEvent)
    assert (claimed.job_id, claimed.worker_id, claimed.attempt) == (job.job_id, _W1, 1)


@pytest.mark.asyncio
async def test_bind_event_bus_refuses_what_is_not_a_bus(store):
    with pytest.raises(ConfigurationError):
        _queue(store).bind_event_bus(object())  # type: ignore[arg-type]


class _RefusesEverySwap(MinimalJobStore):
    """A broken store: its swap refuses even at the revision it holds."""

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        raise JobConflict(record.job_id, revision)


@pytest.mark.asyncio
async def test_a_store_refusing_a_swap_at_its_own_revision_is_named():
    store = _RefusesEverySwap()
    queue = _queue(store)
    job = await queue.enqueue({"goal": "a"})
    assert await asyncio.wait_for(queue.claim(worker_id=_W1), 5) is None
    await store.add(
        replace(
            job, job_id="held", status=JobStatus.CLAIMED, worker_id=_W1, lease_token="t"
        )
    )
    with pytest.raises(ConfigurationError, match="revision it holds"):
        await asyncio.wait_for(queue.renew("held", worker_id=_W1, lease_token="t"), 5)


# Worker processes over one FileJobStore folder

_JOBS = 24
_RACERS = 4
_CHILD_BOUND_S = 120.0


def _claim_until_none(root: str, worker: str, barrier, outcome: str) -> None:
    """A worker process: claim and complete jobs until none is pending, then name them."""

    async def work() -> list[str]:
        queue = WorkQueue(FileJobStore(root))
        taken: list[str] = []
        while (job := await queue.claim(worker_id=worker)) is not None:
            taken.append(job.job_id)
            await queue.complete(job.job_id, succeeded=True, **_lease_of(job))
        return taken

    barrier.wait(_CHILD_BOUND_S)
    Path(outcome).write_text("\n".join(asyncio.run(work())), encoding="utf-8")


def test_worker_processes_over_one_folder_claim_each_job_once(tmp_path: Path) -> None:
    root = str(tmp_path / "jobs")
    queue = WorkQueue(FileJobStore(root))
    ids = [f"job{n:02d}" for n in range(_JOBS)]

    async def fill() -> None:
        for job_id in ids:
            await queue.enqueue({"goal": job_id}, job_id=job_id)

    asyncio.run(fill())
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(_RACERS)
    outcomes = [tmp_path / f"outcome-{n}" for n in range(_RACERS)]
    racers = [
        ctx.Process(
            target=_claim_until_none,
            args=(root, f"w{n}", barrier, str(outcomes[n])),
            daemon=True,
        )
        for n in range(_RACERS)
    ]
    for racer in racers:
        racer.start()
    try:
        for racer in racers:
            racer.join(timeout=_CHILD_BOUND_S)
            assert racer.exitcode == 0, "a worker process did not end cleanly"
    finally:
        for racer in racers:
            if racer.is_alive():
                racer.kill()
                racer.join(5.0)

    taken = [
        job_id
        for outcome in outcomes
        for job_id in outcome.read_text(encoding="utf-8").split()
    ]
    assert sorted(taken) == ids
    finished = asyncio.run(queue.list_jobs())
    assert sorted(job.job_id for job in finished) == ids
    assert {(job.status, job.attempt, job.revision) for job in finished} == {
        (JobStatus.SUCCEEDED, 1, 2)
    }
