# tests/modules/orchestration/test_orchestration.py
"""WorkQueue over FileJobStore, and JobRunner tests."""

from __future__ import annotations

import asyncio
import inspect
import json
import multiprocessing
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import pytest

from fairlib.conformance.partners import (
    MinimalJobStore,
    MinimalSessionStore,
    ScriptedAdapter,
)
from fairlib.core import work_queue
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings_overlay
from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    InvalidAgentInputError,
    LeaseLostError,
    WorkQueueBusyError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    JobClaimedEvent,
    JobCompletedEvent,
    JobDeadLetterEvent,
    JobQuarantinedEvent,
    JobReclaimedEvent,
    JobReleasedEvent,
    JobRestartEvent,
)
from fairlib.core.file_session_store import FileSessionStore
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.orchestration import AbstractJobStore
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, observation_text
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Status
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import JobRecord, JobStatus, ModelNeeds, SessionStatus
from fairlib.core.work_queue import WorkQueue
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.orchestration import FileJobStore, JobRunner
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.conftest import CLOCK_START, Clock
from tests.core.log_view import TEXT, observation_of, step_of

# How long a test waits for a signal that proves progress (a renew, a
# finished run). It bounds only a failing run; a passing run returns
# as soon as the signal fires, so a loaded machine never turns a pass into a
# timeout.
_PATIENCE_SECONDS = 10.0


class _FakeAgent(AbstractAgent):
    """Minimal AbstractAgent stub for JobRunner.run_one tests.

    It holds a log of its own until the runner sets the job's, and writes
    through append, as a log opened on a store is written. resume=True
    continues a last user turn with no final answer and otherwise reads the
    goal as a plain run does, as the agent contract says.
    """

    def __init__(
        self,
        *,
        hold_seconds: float = 0.0,
        crash_after_turns: Optional[int] = None,
        fail_with: Optional[BaseException] = None,
    ) -> None:
        self.session_log = SessionLog()
        self.hold_seconds = hold_seconds
        self.crash_after_turns = crash_after_turns
        self.fail_with = fail_with
        self.ticks = 0
        self.cancelled = False
        self.arun_calls = 0
        self.started = threading.Event()

    @property
    def history(self) -> tuple[Message, ...]:
        assert self.session_log is not None
        return TranscriptView(self.session_log, TEXT).messages

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert isinstance(user_input, str)
        self.arun_calls += 1
        self.started.set()
        if self.fail_with is not None:
            raise self.fail_with
        # The store's write can be where a cancel lands, so it is under the try.
        try:
            log = self.session_log
            assert log is not None
            if not (resume and log.last_request is not None and not log.turn.answered):
                await log.append([Commit("user", Message.user(user_input))])
            turns_done = sum(1 for m in self.history if m.role == "assistant")
            if (
                self.crash_after_turns is not None
                and turns_done >= self.crash_after_turns
            ):
                raise RuntimeError("worker crashed")
            deadline = time.time() + self.hold_seconds
            while time.time() < deadline:
                self.ticks += 1
                await asyncio.sleep(0.02)
            await log.append([step_of("ok")])
            return "ok"
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _RenewSignalStore(AbstractJobStore):
    """A FileJobStore that signals each renewing swap after the runner's first.

    The runner's first renew checks its fresh claim and passes through. On
    each later renew renewed is set; with steal, another worker claims the
    job just before the renew's swap, so the swap is refused and the queue
    finds the lease lost; with renew_error, the swap raises it, as a store
    that cannot reach its backend does. Either waits for raise_after first,
    so it reaches a run that is under way.
    """

    def __init__(
        self,
        root: Path,
        *,
        steal: bool = False,
        renew_error: Optional[Exception] = None,
        raise_after: Optional[threading.Event] = None,
    ):
        self._inner = FileJobStore(root)
        self._steal = steal
        self._renew_error = renew_error
        self._raise_after = raise_after
        self._renews = 0
        self.renewed = threading.Event()

    async def add(self, record: JobRecord) -> None:
        await self._inner.add(record)

    async def get(self, job_id: str) -> Optional[JobRecord]:
        return await self._inner.get(job_id)

    async def list_jobs(
        self, *, status: Optional[JobStatus] = None
    ) -> Sequence[JobRecord]:
        return await self._inner.list_jobs(status=status)

    async def swap(self, record: JobRecord, *, revision: int) -> None:
        held = await self._inner.get(record.job_id)
        renewing = (
            held is not None
            and held.status is JobStatus.CLAIMED
            and record.status is JobStatus.CLAIMED
            and record.lease_token == held.lease_token
        )
        if renewing:
            self._renews += 1
        if held is not None and renewing and self._renews > 1:
            self.renewed.set()
            if self._raise_after is not None:
                await asyncio.to_thread(self._raise_after.wait, _PATIENCE_SECONDS)
            if self._renew_error is not None:
                raise self._renew_error
            if self._steal:
                stolen = replace(
                    held,
                    worker_id="thief",
                    lineage=held.lineage + ("thief",),
                    lease_token="stolen",
                    revision=held.revision + 1,
                )
                await self._inner.swap(stolen, revision=held.revision)
        await self._inner.swap(record, revision=revision)


def _file_queue(root: Path | str, events: Optional[AgentEventBus] = None) -> WorkQueue:
    """A WorkQueue over a FileJobStore at root, both reporting to events."""
    queue = WorkQueue(FileJobStore(root, events=events))
    queue.bind_event_bus(events)
    return queue


async def _stored(queue: WorkQueue, job_id: str) -> JobRecord:
    """The queue's record of job_id, which the test has enqueued."""
    got = await queue.get(job_id)
    assert got is not None
    return got


def _caps(**values: float):
    """Set limits.orchestration fields for a block.

    A queue or runner built inside the block keeps those caps after it ends.
    """
    return settings_overlay(
        {f"limits.orchestration.{name}": value for name, value in values.items()}
    )


_LEASE = 30.0
# The runner renews at half the lease.
_RENEW_INTERVAL = _LEASE / 2


@pytest.fixture
def renewing_clock(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> Clock:
    """The queue's clock, moved on by each sleep of the runner's renew interval.

    That sleep returns at once, so the runner's renew loop runs at the pace
    of the test and never waits on the wall clock.
    """
    real_sleep = asyncio.sleep

    async def sleep(delay, result=None):
        if delay != _RENEW_INTERVAL:
            return await real_sleep(delay, result)
        clock.now += delay
        return await real_sleep(0, result)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return clock


async def _ended_by_the_renew(run):
    """Await run, failing when it has not ended within the patience bound.

    run_one returns when its run is cancelled after a lease loss, so a
    timeout's cancel would end it too; the bound is read without one.
    """
    task = asyncio.ensure_future(run)
    done, _ = await asyncio.wait({task}, timeout=_PATIENCE_SECONDS)
    if not done:
        task.cancel()
        await asyncio.wait({task}, timeout=_PATIENCE_SECONDS)
        pytest.fail(f"run_one did not end within {_PATIENCE_SECONDS} s of its start")
    return task.result()


def _runner(queue, tmp_path, **kwargs):
    sessions = kwargs.pop("sessions", None) or FileSessionStore(tmp_path / "sessions")
    return JobRunner(
        queue,
        worker_id=kwargs.pop("worker_id", "w"),
        sessions=sessions,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_file_queue_atomic_claim_across_instances(tmp_path: Path):
    """Two queues over FileJobStore instances (two processes' stand-in) share one root."""
    root = tmp_path / "q"
    q1 = _file_queue(root)
    await q1.enqueue({"task": "a"}, job_id="a")
    await q1.enqueue({"task": "b"}, job_id="b")
    claimed: list[str] = []

    def worker(name: str) -> None:
        queue = _file_queue(root)
        job = asyncio.run(queue.claim(worker_id=name))
        if job is not None:
            claimed.append(job.job_id)

    import threading

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == ["a", "b"]
    assert await _file_queue(root).claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_file_queue_rejects_unsafe_job_id(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(ConfigurationError):
        await queue.enqueue({"n": 1}, job_id="../escape")
    with pytest.raises(ConfigurationError):
        await queue.enqueue({"n": 1}, job_id="has spaces")


@pytest.mark.asyncio
async def test_file_queue_complete_and_list(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"n": 1}, job_id="one")
    job = await queue.claim(worker_id="w1")
    assert job is not None
    assert job.status is JobStatus.CLAIMED
    assert job.lease_token
    done = await queue.complete(
        job.job_id,
        succeeded=True,
        worker_id="w1",
        lease_token=job.lease_token,
    )
    assert done.status is JobStatus.SUCCEEDED
    assert (await _stored(queue, "one")).status is JobStatus.SUCCEEDED
    assert len(await queue.list_jobs(status=JobStatus.SUCCEEDED)) == 1


@pytest.mark.asyncio
async def test_file_queue_renew_prevents_lease_reclaim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """renew extends lease so a live worker is not reclaimed."""
    now = 100.0
    monkeypatch.setattr(work_queue, "_now", lambda: now)
    with _caps(claim_lease_seconds=0.2):
        queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"y": 2}, job_id="job2")
    claimed = await queue.claim(worker_id="a")
    assert claimed is not None
    now = 100.15
    assert claimed.lease_token is not None
    await queue.renew("job2", worker_id="a", lease_token=claimed.lease_token)
    now = 100.25
    assert await queue.claim(worker_id="b") is None
    done = await queue.complete(
        "job2",
        succeeded=True,
        worker_id="a",
        lease_token=claimed.lease_token,
    )
    assert done.status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_file_queue_rejects_non_json_payload(tmp_path: Path):
    """A payload value JSON does not have is refused naming its key path."""
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match=r"at \$\.x, which is not JSON data"):
        await queue.enqueue({"x": object()}, job_id="bad")


@pytest.mark.asyncio
async def test_file_queue_rejects_non_str_payload_keys(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="keys must be strings"):
        await queue.enqueue({1: "a"}, job_id="k1")  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
async def test_file_queue_max_attempts_dead_letters(tmp_path: Path, clock: Clock):
    """expired claims beyond max_attempts land in done as FAILED."""
    bus = AgentEventBus()
    dead = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=1):
        queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"z": 3}, job_id="job3")
    first = await queue.claim(worker_id="a")
    assert first is not None
    assert first.attempt == 1
    clock.now = CLOCK_START + _LEASE + 1
    assert await queue.claim(worker_id="b") is None
    got = await queue.get("job3")
    assert got is not None
    assert got.status is JobStatus.FAILED
    assert len(dead) == 1


@pytest.mark.asyncio
async def test_file_queue_release_respects_max_attempts(tmp_path: Path):
    """release dead-letters when max_attempts is spent."""
    bus = AgentEventBus()
    dead = []
    restarts = []
    event_order = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    bus.subscribe(JobDeadLetterEvent, lambda event: event_order.append("dead-letter"))
    bus.subscribe(JobReleasedEvent, lambda event: event_order.append("released"))
    bus.subscribe(JobRestartEvent, restarts.append)
    with _caps(claim_lease_seconds=30.0, max_attempts=2, base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "x"}, job_id="loop")
    released = None
    for _ in range(2):
        job = await queue.claim(worker_id="w")
        assert job is not None
        released = await queue.release(
            job.job_id,
            worker_id="w",
            lease_token=job.lease_token or "",
            error="worker crashed",
        )
    assert released is not None and released.status is JobStatus.FAILED
    assert len(dead) == 1
    assert event_order[-2:] == ["released", "dead-letter"]
    assert await queue.claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_file_queue_renew_and_complete_reject_stale_token(
    tmp_path: Path, clock: Clock
):
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0):
        queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"g": 1}, job_id="job")
    first = await queue.claim(worker_id="old")
    assert first is not None
    clock.now = CLOCK_START + _LEASE + 1
    second = await queue.claim(worker_id="new")
    assert second is not None
    assert second.lease_token != first.lease_token
    with pytest.raises(LeaseLostError):
        await queue.renew("job", worker_id="old", lease_token=first.lease_token or "")
    with pytest.raises(LeaseLostError):
        await queue.complete(
            "job",
            succeeded=True,
            worker_id="old",
            lease_token=first.lease_token or "",
        )
    with pytest.raises(LeaseLostError):
        await queue.renew("job", worker_id="old", lease_token=first.lease_token or "")
    await queue.renew("job", worker_id="new", lease_token=second.lease_token or "")


@pytest.mark.asyncio
async def test_file_queue_rejects_reenqueue_of_done_id(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"version": 1}, job_id="same")
    first = await queue.claim(worker_id="w")
    assert first is not None
    await queue.complete(
        "same",
        succeeded=True,
        worker_id="w",
        lease_token=first.lease_token or "",
    )
    with pytest.raises(DuplicateJobError, match="already"):
        await queue.enqueue({"version": 2}, job_id="same")
    assert (await _stored(queue, "same")).payload["version"] == 1


@pytest.mark.asyncio
async def test_file_queue_corrupt_pending_quarantined(tmp_path: Path):
    bus = AgentEventBus()
    quarantined = []
    bus.subscribe(JobQuarantinedEvent, quarantined.append)
    queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"ok": True}, job_id="good")
    bad = tmp_path / "q" / "jobs" / "aaa.json"
    bad.write_text("", encoding="utf-8")
    claimed = await queue.claim(worker_id="w")
    assert claimed is not None
    assert claimed.job_id == "good"
    corrupt_files = list((tmp_path / "q" / "corrupt").glob("*.json"))
    assert len(corrupt_files) == 1
    note = corrupt_files[0].with_suffix(".json.reason").read_text(encoding="utf-8")
    assert note.startswith("aaa.json: ")
    assert len(quarantined) == 1


@pytest.mark.asyncio
async def test_file_queue_emits_claim_and_reclaim_events(tmp_path: Path, clock: Clock):
    bus = AgentEventBus()
    claimed_events = []
    reclaimed_events = []
    bus.subscribe(JobClaimedEvent, claimed_events.append)
    bus.subscribe(JobReclaimedEvent, reclaimed_events.append)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0):
        queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"t": 1}, job_id="e1")
    job = await queue.claim(worker_id="a")
    assert job is not None
    assert len(claimed_events) == 1
    assert "lease_token" not in JobClaimedEvent.__dataclass_fields__
    clock.now = CLOCK_START + _LEASE + 1
    again = await queue.claim(worker_id="b")
    assert again is not None
    assert len(reclaimed_events) == 1


def test_file_queue_dirs_are_private(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    del queue
    for name in ("jobs", "corrupt"):
        mode = (tmp_path / "q" / name).stat().st_mode & 0o777
        assert mode == 0o700


# A bound on every wait across the two processes, generous for a loaded host.
_MP_BOUND_S = 60.0


def _mp_renewing_worker(root: str, job_id: str, worker_id: str, now, release) -> None:
    """A worker process on the shared clock now: claim, renew until release, complete."""
    work_queue._now = lambda: now.value
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0):
        queue = _file_queue(root)
    asyncio.run(_hold_and_complete(queue, job_id, worker_id, release))


async def _hold_and_complete(
    queue: WorkQueue, job_id: str, worker_id: str, release
) -> None:
    job = await queue.claim(worker_id=worker_id)
    if job is None or job.job_id != job_id:
        return
    token = job.lease_token or ""
    deadline = time.monotonic() + _MP_BOUND_S
    while not release.is_set() and time.monotonic() < deadline:
        await queue.renew(job_id, worker_id=worker_id, lease_token=token)
        await asyncio.sleep(0.02)
    await queue.complete(job_id, succeeded=True, worker_id=worker_id, lease_token=token)


async def _until_record(queue: WorkQueue, job_id: str, holds) -> JobRecord:
    """The job's record once holds(record) is true, failing past the bound."""
    deadline = time.monotonic() + _MP_BOUND_S
    while time.monotonic() < deadline:
        got = await queue.get(job_id)
        if got is not None and holds(got):
            return got
        await asyncio.sleep(0.02)
    pytest.fail(f"job {job_id!r} never reached the awaited record")


@pytest.mark.asyncio
async def test_file_queue_multiprocess_renew_excludes_second_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A renewing worker process keeps its claim well past the lease it first took.

    Both processes read one clock the test moves, so no load on the host
    can make a lease run out.
    """
    root = str(tmp_path / "q")
    ctx = multiprocessing.get_context("spawn")
    now = ctx.Value("d", CLOCK_START)
    release = ctx.Event()
    monkeypatch.setattr(work_queue, "_now", lambda: now.value)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0):
        queue = _file_queue(root)
        intruder = _file_queue(root)
    await queue.enqueue({"work": True}, job_id="solo")
    p = ctx.Process(
        target=_mp_renewing_worker, args=(root, "solo", "keeper", now, release)
    )
    p.start()
    try:
        await _until_record(
            queue,
            "solo",
            lambda got: got.status is JobStatus.CLAIMED and got.worker_id == "keeper",
        )
        # Three moves of most of a lease each carry the clock well past the
        # first lease; after each, a renew lands before the intruder tries.
        for _ in range(3):
            with now.get_lock():
                now.value += _LEASE * 0.8
                moved_to = now.value
            await _until_record(
                queue,
                "solo",
                lambda got, floor=moved_to + _LEASE: (
                    (got.lease_expires_at or 0.0) >= floor
                ),
            )
            assert await intruder.claim(worker_id="intruder") is None
        release.set()
        await asyncio.to_thread(p.join, _MP_BOUND_S)
    finally:
        if p.is_alive():
            p.terminate()
            p.join(5)
    assert p.exitcode == 0
    done = await queue.get("solo")
    assert done is not None
    assert done.status is JobStatus.SUCCEEDED
    assert done.worker_id == "keeper"
    assert now.value > CLOCK_START + _LEASE * 2


@pytest.mark.asyncio
async def test_run_one_typed_fairlib_error_completes_failed(tmp_path: Path):
    """FairlibError from arun completes failed without release retry."""
    bus = AgentEventBus()
    completed = []
    released = []
    bus.subscribe(JobCompletedEvent, completed.append)
    bus.subscribe(JobReleasedEvent, released.append)
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q", events=bus)
        runner = _runner(queue, tmp_path)
    await queue.enqueue({"goal": "bad"}, job_id="typed")
    agent = _FakeAgent(
        fail_with=InvalidAgentInputError("goal rejected by input validation")
    )
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert "InvalidAgentInputError" in (finished.last_error or "")
    assert len(completed) == 1
    assert len(released) == 0
    assert await queue.claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_run_one_crash_resume_via_session_store(tmp_path: Path):
    """Fresh agent after crash sees stored turns."""
    bus = AgentEventBus()
    restarts = []
    bus.subscribe(JobRestartEvent, restarts.append)
    sessions = FileSessionStore(tmp_path / "sessions")
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q", events=bus)
        runner1 = JobRunner(queue, worker_id="w1", sessions=sessions)
        runner2 = JobRunner(queue, worker_id="w2", sessions=sessions)
    await queue.enqueue({"goal": "do work"}, job_id="resume")
    agent1 = _FakeAgent(crash_after_turns=0)
    # First call: user message appended, then crash (0 assistant turns yet).
    # crash_after_turns=0 means crash immediately after checking turns_done>=0.
    released = await runner1.run_one(agent1)
    assert released is not None
    assert released.status is JobStatus.PENDING
    assert len(restarts) == 1
    assert await sessions.exists("resume")
    stored = await sessions.read("resume")
    assert any(isinstance(r, Commit) and r.kind == "user" for r in stored)

    agent2 = _FakeAgent()
    finished = await runner2.run_one(agent2)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert agent2.session_log is not None
    assert agent2.session_log.session_id == "resume"
    assert any(m.role == "user" for m in agent2.history)
    assert any(m.text == "ok" for m in agent2.history)
    assert [m.text for m in TranscriptView(agent2.session_log, TEXT).messages] == [
        m.text
        for m in TranscriptView(
            await SessionLog.open(sessions, "resume"), TEXT
        ).messages
    ]


@pytest.mark.asyncio
async def test_run_one_resume_uses_the_agent_contract(tmp_path: Path):
    class ResumeIgnoringAgent(AbstractAgent):
        def __init__(self):
            self.session_log = SessionLog()
            self.resume_seen = False
            self.prior: list[str] = []

        async def arun(self, user_input, *, resume: bool = False):
            assert self.session_log is not None
            self.resume_seen = resume
            self.prior = [
                m.text for m in TranscriptView(self.session_log, TEXT).messages
            ]
            await self.session_log.append([step_of("done")])
            return "done"

    sessions = FileSessionStore(tmp_path / "sessions")
    earlier = await SessionLog.open(sessions, "resume-contract")
    await earlier.append([Commit("user", Message.user("prior"))])
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "continue"}, job_id="resume-contract")
    agent = ResumeIgnoringAgent()

    finished = await _runner(queue, tmp_path, sessions=sessions).run_one(agent)

    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert agent.resume_seen is True
    assert agent.prior == ["prior"]


@pytest.mark.asyncio
async def test_run_one_cancels_arun_on_mid_work_lease_loss(
    tmp_path: Path, renewing_clock: Clock
):
    """renew LeaseLostError deterministically cancels agent.arun."""
    agent = _FakeAgent(hold_seconds=_PATIENCE_SECONDS * 2)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0, base_backoff_seconds=0.0):
        store = _RenewSignalStore(tmp_path / "q", steal=True, raise_after=agent.started)
        queue = WorkQueue(store)
        runner = _runner(queue, tmp_path, worker_id="keeper")
    await queue.enqueue({"goal": "long"}, job_id="lease")
    result = await _ended_by_the_renew(runner.run_one(agent))

    assert store.renewed.is_set()
    assert agent.cancelled is True
    assert result is None or result.status is not JobStatus.SUCCEEDED
    final = await queue.get("lease")
    assert final is not None
    assert final.status is JobStatus.CLAIMED
    assert final.worker_id == "thief"


@pytest.mark.asyncio
async def test_run_one_cancels_arun_when_renew_cannot_reach_queue(
    tmp_path: Path, renewing_clock: Clock
):
    agent = _FakeAgent(hold_seconds=_PATIENCE_SECONDS * 2)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0, base_backoff_seconds=0.0):
        store = _RenewSignalStore(
            tmp_path / "q",
            renew_error=WorkQueueBusyError("renew unavailable"),
            raise_after=agent.started,
        )
        queue = WorkQueue(store)
        runner = _runner(queue, tmp_path)
    await queue.enqueue({"goal": "long"}, job_id="busy")

    result = await _ended_by_the_renew(runner.run_one(agent))

    assert store.renewed.is_set()
    assert agent.cancelled is True
    assert result is None or result.status is not JobStatus.SUCCEEDED


class _OutsideCancelAgent(_FakeAgent):
    """A _FakeAgent that cancels the run_one task as its own run is cancelled.

    The runner cancels the agent's run on a lease loss; the cancel of
    run_one lands while that run unwinds, as a shutdown or a caller's
    timeout landing just after the loss would.
    """

    run_one_task: Optional[asyncio.Future] = None

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        try:
            return await super().arun(user_input, resume=resume)
        except asyncio.CancelledError:
            if self.run_one_task is not None:
                self.run_one_task.cancel()
            raise


@pytest.mark.asyncio
async def test_a_cancel_of_run_one_after_a_lease_loss_ends_it_cancelled(
    tmp_path: Path, renewing_clock: Clock
):
    """run_one cancelled from outside after its lease is lost raises CancelledError."""
    agent = _OutsideCancelAgent(hold_seconds=_PATIENCE_SECONDS * 2)
    with _caps(claim_lease_seconds=_LEASE, max_attempts=0, base_backoff_seconds=0.0):
        store = _RenewSignalStore(tmp_path / "q", steal=True, raise_after=agent.started)
        queue = WorkQueue(store)
        runner = _runner(queue, tmp_path, worker_id="keeper")
    await queue.enqueue({"goal": "long"}, job_id="lease")
    run = asyncio.ensure_future(runner.run_one(agent))
    agent.run_one_task = run

    done, _ = await asyncio.wait({run}, timeout=_PATIENCE_SECONDS)
    if not done:
        run.cancel()
        await asyncio.wait({run}, timeout=_PATIENCE_SECONDS)
        pytest.fail(f"run_one did not end within {_PATIENCE_SECONDS} s of its start")

    assert store.renewed.is_set()
    assert agent.cancelled is True
    assert run.cancelled(), f"run_one returned {run.result()!r}"
    final = await queue.get("lease")
    assert final is not None
    assert final.worker_id == "thief"


@pytest.mark.asyncio
async def test_run_one_renews_during_restart_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, renewing_clock: Clock
):
    """The runner sleeps the record's backoff before the agent runs, renewing meanwhile."""
    backoff = 47.0
    with _caps(
        claim_lease_seconds=_LEASE,
        max_attempts=0,
        base_backoff_seconds=backoff,
        max_backoff_seconds=backoff,
    ):
        store = _RenewSignalStore(tmp_path / "q")
        queue = WorkQueue(store)
        runner = _runner(queue, tmp_path, worker_id="second")
    await queue.enqueue({"goal": "retry"}, job_id="backoff")
    first = await queue.claim(worker_id="first")
    assert first is not None
    released = await queue.release(
        first.job_id,
        worker_id="first",
        lease_token=first.lease_token or "",
        error="crash",
    )
    assert released.restart_backoff_seconds == backoff
    agent = _FakeAgent()
    slept: list = []
    runs_while_asleep: list = []
    real_sleep = asyncio.sleep

    async def sleep(delay, result=None):
        if delay != backoff:
            return await real_sleep(delay, result)
        # The backoff ends once a renew has landed, so the renew is inside it.
        slept.append(delay)
        renewed = await asyncio.to_thread(store.renewed.wait, _PATIENCE_SECONDS)
        runs_while_asleep.append((renewed, agent.arun_calls))
        return result

    monkeypatch.setattr(asyncio, "sleep", sleep)
    finished = await asyncio.wait_for(runner.run_one(agent), _PATIENCE_SECONDS * 2)
    assert slept == [backoff]
    assert runs_while_asleep == [(True, 0)]
    assert agent.arun_calls == 1
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_file_queue_complete_records_the_result_and_round_trips(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "sum"}, job_id="sum")
    job = await queue.claim(worker_id="w1")
    assert job is not None and job.result is None
    assert job.lease_token is not None
    done = await queue.complete(
        job.job_id,
        succeeded=True,
        result="The sum is 15.",
        worker_id="w1",
        lease_token=job.lease_token,
    )
    assert done.result == "The sum is 15."
    assert completed[0].result == "The sum is 15."
    # A second instance reads the record back from disk.
    assert (
        await _stored(_file_queue(tmp_path / "q"), "sum")
    ).result == "The sum is 15."


@pytest.mark.asyncio
async def test_file_queue_failed_completion_refuses_a_result(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="x")
    job = await queue.claim(worker_id="w1")
    assert job is not None and job.lease_token is not None
    with pytest.raises(ConfigurationError, match="result"):
        await queue.complete(
            job.job_id,
            succeeded=False,
            error="boom",
            result="partial",
            worker_id="w1",
            lease_token=job.lease_token,
        )
    assert (await _stored(queue, "x")).status is JobStatus.CLAIMED


@pytest.mark.asyncio
async def test_file_queue_reads_a_record_written_without_a_result(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="old")
    path = tmp_path / "q" / "jobs" / "old.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("result", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert (await _stored(queue, "old")).result is None


@pytest.mark.asyncio
async def test_run_one_records_the_answer_on_the_job(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "do work"}, job_id="answer")
    finished = await _runner(queue, tmp_path).run_one(_FakeAgent())
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result == "ok"
    assert (await _stored(queue, "answer")).result == "ok"
    assert [event.result for event in completed] == ["ok"]


@pytest.mark.asyncio
async def test_run_until_empty_runs_every_pending_job_and_returns(tmp_path: Path):
    queue = _file_queue(tmp_path / "q")
    for job_id in ("a", "b", "c"):
        await queue.enqueue({"goal": "do work"}, job_id=job_id)
    await _runner(queue, tmp_path).run(_FakeAgent(), until_empty=True)
    jobs = await queue.list_jobs()
    assert sorted(job.job_id for job in jobs) == ["a", "b", "c"]
    assert {(job.status, job.result) for job in jobs} == {(JobStatus.SUCCEEDED, "ok")}


@pytest.mark.asyncio
async def test_run_polls_for_a_job_queued_later_until_cancelled(tmp_path: Path):
    """run waits poll_seconds, read when the runner is built, between empty claims."""
    queue = _file_queue(tmp_path / "q")
    with _caps(poll_seconds=0.01):
        runner = _runner(queue, tmp_path)
    worker = asyncio.ensure_future(runner.run(_FakeAgent()))
    await asyncio.sleep(0.05)
    await queue.enqueue({"goal": "do work"}, job_id="late")
    deadline = time.monotonic() + _PATIENCE_SECONDS
    while (await _stored(queue, "late")).status is not JobStatus.SUCCEEDED:
        assert time.monotonic() < deadline, "run never took the job queued later"
        await asyncio.sleep(0.01)
    assert not worker.done()
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker


@pytest.mark.asyncio
async def test_run_one_failure_carries_no_result(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "bad"}, job_id="failed")
    agent = _FakeAgent(fail_with=InvalidAgentInputError("rejected"))
    finished = await _runner(queue, tmp_path).run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert finished.result is None
    assert completed[0].result is None


class _ReturningAgent(_FakeAgent):
    """A _FakeAgent whose arun returns a fixed value."""

    def __init__(self, value: object) -> None:
        super().__init__()
        self.value = value

    async def arun(self, goal: str, *, resume: bool = False):  # pyright: ignore[reportIncompatibleMethodOverride]
        self.arun_calls += 1
        return self.value


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [{"answer": 15}, 15, ["ok"], None, ""])
async def test_run_one_fails_an_answer_that_is_not_text(tmp_path: Path, value):
    """An answer that is not a non-empty str completes the job failed naming its type."""
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "do work"}, job_id="odd")
    finished = await _runner(queue, tmp_path).run_one(_ReturningAgent(value))
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert finished.result is None
    assert "ConfigurationError" in (finished.last_error or "")
    assert type(value).__name__ in (finished.last_error or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [{"answer": 15}, 15, b"ok"])
async def test_file_queue_complete_refuses_a_result_that_is_not_text(
    tmp_path: Path, value
):
    """complete refuses a non-text result and leaves the claim live."""
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="x")
    job = await queue.claim(worker_id="w1")
    assert job is not None and job.lease_token is not None
    with pytest.raises(ConfigurationError, match="not text"):
        await queue.complete(
            job.job_id,
            succeeded=True,
            result=value,
            worker_id="w1",
            lease_token=job.lease_token,
        )
    assert (await _stored(queue, "x")).status is JobStatus.CLAIMED


@pytest.mark.parametrize("cls", [FileJobStore, WorkQueue, JobRunner])
def test_the_queue_and_the_runner_take_no_limits_keyword(cls):
    """Orchestration caps are configured one way: through settings."""

    assert "limits" not in inspect.signature(cls.__init__).parameters


def test_the_orchestration_interface_module_carries_no_limits_type():
    """No interface method takes the caps, so no caps type is public there."""
    import fairlib.core.interfaces.orchestration as interface

    assert not hasattr(interface, "OrchestrationLimits")


@pytest.mark.asyncio
async def test_the_queue_reads_its_caps_from_settings_at_construction(tmp_path: Path):
    """A queue built under an overlay keeps those caps after the overlay ends."""
    bus = AgentEventBus()
    dead = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    with _caps(claim_lease_seconds=30.0, max_attempts=1):
        queue = _file_queue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "x"}, job_id="capped")
    job = await queue.claim(worker_id="w")
    assert job is not None
    released = await queue.release(
        job.job_id, worker_id="w", lease_token=job.lease_token or "", error="crash"
    )
    assert released.status is JobStatus.FAILED
    assert len(dead) == 1


def test_the_runner_reads_its_lease_from_settings_at_construction(tmp_path: Path):
    """The runner renews at half the configured claim lease."""
    queue = _file_queue(tmp_path / "q")
    with _caps(claim_lease_seconds=8.0):
        runner = _runner(queue, tmp_path)
    assert runner._renew_interval == 4.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("claim_lease_seconds", 0),
        ("claim_lease_seconds", -1),
        ("poll_seconds", 0),
        ("poll_seconds", -1),
        ("max_attempts", -1),
        ("base_backoff_seconds", -0.5),
        ("max_backoff_seconds", -1),
    ],
)
def test_the_settings_schema_refuses_an_out_of_range_cap(field, value):
    with pytest.raises(ConfigurationError):
        with _caps(**{field: value}):
            pass


@pytest.mark.asyncio
async def test_bind_event_bus_replaces_the_bus_and_none_detaches_it(tmp_path: Path):
    first, second = AgentEventBus(), AgentEventBus()
    on_first: list[JobClaimedEvent] = []
    on_second: list[JobClaimedEvent] = []
    first.subscribe(JobClaimedEvent, on_first.append)
    second.subscribe(JobClaimedEvent, on_second.append)
    queue = _file_queue(tmp_path / "q", events=first)
    await queue.enqueue({"n": 1}, job_id="a")
    await queue.enqueue({"n": 2}, job_id="b")

    queue.bind_event_bus(second)
    claimed = await queue.claim(worker_id="w")
    assert claimed is not None
    assert [event.job_id for event in on_second] == [claimed.job_id]
    assert on_first == []

    queue.bind_event_bus(None)
    assert await queue.claim(worker_id="w") is not None
    assert len(on_second) == 1
    assert on_first == []


class _AgentWithoutLog(AbstractAgent):
    """An AbstractAgent built with no session log; the runner sets the job's."""

    def __init__(self) -> None:
        self.arun_calls = 0
        self.log_seen: Optional[SessionLog] = None

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert isinstance(user_input, str)
        self.arun_calls += 1
        self.log_seen = self.session_log
        if self.session_log is not None:
            await self.session_log.append([Commit("user", Message.user(user_input))])
        return "ok"


@pytest.mark.asyncio
async def test_run_one_opens_the_jobs_log_over_the_store_on_the_agent(tmp_path: Path):
    """The agent runs on a log opened on the store under the job id."""
    sessions = FileSessionStore(tmp_path / "sessions")
    queue = _file_queue(tmp_path / "q")
    await queue.enqueue({"goal": "g"}, job_id="j")
    agent = _AgentWithoutLog()
    finished = await _runner(queue, tmp_path, sessions=sessions).run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert agent.arun_calls == 1
    assert agent.log_seen is not None
    assert agent.log_seen.session_id == "j"
    assert agent.session_log is agent.log_seen
    stored = await sessions.read("j")
    assert [r.kind for r in stored if isinstance(r, Commit)] == ["user"]


@pytest.mark.asyncio
async def test_a_retried_job_runs_on_the_log_its_earlier_attempt_wrote(tmp_path: Path):
    sessions = FileSessionStore(tmp_path / "sessions")
    with _caps(base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q")
        runner = _runner(queue, tmp_path, sessions=sessions)
    await queue.enqueue({"goal": "g"}, job_id="j")
    crashed = await runner.run_one(_FakeAgent(crash_after_turns=0))
    assert crashed is not None
    assert crashed.status is JobStatus.PENDING
    assert crashed.attempt == 1

    agent = _AgentWithoutLog()
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 2
    assert finished.result == "ok"
    assert agent.log_seen is not None
    assert agent.log_seen.session_id == "j"
    stored = await sessions.read("j")
    assert [r.kind for r in stored if isinstance(r, Commit)] == ["user", "user"]


@pytest.mark.parametrize("sessions", [None, object(), "sessions", Path("sessions")])
def test_the_runner_refuses_a_sessions_that_is_not_a_session_store(tmp_path, sessions):
    queue = _file_queue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="AbstractSessionStore"):
        JobRunner(queue, worker_id="w", sessions=sessions)


@pytest.mark.parametrize("make", [MinimalJobStore, object, lambda: None])
def test_the_runner_refuses_a_queue_that_is_not_a_work_queue(tmp_path, make):
    """A job store is not a queue: the runner takes the WorkQueue driving it."""
    with pytest.raises(ConfigurationError, match="WorkQueue"):
        JobRunner(make(), worker_id="w", sessions=MinimalSessionStore())


@pytest.mark.asyncio
async def test_a_simple_agent_runs_a_job_from_a_queue_over_a_minimal_store():
    """JobRunner runs a real SimpleAgent on a scripted model, its answer completing the job."""
    bus = AgentEventBus()
    seen: list = []
    for kind in (JobClaimedEvent, JobCompletedEvent):
        bus.subscribe(kind, seen.append)
    queue = WorkQueue(MinimalJobStore())
    queue.bind_event_bus(bus)
    sessions = MinimalSessionStore()
    reply = json.dumps(
        {
            "thought": "I know it.",
            "action": {"tool_name": "final_answer", "tool_input": {"text": "42"}},
        }
    )
    model = ChatModel(ScriptedAdapter([reply]))
    tools = ToolRegistry()
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, tools),
        tool_executor=ToolExecutor(tools),
    )
    await queue.enqueue({"goal": "What is 6 * 7?"}, job_id="answer")

    finished = await asyncio.wait_for(
        JobRunner(queue, worker_id="w", sessions=sessions).run_one(agent),
        _PATIENCE_SECONDS,
    )

    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result == "42"
    assert finished.attempt == 1
    assert await queue.get("answer") == finished
    assert [type(e).__name__ for e in seen] == ["JobClaimedEvent", "JobCompletedEvent"]
    assert seen[1].result == "42"
    stored = await SessionLog.open(sessions, "answer")
    assert [m.text for m in TranscriptView(stored, agent.planner).messages][0] == (
        "What is 6 * 7?"
    )
    assert stored.turn.answered


class _StaleWriter(AbstractAgent):
    """An agent whose run is overtaken by another writer of the same session."""

    def __init__(self, sessions: FileSessionStore) -> None:
        self.sessions = sessions
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert isinstance(user_input, str) and self.session_log is not None
        other = await SessionLog.open(self.sessions, self.session_log.session_id)
        await other.append([Commit("user", Message.user("another worker's turn"))])
        await self.session_log.append([Commit("user", Message.user(user_input))])
        return "ok"


@pytest.mark.asyncio
async def test_a_position_conflict_completes_the_attempt_failed(tmp_path: Path):
    """A stale writer's PositionConflict is a typed failure: no retry, no special case."""
    bus = AgentEventBus()
    completed: list = []
    released: list = []
    bus.subscribe(JobCompletedEvent, completed.append)
    bus.subscribe(JobReleasedEvent, released.append)
    sessions = FileSessionStore(tmp_path / "sessions")
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q", events=bus)
        runner = _runner(queue, tmp_path, sessions=sessions)
    await queue.enqueue({"goal": "g"}, job_id="stale")
    finished = await runner.run_one(_StaleWriter(sessions))
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert "PositionConflict" in (finished.last_error or "")
    assert len(completed) == 1
    assert released == []
    assert await queue.claim(worker_id="late") is None
    stored = await sessions.read("stale")
    contents = [r.content for r in stored if isinstance(r, Commit)]
    assert [c.text if isinstance(c, Message) else c for c in contents] == [
        "another worker's turn"
    ]


class _ReleasesItsOwnJob(AbstractAgent):
    """An agent whose run ends the claim it runs under, as a lost lease would."""

    def __init__(self, queue: WorkQueue, job_id: str, worker_id: str) -> None:
        self.queue = queue
        self.job_id = job_id
        self.worker_id = worker_id
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        held = await self.queue.get(self.job_id)
        assert held is not None and held.lease_token is not None
        await self.queue.release(
            self.job_id,
            worker_id=self.worker_id,
            lease_token=held.lease_token,
            error="taken back",
        )
        return "ok"


@pytest.mark.asyncio
async def test_a_stale_lease_at_complete_returns_the_record_the_queue_holds(
    tmp_path: Path,
):
    """complete with a stale lease raises LeaseLostError; the record is read back."""
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q")
        runner = _runner(queue, tmp_path, worker_id="w")
    await queue.enqueue({"goal": "g"}, job_id="taken")
    finished = await runner.run_one(_ReleasesItsOwnJob(queue, "taken", "w"))
    assert finished is not None
    assert finished.status is JobStatus.PENDING
    assert finished.attempt == 1
    assert finished.result is None
    assert finished.last_error == "taken back"
    assert finished == await queue.get("taken")


class _OneAnswerPlanner(AbstractPlanner):
    """Answers every step with one final answer, counting the steps it planned."""

    model_needs = ModelNeeds()

    def __init__(self, text: str) -> None:
        self.text = text
        self.planned = 0

    async def aplan(
        self, messages, request, *, step, generation_options
    ) -> FinalAnswer:
        self.planned += 1
        return FinalAnswer(self.text)

    def render_step(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)

    def render_observation(
        self, tool_name: str, observation: str, call_id: str
    ) -> Message:
        return Message.user(observation_text(tool_name, observation))


class _DiesAfterItsTurn(AbstractAgent):
    """An agent that finishes its turn on the log and dies before the job completes."""

    def __init__(self) -> None:
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert isinstance(user_input, str) and self.session_log is not None
        await self.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user(user_input))]
        )
        await self.session_log.append([step_of("41"), Status(SessionStatus.COMPLETED)])
        raise RuntimeError("worker died before the job completed")


@pytest.mark.asyncio
async def test_a_retried_job_on_a_finished_log_plans_again(tmp_path: Path):
    """resume=True on a finished log reads the goal as a plain run does."""
    sessions = FileSessionStore(tmp_path / "sessions")
    with _caps(base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q")
        runner = _runner(queue, tmp_path, sessions=sessions)
    await queue.enqueue({"goal": "What is 6 * 7?"}, job_id="again")
    crashed = await runner.run_one(_DiesAfterItsTurn())
    assert crashed is not None
    assert crashed.status is JobStatus.PENDING
    assert crashed.attempt == 1
    opened = await SessionLog.open(sessions, "again")
    assert opened.turn.answered
    assert opened.status is SessionStatus.COMPLETED

    planner = _OneAnswerPlanner("42")
    agent = SimpleAgent(ChatModel(ScriptedAdapter([])), planner)
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 2
    assert finished.result == "42"
    assert planner.planned == 1
    assert agent.session_log.session_id == "again"
    assert [m.text for m in agent.transcript.messages] == [
        "What is 6 * 7?",
        "41",
        "What is 6 * 7?",
        "42",
    ]
    stored = await sessions.read("again")
    assert [r.status.value for r in stored if isinstance(r, Status)] == [
        "running",
        "completed",
        "running",
        "completed",
    ]


class _DiesMidTurn(AbstractAgent):
    """An agent that writes a user turn, a tool step and its observation, then dies."""

    def __init__(self) -> None:
        self.session_log = SessionLog()

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        assert isinstance(user_input, str) and self.session_log is not None
        await self.session_log.append(
            [Status(SessionStatus.RUNNING), Commit("user", Message.user(user_input))]
        )
        await self.session_log.append(
            [
                step_of("multiply", "c1", tool="calculator"),
                observation_of("c1", "6 * 7 = 42", tool="calculator"),
            ]
        )
        raise RuntimeError("worker died before its next step")


@pytest.mark.asyncio
async def test_a_retried_job_continues_the_turn_its_dead_worker_left(tmp_path: Path):
    """resume=True on a turn with no final answer continues it and plans once."""
    sessions = FileSessionStore(tmp_path / "sessions")
    with _caps(base_backoff_seconds=0.0):
        queue = _file_queue(tmp_path / "q")
        runner = _runner(queue, tmp_path, sessions=sessions)
    await queue.enqueue({"goal": "What is 6 * 7?"}, job_id="mid")
    crashed = await runner.run_one(_DiesMidTurn())
    assert crashed is not None
    assert crashed.status is JobStatus.PENDING
    opened = await SessionLog.open(sessions, "mid")
    assert not opened.turn.unfinished
    assert not opened.turn.answered

    planner = _OneAnswerPlanner("42")
    agent = SimpleAgent(ChatModel(ScriptedAdapter([])), planner)
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 2
    assert finished.result == "42"
    assert planner.planned == 1
    assert [m.text for m in agent.transcript.messages] == [
        "What is 6 * 7?",
        "multiply",
        observation_text("calculator", "6 * 7 = 42"),
        "42",
    ]
    stored = await sessions.read("mid")
    assert [r.kind for r in stored if isinstance(r, Commit)] == [
        "user",
        "step",
        "observation",
        "step",
    ]
