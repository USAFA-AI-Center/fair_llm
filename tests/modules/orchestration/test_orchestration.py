# <NOT_REVIEWED>
"""Orchestration queue and CheckpointWorkRunner tests."""

from __future__ import annotations

import asyncio
import inspect
import json
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Optional

import pytest

import fairlib.modules.orchestration.queue as queue_module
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
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.orchestration import AbstractWorkQueue
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore
from fairlib.core.types import JobStatus, SessionStatus
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue

# How long a test waits for a signal that proves progress (a second save, a
# renew, a finished run). It bounds only a failing run; a passing run returns
# as soon as the signal fires, so a loaded machine never turns a pass into a
# timeout.
_PATIENCE_SECONDS = 10.0


class _FakeAgent(AbstractAgent):
    """Minimal AbstractAgent stub for CheckpointWorkRunner.run_one tests."""

    def __init__(
        self,
        *,
        hold_seconds: float = 0.0,
        crash_after_turns: Optional[int] = None,
        fail_with: Optional[BaseException] = None,
        release_event: Optional[asyncio.Event] = None,
    ) -> None:
        self.memory = WorkingMemory(max_size=1000)
        self.session_log = self.memory.session_log
        self.hold_seconds = hold_seconds
        self.crash_after_turns = crash_after_turns
        self.fail_with = fail_with
        self.release_event = release_event
        self.ticks = 0
        self.cancelled = False
        self.arun_calls = 0
        self.started = threading.Event()
        self._checkpoints: list = []

    async def arun(self, goal: str, *, resume: bool = False) -> str:
        self.arun_calls += 1
        self.started.set()
        if self.fail_with is not None:
            raise self.fail_with
        if not resume:
            self.memory.add_message(Message.user(goal))
        turns_done = sum(1 for m in self.memory.history if m.role == "assistant")
        if self.crash_after_turns is not None and turns_done >= self.crash_after_turns:
            raise RuntimeError("worker crashed")
        try:
            if self.release_event is not None:
                await self.release_event.wait()
            deadline = time.time() + self.hold_seconds
            while time.time() < deadline:
                self.ticks += 1
                await asyncio.sleep(0.02)
            self.memory.add_message(Message.assistant("ok"))
            return "ok"
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _RenewSignalQueue(FileWorkQueue):
    def __init__(
        self,
        *args,
        renew_error: Optional[Exception] = None,
        raise_after: Optional[threading.Event] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.renew_error = renew_error
        self.raise_after = raise_after
        self.renewed = threading.Event()

    async def renew(self, job_id: str, *, worker_id: str, lease_token: str) -> None:
        self.renewed.set()
        if self.renew_error is not None:
            # The session save before arun fsyncs, which can outlast a short
            # lease; the error waits for the agent's turn to have begun.
            if self.raise_after is not None:
                await asyncio.to_thread(self.raise_after.wait, _PATIENCE_SECONDS)
            raise self.renew_error
        await super().renew(job_id, worker_id=worker_id, lease_token=lease_token)


class _RecordingSessionStore(JsonSessionStore):
    def __init__(self, root: Path):
        super().__init__(root)
        self.saved_metadata: list[dict] = []
        self.second_save = threading.Event()

    def save_agent(self, session_id, agent, *, metadata=None, status):
        self.saved_metadata.append(dict(metadata or {}))
        if len(self.saved_metadata) >= 2:
            self.second_save.set()
        return super().save_agent(session_id, agent, metadata=metadata, status=status)


def _caps(**values: float):
    """Set limits.orchestration fields for a block.

    A queue or runner built inside the block keeps those caps after it ends.
    """
    return settings_overlay(
        {f"limits.orchestration.{name}": value for name, value in values.items()}
    )


def _runner(queue, tmp_path, **kwargs):
    sessions = kwargs.pop("sessions", None) or JsonSessionStore(tmp_path / "sessions")
    return CheckpointWorkRunner(
        queue,
        worker_id=kwargs.pop("worker_id", "w"),
        sessions=sessions,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_file_queue_atomic_claim_across_instances(tmp_path: Path):
    """Two FileWorkQueue instances (two processes' stand-in) share one root."""
    root = tmp_path / "q"
    q1 = FileWorkQueue(root)
    await q1.enqueue({"task": "a"}, job_id="a")
    await q1.enqueue({"task": "b"}, job_id="b")
    claimed: list[str] = []

    def worker(name: str) -> None:
        queue = FileWorkQueue(root)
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
    assert await FileWorkQueue(root).claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_file_queue_rejects_unsafe_job_id(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError):
        await queue.enqueue({"n": 1}, job_id="../escape")
    with pytest.raises(ConfigurationError):
        await queue.enqueue({"n": 1}, job_id="has spaces")


@pytest.mark.asyncio
async def test_file_queue_complete_and_list(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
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
    assert (await queue.get("one")).status is JobStatus.SUCCEEDED
    assert len(await queue.list_jobs(status=JobStatus.SUCCEEDED)) == 1


@pytest.mark.asyncio
async def test_file_queue_orphan_pending_prefers_done(tmp_path: Path):
    """get/list prefer done over orphan pending; complete clears pending."""
    import json

    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"x": 1}, job_id="job1")
    claimed = await queue.claim(worker_id="w1")
    assert claimed is not None
    pending = tmp_path / "q" / "pending" / "job1.json"
    claimed_json = tmp_path / "q" / "claimed" / "job1.json"
    pending.write_text(claimed_json.read_text(encoding="utf-8"), encoding="utf-8")
    data = json.loads(pending.read_text(encoding="utf-8"))
    data["status"] = "pending"
    data["attempt"] = 0
    pending.write_text(json.dumps(data), encoding="utf-8")
    assert (await queue.get("job1")).status is JobStatus.CLAIMED
    await queue.complete(
        "job1",
        succeeded=True,
        worker_id="w1",
        lease_token=claimed.lease_token,
    )
    assert not pending.is_file()
    assert (await queue.get("job1")).status is JobStatus.SUCCEEDED
    assert await queue.claim(worker_id="w2") is None


@pytest.mark.asyncio
async def test_file_queue_renew_prevents_lease_reclaim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """renew extends lease so a live worker is not reclaimed."""
    now = 100.0
    monkeypatch.setattr(queue_module.time, "time", lambda: now)
    with _caps(claim_lease_seconds=0.2):
        queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"y": 2}, job_id="job2")
    claimed = await queue.claim(worker_id="a")
    assert claimed is not None
    now = 100.15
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
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match=r"at \$\.x, which is not JSON data"):
        await queue.enqueue({"x": object()}, job_id="bad")


@pytest.mark.asyncio
async def test_file_queue_rejects_non_str_payload_keys(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="keys must be strings"):
        await queue.enqueue({1: "a"}, job_id="k1")  # type: ignore[dict-item]


@pytest.mark.asyncio
async def test_file_queue_max_attempts_dead_letters(tmp_path: Path):
    """expired claims beyond max_attempts land in done as FAILED."""
    bus = AgentEventBus()
    dead = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    with _caps(claim_lease_seconds=0.05, max_attempts=1):
        queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"z": 3}, job_id="job3")
    first = await queue.claim(worker_id="a")
    assert first is not None
    assert first.attempt == 1
    await asyncio.sleep(0.08)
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
        queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "x"}, job_id="loop")
    for _ in range(2):
        job = await queue.claim(worker_id="w")
        assert job is not None
        released = await queue.release(
            job.job_id,
            worker_id="w",
            lease_token=job.lease_token or "",
            error="worker crashed",
        )
    assert released.status is JobStatus.FAILED
    assert len(dead) == 1
    assert event_order[-2:] == ["released", "dead-letter"]
    assert await queue.claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_file_queue_confirm_and_complete_reject_stale_token(tmp_path: Path):
    with _caps(claim_lease_seconds=0.05, max_attempts=0):
        queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"g": 1}, job_id="job")
    first = await queue.claim(worker_id="old")
    assert first is not None
    await asyncio.sleep(0.08)
    second = await queue.claim(worker_id="new")
    assert second is not None
    assert second.lease_token != first.lease_token
    with pytest.raises(LeaseLostError):
        await queue.confirm_claim(
            "job", worker_id="old", lease_token=first.lease_token or ""
        )
    with pytest.raises(LeaseLostError):
        await queue.complete(
            "job",
            succeeded=True,
            worker_id="old",
            lease_token=first.lease_token or "",
        )
    with pytest.raises(LeaseLostError):
        await queue.renew("job", worker_id="old", lease_token=first.lease_token or "")
    await queue.confirm_claim(
        "job", worker_id="new", lease_token=second.lease_token or ""
    )


@pytest.mark.asyncio
async def test_file_queue_rejects_reenqueue_of_done_id(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"version": 1}, job_id="same")
    first = await queue.claim(worker_id="w")
    assert first is not None
    await queue.complete(
        "same",
        succeeded=True,
        worker_id="w",
        lease_token=first.lease_token or "",
    )
    with pytest.raises(DuplicateJobError, match="already exists"):
        await queue.enqueue({"version": 2}, job_id="same")
    assert (await queue.get("same")).payload["version"] == 1


@pytest.mark.asyncio
async def test_file_queue_corrupt_pending_quarantined(tmp_path: Path):
    bus = AgentEventBus()
    quarantined = []
    bus.subscribe(JobQuarantinedEvent, quarantined.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"ok": True}, job_id="good")
    bad = tmp_path / "q" / "pending" / "aaa.json"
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
async def test_file_queue_emits_claim_and_reclaim_events(tmp_path: Path):
    bus = AgentEventBus()
    claimed_events = []
    reclaimed_events = []
    bus.subscribe(JobClaimedEvent, claimed_events.append)
    bus.subscribe(JobReclaimedEvent, reclaimed_events.append)
    with _caps(claim_lease_seconds=0.05, max_attempts=0):
        queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"t": 1}, job_id="e1")
    job = await queue.claim(worker_id="a")
    assert job is not None
    assert len(claimed_events) == 1
    assert "lease_token" not in JobClaimedEvent.__dataclass_fields__
    await asyncio.sleep(0.08)
    again = await queue.claim(worker_id="b")
    assert again is not None
    assert len(reclaimed_events) == 1


def test_file_queue_dirs_are_private(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    del queue
    for name in ("pending", "claimed", "done", "corrupt"):
        mode = (tmp_path / "q" / name).stat().st_mode & 0o777
        assert mode == 0o700


def test_file_queue_fails_when_private_permissions_cannot_be_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def fail_chmod(path, mode):
        raise OSError("chmod unavailable")

    monkeypatch.setattr("fairlib.modules.orchestration.queue.os.chmod", fail_chmod)
    with pytest.raises(OSError, match="chmod unavailable"):
        FileWorkQueue(tmp_path / "q")


def _mp_renewing_worker(root: str, job_id: str, worker_id: str, hold_s: float) -> None:
    with _caps(claim_lease_seconds=2.0, max_attempts=0):
        queue = FileWorkQueue(root)
    asyncio.run(_hold_and_complete(queue, job_id, worker_id, hold_s))


async def _hold_and_complete(
    queue: FileWorkQueue, job_id: str, worker_id: str, hold_s: float
) -> None:
    job = await queue.claim(worker_id=worker_id)
    if job is None or job.job_id != job_id:
        return
    token = job.lease_token or ""
    deadline = time.time() + hold_s
    while time.time() < deadline:
        await queue.renew(job_id, worker_id=worker_id, lease_token=token)
        await asyncio.sleep(0.05)
    await queue.complete(job_id, succeeded=True, worker_id=worker_id, lease_token=token)


@pytest.mark.asyncio
async def test_file_queue_multiprocess_renew_excludes_second_worker(tmp_path: Path):
    root = str(tmp_path / "q")
    with _caps(claim_lease_seconds=2.0, max_attempts=0):
        queue = FileWorkQueue(root)
    await queue.enqueue({"work": True}, job_id="solo")
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=_mp_renewing_worker, args=(root, "solo", "keeper", 1.0))
    p.start()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        got = await queue.get("solo")
        if (
            got is not None
            and got.status is JobStatus.CLAIMED
            and got.worker_id == "keeper"
        ):
            break
        await asyncio.sleep(0.05)
    else:
        p.join(timeout=1)
        pytest.fail("keeper never claimed the job")
    with _caps(claim_lease_seconds=2.0, max_attempts=0):
        intruder = FileWorkQueue(root)
    probe_deadline = time.time() + 0.8
    while time.time() < probe_deadline:
        assert await intruder.claim(worker_id="intruder") is None
        await asyncio.sleep(0.05)
    p.join(timeout=10)
    assert p.exitcode == 0
    done = await queue.get("solo")
    assert done is not None
    assert done.status is JobStatus.SUCCEEDED
    assert done.worker_id == "keeper"


@pytest.mark.asyncio
async def test_run_one_typed_fairlib_error_completes_failed(tmp_path: Path):
    """FairlibError from arun completes failed without release retry."""
    bus = AgentEventBus()
    completed = []
    released = []
    bus.subscribe(JobCompletedEvent, completed.append)
    bus.subscribe(JobReleasedEvent, released.append)
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = FileWorkQueue(tmp_path / "q", events=bus)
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
    sessions = JsonSessionStore(tmp_path / "sessions")
    with _caps(claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0):
        queue = FileWorkQueue(tmp_path / "q", events=bus)
        runner1 = CheckpointWorkRunner(queue, worker_id="w1", sessions=sessions)
        runner2 = CheckpointWorkRunner(queue, worker_id="w2", sessions=sessions)
    await queue.enqueue({"goal": "do work"}, job_id="resume")
    agent1 = _FakeAgent(crash_after_turns=0)
    # First call: user message appended, then crash (0 assistant turns yet).
    # crash_after_turns=0 means crash immediately after checking turns_done>=0.
    released = await runner1.run_one(agent1)
    assert released is not None
    assert released.status is JobStatus.PENDING
    assert len(restarts) == 1
    assert sessions.exists("resume")
    stored = sessions.load("resume")
    assert any(m.role == "user" for m in stored.messages)

    agent2 = _FakeAgent()
    finished = await runner2.run_one(agent2)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert any(m.role == "user" for m in agent2.memory.history)
    assert any(m.text == "ok" for m in agent2.memory.history)


@pytest.mark.asyncio
async def test_run_one_resume_uses_the_agent_contract(tmp_path: Path):
    class ResumeIgnoringAgent(AbstractAgent):
        def __init__(self):
            self.memory = WorkingMemory(max_size=1000)
            self.session_log = self.memory.session_log
            self.resume_seen = False

        async def arun(self, user_input, *, resume: bool = False):
            self.resume_seen = resume
            self.memory.add_message(Message.assistant("done"))
            return "done"

    sessions = JsonSessionStore(tmp_path / "sessions")
    stored_agent = ResumeIgnoringAgent()
    stored_agent.memory.add_message(Message.user("prior"))
    sessions.save_agent(
        "resume-contract",
        stored_agent,
        metadata={"job_id": "resume-contract", "attempt": 1},
        status=SessionStatus.INTERRUPTED,
    )
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "continue"}, job_id="resume-contract")
    agent = ResumeIgnoringAgent()

    finished = await _runner(queue, tmp_path, sessions=sessions).run_one(agent)

    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert agent.resume_seen is True


@pytest.mark.asyncio
async def test_periodic_session_save_preserves_attempt_metadata(tmp_path: Path):
    sessions = _RecordingSessionStore(tmp_path / "sessions")
    with _caps(claim_lease_seconds=0.1):
        queue = _RenewSignalQueue(tmp_path / "q")
        runner = _runner(queue, tmp_path, sessions=sessions)
    await queue.enqueue({"goal": "wait"}, job_id="metadata")
    release_agent = asyncio.Event()
    run_task = asyncio.create_task(
        runner.run_one(_FakeAgent(release_event=release_agent))
    )

    saved_twice = await asyncio.to_thread(sessions.second_save.wait, _PATIENCE_SECONDS)
    assert saved_twice is True
    release_agent.set()
    finished = await asyncio.wait_for(run_task, timeout=_PATIENCE_SECONDS)

    assert finished is not None
    assert all(item["attempt"] == 1 for item in sessions.saved_metadata)


@pytest.mark.asyncio
async def test_run_one_cancels_arun_on_mid_work_lease_loss(tmp_path: Path):
    """renew LeaseLostError deterministically cancels agent.arun."""
    agent = _FakeAgent(hold_seconds=_PATIENCE_SECONDS * 2)
    with _caps(claim_lease_seconds=0.1, max_attempts=0, base_backoff_seconds=0.0):
        queue = _RenewSignalQueue(
            tmp_path / "q",
            renew_error=LeaseLostError("lease stolen", job_id="lease"),
            raise_after=agent.started,
        )
        runner = _runner(queue, tmp_path, worker_id="keeper")
    await queue.enqueue({"goal": "long"}, job_id="lease")
    result = await asyncio.wait_for(runner.run_one(agent), timeout=_PATIENCE_SECONDS)

    assert queue.renewed.is_set()
    assert agent.cancelled is True
    assert result is None or result.status is not JobStatus.SUCCEEDED
    final = await queue.get("lease")
    assert final is not None
    assert final.status is JobStatus.CLAIMED


@pytest.mark.asyncio
async def test_run_one_cancels_arun_when_renew_cannot_reach_queue(tmp_path: Path):
    agent = _FakeAgent(hold_seconds=_PATIENCE_SECONDS * 2)
    with _caps(claim_lease_seconds=0.1, max_attempts=0, base_backoff_seconds=0.0):
        queue = _RenewSignalQueue(
            tmp_path / "q",
            renew_error=WorkQueueBusyError("renew unavailable"),
            raise_after=agent.started,
        )
        runner = _runner(queue, tmp_path)
    await queue.enqueue({"goal": "long"}, job_id="busy")

    result = await asyncio.wait_for(runner.run_one(agent), timeout=_PATIENCE_SECONDS)

    assert queue.renewed.is_set()
    assert agent.cancelled is True
    assert result is None or result.status is not JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_run_one_renews_during_restart_backoff(tmp_path: Path):
    with _caps(
        claim_lease_seconds=0.1,
        max_attempts=0,
        base_backoff_seconds=0.25,
        max_backoff_seconds=0.25,
    ):
        queue = _RenewSignalQueue(tmp_path / "q")
        runner = _runner(queue, tmp_path, worker_id="second")
    await queue.enqueue({"goal": "retry"}, job_id="backoff")
    first = await queue.claim(worker_id="first")
    assert first is not None
    await queue.release(
        first.job_id,
        worker_id="first",
        lease_token=first.lease_token or "",
        error="crash",
    )
    release_agent = asyncio.Event()
    agent = _FakeAgent(release_event=release_agent)
    run_task = asyncio.create_task(runner.run_one(agent))

    renewed = await asyncio.to_thread(queue.renewed.wait, _PATIENCE_SECONDS)
    assert renewed is True
    assert agent.arun_calls == 0
    release_agent.set()
    finished = await asyncio.wait_for(run_task, timeout=_PATIENCE_SECONDS)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_file_queue_complete_records_the_result_and_round_trips(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "sum"}, job_id="sum")
    job = await queue.claim(worker_id="w1")
    assert job is not None and job.result is None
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
    assert (await FileWorkQueue(tmp_path / "q").get("sum")).result == "The sum is 15."


@pytest.mark.asyncio
async def test_file_queue_failed_completion_refuses_a_result(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="x")
    job = await queue.claim(worker_id="w1")
    with pytest.raises(ConfigurationError, match="result"):
        await queue.complete(
            job.job_id,
            succeeded=False,
            error="boom",
            result="partial",
            worker_id="w1",
            lease_token=job.lease_token,
        )
    assert (await queue.get("x")).status is JobStatus.CLAIMED


@pytest.mark.asyncio
async def test_file_queue_reads_a_record_written_without_a_result(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="old")
    path = tmp_path / "q" / "pending" / "old.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("result", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert (await queue.get("old")).result is None


@pytest.mark.asyncio
async def test_run_one_records_the_answer_on_the_job(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "do work"}, job_id="answer")
    finished = await _runner(queue, tmp_path).run_one(_FakeAgent())
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result == "ok"
    assert (await queue.get("answer")).result == "ok"
    assert [event.result for event in completed] == ["ok"]


@pytest.mark.asyncio
async def test_run_one_failure_carries_no_result(tmp_path: Path):
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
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

    async def arun(self, goal: str, *, resume: bool = False):  # type: ignore[override]
        self.arun_calls += 1
        return self.value


@pytest.mark.asyncio
async def test_run_one_carries_a_none_answer_as_no_result(tmp_path: Path):
    """An arun that returns None succeeds with no result, never the text None."""
    bus = AgentEventBus()
    completed = []
    bus.subscribe(JobCompletedEvent, completed.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
    await queue.enqueue({"goal": "do work"}, job_id="none")
    finished = await _runner(queue, tmp_path).run_one(_ReturningAgent(None))
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result is None
    assert (await queue.get("none")).result is None
    assert [event.result for event in completed] == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [{"answer": 15}, 15, ["ok"]])
async def test_run_one_fails_an_answer_that_is_not_text(tmp_path: Path, value):
    """A non-text answer completes the job failed naming its type, not as a repr."""
    queue = FileWorkQueue(tmp_path / "q")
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
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "x"}, job_id="x")
    job = await queue.claim(worker_id="w1")
    with pytest.raises(ConfigurationError, match="not text"):
        await queue.complete(
            job.job_id,
            succeeded=True,
            result=value,
            worker_id="w1",
            lease_token=job.lease_token,
        )
    assert (await queue.get("x")).status is JobStatus.CLAIMED


class _FailingCompletedSaveStore(JsonSessionStore):
    """A session store whose save of the COMPLETED session raises once."""

    def __init__(self, root: Path, error: BaseException):
        super().__init__(root)
        self.error = error
        self.completed_saves = 0

    def save_agent(self, session_id, agent, *, metadata=None, status=None):
        if status is SessionStatus.COMPLETED:
            self.completed_saves += 1
            if self.completed_saves == 1:
                raise self.error
        return super().save_agent(session_id, agent, metadata=metadata, status=status)


async def _run_with_failing_completed_save(tmp_path: Path, error: BaseException):
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "do work"}, job_id="saved-late")
    store = _FailingCompletedSaveStore(tmp_path / "sessions", error)
    agent = _FakeAgent()
    finished = await _runner(queue, tmp_path, sessions=store).run_one(agent)
    return queue, agent, finished


@pytest.mark.asyncio
async def test_a_failed_completed_save_keeps_the_answer_and_completes_succeeded(
    tmp_path: Path,
):
    queue, agent, finished = await _run_with_failing_completed_save(
        tmp_path, OSError("disk full")
    )
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result == "ok"
    assert agent.arun_calls == 1
    # The finished job is never claimed again, so the work does not re-run.
    assert await queue.claim(worker_id="w2") is None


@pytest.mark.asyncio
async def test_a_typed_completed_save_failure_takes_the_same_path(tmp_path: Path):
    queue, agent, finished = await _run_with_failing_completed_save(
        tmp_path, ConfigurationError("metadata holds NaN")
    )
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.result == "ok"
    assert agent.arun_calls == 1
    assert await queue.claim(worker_id="w2") is None


@pytest.mark.asyncio
async def test_a_failed_completed_save_is_logged_and_recorded_on_the_job(
    tmp_path: Path, caplog
):
    import logging

    with caplog.at_level(logging.ERROR, logger="fairlib.modules.orchestration"):
        queue, agent, finished = await _run_with_failing_completed_save(
            tmp_path, OSError("disk full")
        )
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert "disk full" in (finished.last_error or "")
    assert "disk full" in ((await queue.get("saved-late")).last_error or "")
    assert any("saved-late" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("cls", [FileWorkQueue, CheckpointWorkRunner])
def test_the_queue_and_the_runner_take_no_limits_keyword(cls):
    """Orchestration caps are configured one way: through settings."""
    import inspect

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
        queue = FileWorkQueue(tmp_path / "q", events=bus)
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
    queue = FileWorkQueue(tmp_path / "q")
    with _caps(claim_lease_seconds=8.0):
        runner = _runner(queue, tmp_path)
    assert runner._renew_interval == 4.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("claim_lease_seconds", 0),
        ("claim_lease_seconds", -1),
        ("max_attempts", -1),
        ("base_backoff_seconds", -0.5),
        ("max_backoff_seconds", -1),
    ],
)
def test_the_settings_schema_refuses_an_out_of_range_cap(field, value):
    with pytest.raises(ConfigurationError):
        with _caps(**{field: value}):
            pass


@pytest.mark.parametrize(
    "attempt, expected",
    [(0, 0.0), (1, 0.5), (2, 1.0), (3, 2.0), (10, 3.0), (60, 3.0)],
)
def test_backoff_doubles_per_attempt_up_to_the_cap(attempt, expected):
    from fairlib.core.config_schemas import OrchestrationSettings
    from fairlib.modules.orchestration.limits import backoff_for_attempt

    limits = OrchestrationSettings(base_backoff_seconds=0.5, max_backoff_seconds=3.0)
    assert backoff_for_attempt(limits, attempt) == expected


def test_backoff_is_zero_when_either_backoff_setting_is_zero():
    from fairlib.core.config_schemas import OrchestrationSettings
    from fairlib.modules.orchestration.limits import backoff_for_attempt

    for limits in (
        OrchestrationSettings(base_backoff_seconds=0.0),
        OrchestrationSettings(max_backoff_seconds=0.0),
    ):
        assert backoff_for_attempt(limits, 3) == 0.0


class _QueueWithoutBind(AbstractWorkQueue):
    """Every queue member but bind_event_bus."""

    async def enqueue(self, payload, *, job_id=None):
        raise NotImplementedError

    async def claim(self, *, worker_id):
        return None

    async def confirm_claim(self, job_id, *, worker_id, lease_token):
        return None

    async def renew(self, job_id, *, worker_id, lease_token):
        return None

    async def complete(
        self, job_id, *, succeeded, error=None, worker_id, lease_token, result=None
    ):
        raise NotImplementedError

    async def release(self, job_id, *, worker_id, lease_token, error=None):
        raise NotImplementedError

    async def park(self, job_id, *, worker_id, lease_token, requests):
        raise NotImplementedError

    async def resume(self, job_id, responses):
        raise NotImplementedError

    async def get(self, job_id):
        return None

    async def list_jobs(self, *, status=None):
        return []


def test_a_queue_that_does_not_bind_a_bus_cannot_be_built():
    with pytest.raises(TypeError, match="bind_event_bus"):
        _QueueWithoutBind()


@pytest.mark.parametrize(
    "member",
    [
        "enqueue",
        "claim",
        "confirm_claim",
        "renew",
        "complete",
        "release",
        "park",
        "resume",
        "get",
        "list_jobs",
    ],
)
def test_every_queue_member_is_a_coroutine(member: str):
    assert inspect.iscoroutinefunction(getattr(AbstractWorkQueue, member))
    assert inspect.iscoroutinefunction(getattr(FileWorkQueue, member))


@pytest.mark.asyncio
async def test_bind_event_bus_replaces_the_bus_and_none_detaches_it(tmp_path: Path):
    first, second = AgentEventBus(), AgentEventBus()
    on_first: list[JobClaimedEvent] = []
    on_second: list[JobClaimedEvent] = []
    first.subscribe(JobClaimedEvent, on_first.append)
    second.subscribe(JobClaimedEvent, on_second.append)
    queue = FileWorkQueue(tmp_path / "q", events=first)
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
    """An AbstractAgent that keeps no session log."""

    def __init__(self) -> None:
        self.arun_calls = 0

    async def arun(self, goal: str, *, resume: bool = False) -> str:
        self.arun_calls += 1
        return "ok"


@pytest.mark.asyncio
async def test_run_one_refuses_an_agent_without_a_session_log_before_it_claims(
    tmp_path: Path,
):
    queue = FileWorkQueue(tmp_path / "q")
    await queue.enqueue({"goal": "g"}, job_id="j")
    agent = _AgentWithoutLog()
    with pytest.raises(ConfigurationError, match="session_log"):
        await _runner(queue, tmp_path).run_one(agent)
    job = await queue.get("j")
    assert job is not None
    assert job.status is JobStatus.PENDING
    assert job.attempt == 0
    assert agent.arun_calls == 0
    assert not JsonSessionStore(tmp_path / "sessions").exists("j")


@pytest.mark.asyncio
async def test_a_retried_job_is_not_claimed_for_an_agent_without_a_session_log(
    tmp_path: Path,
):
    """The retry waits for an agent that can keep its run; one that can runs it."""
    with _caps(base_backoff_seconds=0.0):
        queue = FileWorkQueue(tmp_path / "q")
        runner = _runner(queue, tmp_path)
    await queue.enqueue({"goal": "g"}, job_id="j")
    crashed = await runner.run_one(_FakeAgent(fail_with=RuntimeError("crash")))
    assert crashed is not None
    assert crashed.status is JobStatus.PENDING
    assert crashed.attempt == 1

    with pytest.raises(ConfigurationError, match="session_log"):
        await runner.run_one(_AgentWithoutLog())
    pending = await queue.get("j")
    assert pending is not None
    assert pending.status is JobStatus.PENDING
    assert pending.attempt == 1

    finished = await runner.run_one(_FakeAgent())
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert finished.attempt == 2
    assert finished.result == "ok"
