"""Orchestration queue and CheckpointWorkRunner tests."""

from __future__ import annotations

import asyncio
import multiprocessing
import time
from pathlib import Path
from typing import Optional

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    ConfigurationError,
    DuplicateJobError,
    InvalidAgentInputError,
    LeaseLostError,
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
from fairlib.core.interfaces.orchestration import JobStatus, OrchestrationLimits
from fairlib.core.message import Message
from fairlib.core.session import JsonSessionStore
from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue


class _Mem:
    def __init__(self) -> None:
        self.history: list[Message] = []


class _FakeAgent(BaseAgent):
    """Minimal BaseAgent stub for CheckpointWorkRunner.run_one tests."""

    def __init__(
        self,
        *,
        hold_seconds: float = 0.0,
        crash_after_turns: Optional[int] = None,
        fail_with: Optional[BaseException] = None,
    ) -> None:
        self.memory = _Mem()
        self.hold_seconds = hold_seconds
        self.crash_after_turns = crash_after_turns
        self.fail_with = fail_with
        self.ticks = 0
        self.cancelled = False
        self.arun_calls = 0
        self._checkpoints: list = []

    async def arun(self, goal: str, *, resume: bool = False) -> str:
        self.arun_calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        if not resume:
            self.memory.history.append(Message(role="user", content=goal))
        turns_done = sum(1 for m in self.memory.history if m.role == "assistant")
        if self.crash_after_turns is not None and turns_done >= self.crash_after_turns:
            raise RuntimeError("worker crashed")
        try:
            deadline = time.time() + self.hold_seconds
            while time.time() < deadline:
                self.ticks += 1
                await asyncio.sleep(0.02)
            self.memory.history.append(Message(role="assistant", content="ok"))
            return "ok"
        except asyncio.CancelledError:
            self.cancelled = True
            raise


def _runner(queue, tmp_path, **kwargs):
    sessions = kwargs.pop("sessions", None) or JsonSessionStore(tmp_path / "sessions")
    return CheckpointWorkRunner(
        queue,
        worker_id=kwargs.pop("worker_id", "w"),
        sessions=sessions,
        **kwargs,
    )


def test_file_queue_atomic_claim_across_instances(tmp_path: Path):
    """Two FileWorkQueue instances (two processes' stand-in) share one root."""
    root = tmp_path / "q"
    q1 = FileWorkQueue(root, limits=OrchestrationLimits(max_attempts=0))
    q1.enqueue({"task": "a"}, job_id="a")
    q1.enqueue({"task": "b"}, job_id="b")
    claimed: list[str] = []

    def worker(name: str) -> None:
        queue = FileWorkQueue(root, limits=OrchestrationLimits(max_attempts=0))
        job = queue.claim(worker_id=name)
        if job is not None:
            claimed.append(job.job_id)

    import threading

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == ["a", "b"]
    assert FileWorkQueue(root).claim(worker_id="late") is None


def test_file_queue_rejects_unsafe_job_id(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError):
        queue.enqueue({"n": 1}, job_id="../escape")
    with pytest.raises(ConfigurationError):
        queue.enqueue({"n": 1}, job_id="has spaces")


def test_file_queue_complete_and_list(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"n": 1}, job_id="one")
    job = queue.claim(worker_id="w1")
    assert job is not None
    assert job.status is JobStatus.CLAIMED
    assert job.lease_token
    done = queue.complete(
        job.job_id,
        succeeded=True,
        worker_id="w1",
        lease_token=job.lease_token,
    )
    assert done.status is JobStatus.SUCCEEDED
    assert queue.get("one").status is JobStatus.SUCCEEDED
    assert len(queue.list_jobs(status=JobStatus.SUCCEEDED)) == 1


def test_file_queue_orphan_pending_prefers_done(tmp_path: Path):
    """get/list prefer done over orphan pending; complete clears pending."""
    import json

    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"x": 1}, job_id="job1")
    claimed = queue.claim(worker_id="w1")
    assert claimed is not None
    pending = tmp_path / "q" / "pending" / "job1.json"
    claimed_json = tmp_path / "q" / "claimed" / "job1.json"
    pending.write_text(claimed_json.read_text(encoding="utf-8"), encoding="utf-8")
    data = json.loads(pending.read_text(encoding="utf-8"))
    data["status"] = "pending"
    data["attempt"] = 0
    pending.write_text(json.dumps(data), encoding="utf-8")
    assert queue.get("job1").status is JobStatus.CLAIMED
    queue.complete(
        "job1",
        succeeded=True,
        worker_id="w1",
        lease_token=claimed.lease_token,
    )
    assert not pending.is_file()
    assert queue.get("job1").status is JobStatus.SUCCEEDED
    assert queue.claim(worker_id="w2") is None


def test_file_queue_renew_prevents_lease_reclaim(tmp_path: Path):
    """renew extends lease so a live worker is not reclaimed."""
    queue = FileWorkQueue(
        tmp_path / "q", limits=OrchestrationLimits(claim_lease_seconds=0.2)
    )
    queue.enqueue({"y": 2}, job_id="job2")
    claimed = queue.claim(worker_id="a")
    assert claimed is not None
    deadline = time.time() + 0.45
    while time.time() < deadline:
        queue.renew("job2", worker_id="a", lease_token=claimed.lease_token)
        time.sleep(0.05)
    assert queue.claim(worker_id="b") is None
    done = queue.complete(
        "job2",
        succeeded=True,
        worker_id="a",
        lease_token=claimed.lease_token,
    )
    assert done.status is JobStatus.SUCCEEDED


def test_file_queue_rejects_non_json_payload(tmp_path: Path):
    """non-JSON-serializable enqueue raises ConfigurationError."""
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="JSON-serializable"):
        queue.enqueue({"x": object()}, job_id="bad")


def test_file_queue_rejects_non_str_payload_keys(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="keys must be strings"):
        queue.enqueue({1: "a"}, job_id="k1")  # type: ignore[dict-item]


def test_file_queue_max_attempts_dead_letters(tmp_path: Path):
    """expired claims beyond max_attempts land in done as FAILED."""
    bus = AgentEventBus()
    dead = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    queue = FileWorkQueue(
        tmp_path / "q",
        events=bus,
        limits=OrchestrationLimits(claim_lease_seconds=0.05, max_attempts=1),
    )
    queue.enqueue({"z": 3}, job_id="job3")
    first = queue.claim(worker_id="a")
    assert first is not None
    assert first.attempt == 1
    time.sleep(0.08)
    assert queue.claim(worker_id="b") is None
    got = queue.get("job3")
    assert got is not None
    assert got.status is JobStatus.FAILED
    assert len(dead) == 1


def test_file_queue_release_respects_max_attempts(tmp_path: Path):
    """release dead-letters when max_attempts is spent (B-6)."""
    bus = AgentEventBus()
    dead = []
    restarts = []
    bus.subscribe(JobDeadLetterEvent, dead.append)
    bus.subscribe(JobRestartEvent, restarts.append)
    queue = FileWorkQueue(
        tmp_path / "q",
        events=bus,
        limits=OrchestrationLimits(
            claim_lease_seconds=30.0, max_attempts=2, base_backoff_seconds=0.0
        ),
    )
    queue.enqueue({"goal": "x"}, job_id="loop")
    for _ in range(2):
        job = queue.claim(worker_id="w")
        assert job is not None
        released = queue.release(
            job.job_id,
            worker_id="w",
            lease_token=job.lease_token or "",
            error="worker crashed",
        )
    assert released.status is JobStatus.FAILED
    assert len(dead) == 1
    assert queue.claim(worker_id="late") is None


def test_file_queue_confirm_and_complete_reject_stale_token(tmp_path: Path):
    queue = FileWorkQueue(
        tmp_path / "q",
        limits=OrchestrationLimits(claim_lease_seconds=0.05, max_attempts=0),
    )
    queue.enqueue({"g": 1}, job_id="job")
    first = queue.claim(worker_id="old")
    assert first is not None
    time.sleep(0.08)
    second = queue.claim(worker_id="new")
    assert second is not None
    assert second.lease_token != first.lease_token
    with pytest.raises(LeaseLostError):
        queue.confirm_claim("job", worker_id="old", lease_token=first.lease_token or "")
    with pytest.raises(LeaseLostError):
        queue.complete(
            "job",
            succeeded=True,
            worker_id="old",
            lease_token=first.lease_token or "",
        )
    with pytest.raises(LeaseLostError):
        queue.renew("job", worker_id="old", lease_token=first.lease_token or "")
    queue.confirm_claim("job", worker_id="new", lease_token=second.lease_token or "")


def test_file_queue_rejects_reenqueue_of_done_id(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"version": 1}, job_id="same")
    first = queue.claim(worker_id="w")
    assert first is not None
    queue.complete(
        "same",
        succeeded=True,
        worker_id="w",
        lease_token=first.lease_token or "",
    )
    with pytest.raises(DuplicateJobError, match="already exists"):
        queue.enqueue({"version": 2}, job_id="same")
    assert queue.get("same").payload["version"] == 1


def test_file_queue_corrupt_pending_quarantined(tmp_path: Path):
    bus = AgentEventBus()
    quarantined = []
    bus.subscribe(JobQuarantinedEvent, quarantined.append)
    queue = FileWorkQueue(tmp_path / "q", events=bus)
    queue.enqueue({"ok": True}, job_id="good")
    bad = tmp_path / "q" / "pending" / "aaa.json"
    bad.write_text("", encoding="utf-8")
    claimed = queue.claim(worker_id="w")
    assert claimed is not None
    assert claimed.job_id == "good"
    corrupt_files = list((tmp_path / "q" / "corrupt").glob("aaa.*.json"))
    assert corrupt_files
    assert len(quarantined) == 1


def test_file_queue_emits_claim_and_reclaim_events(tmp_path: Path):
    bus = AgentEventBus()
    claimed_events = []
    reclaimed_events = []
    bus.subscribe(JobClaimedEvent, claimed_events.append)
    bus.subscribe(JobReclaimedEvent, reclaimed_events.append)
    queue = FileWorkQueue(
        tmp_path / "q",
        events=bus,
        limits=OrchestrationLimits(claim_lease_seconds=0.05, max_attempts=0),
    )
    queue.enqueue({"t": 1}, job_id="e1")
    job = queue.claim(worker_id="a")
    assert job is not None
    assert len(claimed_events) == 1
    assert "lease_token" not in JobClaimedEvent.__dataclass_fields__
    time.sleep(0.08)
    again = queue.claim(worker_id="b")
    assert again is not None
    assert len(reclaimed_events) == 1


def test_file_queue_dirs_are_private(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    del queue
    for name in ("pending", "claimed", "done", "corrupt"):
        mode = (tmp_path / "q" / name).stat().st_mode & 0o777
        assert mode == 0o700


def _mp_renewing_worker(root: str, job_id: str, worker_id: str, hold_s: float) -> None:
    queue = FileWorkQueue(
        root, limits=OrchestrationLimits(claim_lease_seconds=2.0, max_attempts=0)
    )
    job = queue.claim(worker_id=worker_id)
    if job is None or job.job_id != job_id:
        return
    deadline = time.time() + hold_s
    while time.time() < deadline:
        queue.renew(job_id, worker_id=worker_id, lease_token=job.lease_token or "")
        time.sleep(0.05)
    queue.complete(
        job_id,
        succeeded=True,
        worker_id=worker_id,
        lease_token=job.lease_token or "",
    )


def test_file_queue_multiprocess_renew_excludes_second_worker(tmp_path: Path):
    root = str(tmp_path / "q")
    queue = FileWorkQueue(
        root, limits=OrchestrationLimits(claim_lease_seconds=2.0, max_attempts=0)
    )
    queue.enqueue({"work": True}, job_id="solo")
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=_mp_renewing_worker, args=(root, "solo", "keeper", 1.0))
    p.start()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        got = FileWorkQueue(
            root, limits=OrchestrationLimits(claim_lease_seconds=2.0, max_attempts=0)
        ).get("solo")
        if (
            got is not None
            and got.status is JobStatus.CLAIMED
            and got.worker_id == "keeper"
        ):
            break
        time.sleep(0.05)
    else:
        p.join(timeout=1)
        pytest.fail("keeper never claimed the job")
    intruder = FileWorkQueue(
        root, limits=OrchestrationLimits(claim_lease_seconds=2.0, max_attempts=0)
    )
    probe_deadline = time.time() + 0.8
    while time.time() < probe_deadline:
        assert intruder.claim(worker_id="intruder") is None
        time.sleep(0.05)
    p.join(timeout=10)
    assert p.exitcode == 0
    done = FileWorkQueue(
        root, limits=OrchestrationLimits(claim_lease_seconds=2.0, max_attempts=0)
    ).get("solo")
    assert done is not None
    assert done.status is JobStatus.SUCCEEDED
    assert done.worker_id == "keeper"


def test_orchestration_limits_frozen_and_validated():
    limits = OrchestrationLimits(max_attempts=2)
    with pytest.raises(Exception):
        limits.max_attempts = 99  # type: ignore[misc]
    with pytest.raises(ConfigurationError):
        OrchestrationLimits(claim_lease_seconds=-1)
    with pytest.raises(ConfigurationError):
        OrchestrationLimits(max_attempts=-1)


@pytest.mark.asyncio
async def test_run_one_typed_fairlib_error_completes_failed(tmp_path: Path):
    """FairlibError from arun completes failed without release retry (B-7)."""
    bus = AgentEventBus()
    completed = []
    released = []
    bus.subscribe(JobCompletedEvent, completed.append)
    bus.subscribe(JobReleasedEvent, released.append)
    queue = FileWorkQueue(
        tmp_path / "q",
        events=bus,
        limits=OrchestrationLimits(claim_lease_seconds=30.0, max_attempts=0),
    )
    queue.enqueue({"goal": "bad"}, job_id="typed")
    runner = _runner(
        queue,
        tmp_path,
        limits=OrchestrationLimits(claim_lease_seconds=30.0, base_backoff_seconds=0.0),
        events=bus,
    )
    agent = _FakeAgent(
        fail_with=InvalidAgentInputError("goal rejected by input validation")
    )
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert "InvalidAgentInputError" in (finished.last_error or "")
    assert len(completed) == 1
    assert len(released) == 0
    assert queue.claim(worker_id="late") is None


@pytest.mark.asyncio
async def test_run_one_crash_resume_via_session_store(tmp_path: Path):
    """Fresh agent after crash sees stored turns (B-1)."""
    bus = AgentEventBus()
    restarts = []
    bus.subscribe(JobRestartEvent, restarts.append)
    sessions = JsonSessionStore(tmp_path / "sessions")
    limits = OrchestrationLimits(
        claim_lease_seconds=30.0, max_attempts=0, base_backoff_seconds=0.0
    )
    queue = FileWorkQueue(tmp_path / "q", events=bus, limits=limits)
    queue.enqueue({"goal": "do work"}, job_id="resume")
    runner1 = CheckpointWorkRunner(
        queue, worker_id="w1", sessions=sessions, limits=limits, events=bus
    )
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

    runner2 = CheckpointWorkRunner(
        queue, worker_id="w2", sessions=sessions, limits=limits, events=bus
    )
    agent2 = _FakeAgent()
    finished = await runner2.run_one(agent2)
    assert finished is not None
    assert finished.status is JobStatus.SUCCEEDED
    assert any(m.role == "user" for m in agent2.memory.history)
    assert any(m.content == "ok" for m in agent2.memory.history)


@pytest.mark.asyncio
async def test_run_one_cancels_arun_on_mid_work_lease_loss(tmp_path: Path):
    """renew LeaseLostError must cancel agent.arun (no mid-work continuation)."""
    limits = OrchestrationLimits(
        claim_lease_seconds=0.08, max_attempts=0, base_backoff_seconds=0.0
    )
    queue = FileWorkQueue(tmp_path / "q", limits=limits)
    queue.enqueue({"goal": "long"}, job_id="lease")
    runner = _runner(queue, tmp_path, worker_id="keeper", limits=limits)
    agent = _FakeAgent(hold_seconds=2.0)
    run_task = asyncio.create_task(runner.run_one(agent))

    deadline = time.time() + 2.0
    while time.time() < deadline:
        got = queue.get("lease")
        if got is not None and got.status is JobStatus.CLAIMED:
            break
        await asyncio.sleep(0.01)
    else:
        run_task.cancel()
        pytest.fail("keeper never claimed")

    await asyncio.sleep(0.12)
    thief = FileWorkQueue(tmp_path / "q", limits=limits)
    stolen = thief.claim(worker_id="thief")
    assert stolen is not None
    assert stolen.worker_id == "thief"

    ticks_at_steal = agent.ticks
    result = await asyncio.wait_for(run_task, timeout=3.0)
    assert agent.cancelled is True
    # Allow a few in-flight sleep wakes after cancel (to_thread renew path).
    assert agent.ticks <= ticks_at_steal + 8
    assert result is None or result.status is not JobStatus.SUCCEEDED
    final = queue.get("lease")
    assert final is not None
    assert final.worker_id == "thief"
