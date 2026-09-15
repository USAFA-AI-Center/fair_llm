"""Orchestration queue and CheckpointWorkRunner tests."""

from __future__ import annotations

import asyncio
import multiprocessing
import time
from pathlib import Path

import pytest

from fairlib.core.errors import ConfigurationError, LeaseLostError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import JobClaimedEvent, JobDeadLetterEvent, JobReclaimedEvent
from fairlib.core.interfaces.orchestration import JobStatus, OrchestrationLimits
from fairlib.modules.orchestration import CheckpointWorkRunner, FileWorkQueue


class _FakeAgent:
    """Minimal agent stub for CheckpointWorkRunner.run_one tests."""

    def __init__(self, *, hold_seconds: float = 0.0) -> None:
        self.hold_seconds = hold_seconds
        self.ticks = 0
        self.cancelled = False
        self.loaded = False
        self.saved = False

    async def arun(self, goal: str) -> str:
        del goal
        try:
            deadline = time.time() + self.hold_seconds
            while time.time() < deadline:
                self.ticks += 1
                await asyncio.sleep(0.02)
            return "ok"
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    def load_state(self, path: Path) -> None:
        del path
        self.loaded = True

    def save_state(self, path: Path, metadata=None) -> None:
        del path, metadata
        self.saved = True


def test_file_queue_atomic_claim_across_instances(tmp_path: Path):
    """Two FileWorkQueue instances (two processes' stand-in) share one root."""
    root = tmp_path / "q"
    q1 = FileWorkQueue(root, max_attempts=0)
    q1.enqueue({"task": "a"}, job_id="a")
    q1.enqueue({"task": "b"}, job_id="b")
    claimed: list[str] = []

    def worker(name: str) -> None:
        # Fresh instance per thread so the shared flock is what serializes.
        queue = FileWorkQueue(root, max_attempts=0)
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
    queue = FileWorkQueue(tmp_path / "q", claim_lease_seconds=0.2)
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
        tmp_path / "q", claim_lease_seconds=0.05, max_attempts=1, events=bus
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


def test_file_queue_confirm_and_complete_reject_stale_token(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q", claim_lease_seconds=0.05, max_attempts=0)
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
    with pytest.raises(ConfigurationError, match="already exists"):
        queue.enqueue({"version": 2}, job_id="same")
    assert queue.get("same").payload["version"] == 1


def test_file_queue_corrupt_pending_quarantined(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"ok": True}, job_id="good")
    bad = tmp_path / "q" / "pending" / "aaa.json"
    bad.write_text("", encoding="utf-8")
    claimed = queue.claim(worker_id="w")
    assert claimed is not None
    assert claimed.job_id == "good"
    corrupt_files = list((tmp_path / "q" / "corrupt").glob("aaa.*.json"))
    assert corrupt_files


def test_file_queue_emits_claim_and_reclaim_events(tmp_path: Path):
    bus = AgentEventBus()
    claimed_events = []
    reclaimed_events = []
    bus.subscribe(JobClaimedEvent, claimed_events.append)
    bus.subscribe(JobReclaimedEvent, reclaimed_events.append)
    queue = FileWorkQueue(
        tmp_path / "q", claim_lease_seconds=0.05, max_attempts=0, events=bus
    )
    queue.enqueue({"t": 1}, job_id="e1")
    job = queue.claim(worker_id="a")
    assert job is not None
    assert len(claimed_events) == 1
    time.sleep(0.08)
    again = queue.claim(worker_id="b")
    assert again is not None
    assert len(reclaimed_events) == 1


def _mp_renewing_worker(root: str, job_id: str, worker_id: str, hold_s: float) -> None:
    queue = FileWorkQueue(root, claim_lease_seconds=2.0, max_attempts=0)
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
    queue = FileWorkQueue(root, claim_lease_seconds=2.0, max_attempts=0)
    queue.enqueue({"work": True}, job_id="solo")
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=_mp_renewing_worker, args=(root, "solo", "keeper", 1.0))
    p.start()
    # Wait until keeper has claimed before probing.
    deadline = time.time() + 5.0
    while time.time() < deadline:
        got = FileWorkQueue(root, claim_lease_seconds=2.0, max_attempts=0).get("solo")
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
    intruder = FileWorkQueue(root, claim_lease_seconds=2.0, max_attempts=0)
    probe_deadline = time.time() + 0.8
    while time.time() < probe_deadline:
        assert intruder.claim(worker_id="intruder") is None
        time.sleep(0.05)
    p.join(timeout=10)
    assert p.exitcode == 0
    done = FileWorkQueue(root, claim_lease_seconds=2.0, max_attempts=0).get("solo")
    assert done is not None
    assert done.status is JobStatus.SUCCEEDED
    assert done.worker_id == "keeper"


def test_orchestration_limits_frozen():
    limits = OrchestrationLimits(max_restarts=2)
    with pytest.raises(Exception):
        limits.max_restarts = 99  # type: ignore[misc]


def test_runner_plan_restart_respects_cap(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q", max_attempts=0)
    runner = CheckpointWorkRunner(
        queue,
        worker_id="w",
        checkpoint_dir=tmp_path / "ck",
        limits=OrchestrationLimits(max_restarts=1, base_backoff_seconds=0.1),
    )
    from fairlib.core.interfaces.orchestration import JobRecord

    job = JobRecord(job_id="j", payload={}, attempt=1)
    first = runner.plan_restart(job, reason="crash")
    assert first.attempt == 1
    from fairlib.core.errors import RestartBudgetExceededError

    with pytest.raises(RestartBudgetExceededError):
        runner.plan_restart(JobRecord(job_id="j", payload={}, attempt=2), reason="loop")


@pytest.mark.asyncio
async def test_run_one_completes_when_restart_budget_exceeded_after_claim(
    tmp_path: Path,
):
    """PR-001: RestartBudgetExceededError after claim must not leave a live claim."""
    queue = FileWorkQueue(
        tmp_path / "q", claim_lease_seconds=30.0, max_attempts=0
    )
    queue.enqueue({"goal": "do work"}, job_id="cap")
    first = queue.claim(worker_id="old")
    assert first is not None
    assert first.attempt == 1
    queue.release(
        "cap",
        worker_id="old",
        lease_token=first.lease_token or "",
        error="crash",
    )
    runner = CheckpointWorkRunner(
        queue,
        worker_id="w",
        checkpoint_dir=tmp_path / "ck",
        limits=OrchestrationLimits(
            max_restarts=1, base_backoff_seconds=0.0, claim_lease_seconds=30.0
        ),
        renew_interval_seconds=60.0,
    )
    agent = _FakeAgent()
    finished = await runner.run_one(agent)
    assert finished is not None
    assert finished.status is JobStatus.FAILED
    assert "restart budget" in (finished.last_error or "").lower()
    assert queue.claim(worker_id="late") is None
    claimed_dir = tmp_path / "q" / "claimed"
    assert not list(claimed_dir.glob("*.json"))
    assert not list(claimed_dir.glob("*.claim"))


@pytest.mark.asyncio
async def test_run_one_cancels_arun_on_mid_work_lease_loss(tmp_path: Path):
    """PR-002: renew LeaseLostError must cancel agent.arun (no mid-work continuation)."""
    queue = FileWorkQueue(
        tmp_path / "q", claim_lease_seconds=0.08, max_attempts=0
    )
    queue.enqueue({"goal": "long"}, job_id="lease")
    runner = CheckpointWorkRunner(
        queue,
        worker_id="keeper",
        checkpoint_dir=tmp_path / "ck",
        limits=OrchestrationLimits(
            max_restarts=0, base_backoff_seconds=0.0, claim_lease_seconds=0.08
        ),
        renew_interval_seconds=0.04,
    )
    agent = _FakeAgent(hold_seconds=2.0)
    run_task = asyncio.create_task(runner.run_one(agent))

    # Wait until keeper holds the claim, then steal after lease expiry.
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
    thief = FileWorkQueue(
        tmp_path / "q", claim_lease_seconds=0.08, max_attempts=0
    )
    stolen = thief.claim(worker_id="thief")
    assert stolen is not None
    assert stolen.worker_id == "thief"

    ticks_at_steal = agent.ticks
    result = await asyncio.wait_for(run_task, timeout=3.0)
    assert agent.cancelled is True
    # No further productive ticks after cancel (allow one in-flight sleep wake).
    assert agent.ticks <= ticks_at_steal + 2
    # Keeper must not have completed successfully under the stolen lease.
    assert result is None or result.status is not JobStatus.SUCCEEDED
    final = queue.get("lease")
    assert final is not None
    assert final.worker_id == "thief"
