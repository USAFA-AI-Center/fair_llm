"""Orchestration queue, ledger, and supervisor tests."""

import threading
from pathlib import Path

import pytest

from fairlib.core.errors import (
    ConfigurationError,
    RestartBudgetExceeded,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ResourceLimitCrossedEvent
from fairlib.core.interfaces.orchestration import JobStatus, RunLimits
from fairlib.modules.orchestration import (
    CrashRestartSupervisor,
    FileWorkQueue,
    RunResourceLedger,
)


def test_file_queue_atomic_claim(tmp_path: Path):
    queue = FileWorkQueue(tmp_path / "q")
    queue.enqueue({"task": "a"}, job_id="a")
    queue.enqueue({"task": "b"}, job_id="b")
    claimed = []

    def worker(name: str) -> None:
        job = queue.claim(worker_id=name)
        if job is not None:
            claimed.append(job.job_id)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == ["a", "b"]
    assert queue.claim(worker_id="late") is None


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
    """A3: get/list prefer done over orphan pending; complete clears pending."""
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
    """A3: renew extends lease so a live worker is not reclaimed."""
    import time

    queue = FileWorkQueue(tmp_path / "q", claim_lease_seconds=0.2)
    queue.enqueue({"y": 2}, job_id="job2")
    claimed = queue.claim(worker_id="a")
    assert claimed is not None
    # Keep renewing across a window longer than the lease.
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
    """A3: non-JSON-serializable enqueue raises ConfigurationError."""
    queue = FileWorkQueue(tmp_path / "q")
    with pytest.raises(ConfigurationError, match="JSON-serializable"):
        queue.enqueue({"x": object()}, job_id="bad")


def test_file_queue_max_attempts_dead_letters(tmp_path: Path):
    """A3: expired claims beyond max_attempts land in done as FAILED."""
    import time

    queue = FileWorkQueue(tmp_path / "q", claim_lease_seconds=0.05, max_attempts=1)
    queue.enqueue({"z": 3}, job_id="job3")
    first = queue.claim(worker_id="a")
    assert first is not None
    assert first.attempt == 1
    time.sleep(0.08)
    assert queue.claim(worker_id="b") is None
    got = queue.get("job3")
    assert got is not None
    assert got.status is JobStatus.FAILED


def test_ledger_emits_on_first_cross():
    bus = AgentEventBus()
    events = []
    bus.subscribe(ResourceLimitCrossedEvent, events.append)
    ledger = RunResourceLedger(
        "run-1",
        RunLimits(usd_ceiling=1.0, external_call_ceiling=2),
        events=bus,
    )
    ledger.record_usd(0.4)
    ledger.record_usd(0.7)  # observe-only: emits, does not raise
    assert ledger.crossed() == "usd"
    assert ledger.usd_spent == 1.1
    assert len(events) == 1
    assert events[0].resource == "usd"


def test_ledger_external_calls():
    ledger = RunResourceLedger("run-2", RunLimits(external_call_ceiling=1))
    ledger.record_external_call()
    ledger.record_external_call()  # observe-only: no raise
    assert ledger.crossed() == "external_tool"
    assert ledger.external_calls == 2


def test_supervisor_backoff_and_cap():
    supervisor = CrashRestartSupervisor(
        RunLimits(max_restarts=2, base_backoff_seconds=1.0, max_backoff_seconds=10.0)
    )
    first = supervisor.record_crash(reason="boom")
    assert first.attempt == 1
    assert first.backoff_seconds == 1.0
    second = supervisor.record_crash(reason="boom-again")
    assert second.attempt == 2
    assert second.backoff_seconds == 2.0
    assert not supervisor.can_restart()
    with pytest.raises(RestartBudgetExceeded):
        supervisor.record_crash(reason="loop")
    assert len(supervisor.lineage()) == 2
