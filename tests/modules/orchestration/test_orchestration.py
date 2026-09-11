"""Orchestration queue, ledger, and supervisor tests."""

import threading
from pathlib import Path

import pytest

from fairlib.core.errors import (
    BudgetExceededError,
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
    done = queue.complete(job.job_id, succeeded=True, worker_id="w1")
    assert done.status is JobStatus.SUCCEEDED
    assert queue.get("one").status is JobStatus.SUCCEEDED
    assert len(queue.list_jobs(status=JobStatus.SUCCEEDED)) == 1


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
    with pytest.raises(BudgetExceededError):
        ledger.record_usd(0.7)
    assert ledger.crossed() == "usd"
    assert len(events) == 1
    assert events[0].resource == "usd"


def test_ledger_external_calls():
    ledger = RunResourceLedger("run-2", RunLimits(external_call_ceiling=1))
    ledger.record_external_call()
    with pytest.raises(BudgetExceededError):
        ledger.record_external_call()
    assert ledger.crossed() == "external_tool"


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
