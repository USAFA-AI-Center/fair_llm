"""Budgets sharing one day ledger charge every call at the shipped lock wait."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

import fairlib.core.budget as budget_module
import fairlib.core.persistence as persistence_module
import fairlib.core.posix_file_lock as lock_module
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation

fcntl = pytest.importorskip("fcntl")

_MESSAGES = [Message(role="user", content="hello there")]
# 10 prompt tokens at 0.001 USD each.
_USAGE = Usage(prompt_tokens=10, completion_tokens=0)
_CHARGE = 0.01
_REPO = Path(__file__).resolve().parents[2]


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return 4


def _budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=1000.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        day_ledger_path=ledger,
    )


def _day_total(ledger: Path) -> float:
    return sum(json.loads(ledger.read_text(encoding="utf-8")).values())


def _lock_path(ledger: Path) -> Path:
    return ledger.with_suffix(ledger.suffix + ".lock")


@pytest.fixture
def slow_fsync(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every fsync takes 30 ms longer, as on a loaded disk."""
    real = persistence_module.os.fsync

    def slowed(fd: int) -> None:
        time.sleep(0.03)
        real(fd)

    monkeypatch.setattr(persistence_module.os, "fsync", slowed)
    yield


class _PeerHoldsTheLock:
    """Another open file description holding the ledger flock, as another process would."""

    def __init__(self, ledger: Path) -> None:
        self._handle = _lock_path(ledger).open("a+", encoding="utf-8")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def release(self) -> None:
        if not self._handle.closed:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()


def _lock_is_free(ledger: Path) -> bool:
    with _lock_path(ledger).open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True


async def _one_call(budget: CostBudget) -> None:
    async with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
    ) as call:
        call.completed(Message(role="assistant", content="ok", usage=_USAGE))


def test_eight_budgets_on_one_ledger_all_charge_at_the_default_lock_wait(
    tmp_path: Path, slow_fsync: None
) -> None:
    ledger = tmp_path / "day.json"
    budgets = [_budget(ledger) for _ in range(8)]

    async def _all() -> list[Any]:
        return await asyncio.gather(
            *(_one_call(budget) for budget in budgets), return_exceptions=True
        )

    outcomes = asyncio.run(_all())

    assert [o for o in outcomes if o is not None] == []
    assert _day_total(ledger) == pytest.approx(8 * _CHARGE)
    assert all(budget.reserved_usd == 0.0 for budget in budgets)
    assert all(budget._pending_day_deltas == {} for budget in budgets)


_PROCESS_SCRIPT = """
import os, sys, time
from pathlib import Path

real_fsync = os.fsync

def slowed(fd):
    time.sleep(0.02)
    real_fsync(fd)

os.fsync = slowed

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.message import Usage

ledger, go = Path(sys.argv[1]), Path(sys.argv[2])
budget = CostBudget(
    day_usd_ceiling=1000.0,
    rates=CostRates(usd_per_prompt_token=0.001),
    day_ledger_path=ledger,
)
while not go.exists():
    time.sleep(0.005)
for _ in range(10):
    reserved = budget.reserve_before_call(0.01)
    budget.consume_reservation(reserved, Usage(prompt_tokens=10, completion_tokens=0))
if budget._pending_day_deltas:
    sys.exit(3)
"""


def test_processes_sharing_a_ledger_lose_no_call_and_no_charge(tmp_path: Path) -> None:
    ledger = tmp_path / "day.json"
    go = tmp_path / "go"
    script = tmp_path / "charge.py"
    script.write_text(_PROCESS_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO)
    workers = [
        subprocess.Popen(
            [sys.executable, str(script), str(ledger), str(go)],
            cwd=str(_REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(3)
    ]
    time.sleep(1.5)
    go.write_text("go", encoding="utf-8")
    results = [worker.communicate(timeout=120) for worker in workers]

    failures = [
        err.decode("utf-8", "replace")[-400:]
        for worker, (_out, err) in zip(workers, results)
        if worker.returncode != 0
    ]
    assert failures == []
    assert _day_total(ledger) == pytest.approx(30 * _CHARGE)


def test_settle_waits_for_a_peer_holding_the_lock_and_writes_the_charge(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    peer = _PeerHoldsTheLock(ledger)
    releaser = threading.Timer(1.0, peer.release)
    releaser.start()
    try:
        started = time.monotonic()
        budget.settle_usd(0.5)
        waited = time.monotonic() - started
    finally:
        releaser.join()
        peer.release()

    assert waited >= 0.9
    assert _day_total(ledger) == pytest.approx(0.5)
    assert budget._pending_day_deltas == {}


def test_a_call_writes_the_ledger_once_at_reserve_and_once_at_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    writes: list[str] = []
    exclusive_locks: list[int] = []
    real_write = budget_module.write_text_atomic
    real_flock = lock_module.fcntl.flock

    def counting_write(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        return real_write(path, text, **kwargs)

    def counting_flock(fd: int, op: int) -> None:
        if op & fcntl.LOCK_EX:
            exclusive_locks.append(op)
        real_flock(fd, op)

    monkeypatch.setattr(budget_module, "write_text_atomic", counting_write)
    monkeypatch.setattr(lock_module.fcntl, "flock", counting_flock)

    with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
    ) as call:
        call.completed(Message(role="assistant", content="ok", usage=_USAGE))

    assert len(writes) == 2
    assert len(exclusive_locks) == 2
    assert _day_total(ledger) == pytest.approx(_CHARGE)


def test_the_directory_fsync_runs_after_the_ledger_lock_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    lock_free_at_sync: list[bool] = []
    real_sync = persistence_module.fsync_directory

    def probing_sync(directory: Path) -> None:
        if Path(directory) == tmp_path:
            lock_free_at_sync.append(_lock_is_free(ledger))
        real_sync(directory)

    monkeypatch.setattr(persistence_module, "fsync_directory", probing_sync)
    monkeypatch.setattr(budget_module, "fsync_directory", probing_sync, raising=False)

    budget.reserve_before_call(0.2)
    budget.settle_usd(0.1)

    assert lock_free_at_sync == [True, True]


def test_lock_free_reads_return_the_disk_value_while_a_peer_holds_the_lock(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "day.json"
    _budget(ledger).settle_usd(5.0)
    peer = _PeerHoldsTheLock(ledger)
    try:
        started = time.monotonic()
        budget = _budget(ledger)
        budget.gate_before_call(0.1)
        elapsed = time.monotonic() - started
        spent = budget.day_spent_usd
    finally:
        peer.release()

    assert spent == pytest.approx(5.0)
    assert elapsed < 0.25


def test_a_ledger_write_on_an_event_loop_thread_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(budget_module, "_on_loop_warned", False, raising=False)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    def _warnings() -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "event-loop thread" in r.getMessage()
        ]

    async def _async_with_then_sync_on_the_loop() -> list[str]:
        await _one_call(budget)
        before = _warnings()
        budget.settle_usd(0.01)
        budget.settle_usd(0.01)
        return before

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        after_async_with = asyncio.run(_async_with_then_sync_on_the_loop())

    assert after_async_with == []
    warnings = _warnings()
    assert len(warnings) == 1
    assert "async with" in warnings[0]


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_a_forked_child_gets_its_own_ledger_gate(tmp_path: Path) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.01)
    gate = budget_module._ledger_lane(ledger).gate
    # The parent holds the gate across the fork: a child that inherited it
    # would wait for it forever.
    with gate:
        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the child
            code = 1
            try:
                budget.settle_usd(0.01)
                code = 0
            finally:
                os._exit(code)
    deadline = time.monotonic() + 20.0
    status = None
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        pytest.fail("the forked child waited on the parent's ledger gate")
    assert status is not None and os.WIFEXITED(status)
    assert os.WEXITSTATUS(status) == 0
    assert _day_total(ledger) == pytest.approx(0.02)
