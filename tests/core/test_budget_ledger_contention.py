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
from fairlib.core.budget import CostBudget, CostRates, budget_step_off_loop
from fairlib.core.errors import BudgetExceededError, DayLedgerBusyError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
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
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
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


def test_the_on_loop_ledger_warning_is_once_per_ledger_path_and_names_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first = _budget(tmp_path / "first.json")
    second = _budget(tmp_path / "second.json")

    async def _sync_settles_on_the_loop() -> None:
        for budget in (first, second, first, second):
            budget.settle_usd(0.01)

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        asyncio.run(_sync_settles_on_the_loop())

    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "event-loop thread" in r.getMessage()
    ]
    assert len(warnings) == 2
    assert "first.json" in warnings[0] and "second.json" in warnings[1]


def _loop_stalls() -> tuple[list[float], Any]:
    """A heartbeat task's stalls past its 5 ms sleep, and a stop switch."""
    stalls: list[float] = []
    running = [True]

    async def beat() -> None:
        last = time.monotonic()
        while running[0]:
            await asyncio.sleep(0.005)
            now = time.monotonic()
            stalls.append(now - last - 0.005)
            last = now

    def stop() -> None:
        running[0] = False

    return stalls, (beat, stop)


def test_the_event_loop_never_waits_on_a_budget_step_that_holds_the_ledger(
    tmp_path: Path,
) -> None:
    """Event delivery, the figures and attach do not wait for another step's ledger I/O."""
    ledger = tmp_path / "day.json"
    bus = AgentEventBus()
    delivered_on: list[int] = []
    bus.subscribe(
        BudgetExceededEvent, lambda event: delivered_on.append(threading.get_ident())
    )
    budget = CostBudget(
        day_usd_ceiling=0.5,
        rates=CostRates(usd_per_prompt_token=0.001),
        day_ledger_path=ledger,
        events=bus,
    )
    budget.settle_usd(0.1)
    peers: list[_PeerHoldsTheLock] = []
    settlers: list[threading.Thread] = []

    def refused_then_a_step_waits_on_a_peer() -> None:
        try:
            budget.reserve_before_call(1.0)
        finally:
            # A peer takes the ledger lock for 1 s, and a sync settle takes
            # the budget's lock and waits for the peer, before this step's
            # refusal reaches the event loop.
            peer = _PeerHoldsTheLock(ledger)
            peers.append(peer)
            threading.Timer(1.0, peer.release).start()
            settler = threading.Thread(target=budget.settle_usd, args=(0.01,))
            settlers.append(settler)
            settler.start()
            while not budget._lock.locked():
                time.sleep(0.001)
            time.sleep(0.05)

    async def _main() -> tuple[float, float, tuple[float, float, float], bool, int]:
        stalls, (beat, stop) = _loop_stalls()
        heartbeat = asyncio.create_task(beat())
        await asyncio.sleep(0.02)
        with pytest.raises(BudgetExceededError):
            await budget_step_off_loop(budget, refused_then_a_step_waits_on_a_peer)
        started = time.monotonic()
        figures = (
            budget.session_spent_usd,
            budget.reserved_usd,
            budget.day_spent_usd,
        )
        budget.attach(AgentEventBus())
        reads = time.monotonic() - started
        step_still_waiting = budget._lock.locked()
        stop()
        await heartbeat
        return max(stalls), reads, figures, step_still_waiting, threading.get_ident()

    try:
        stall, reads, figures, step_still_waiting, loop_thread = asyncio.run(_main())
    finally:
        for settler in settlers:
            settler.join(10)
        for peer in peers:
            peer.release()

    assert step_still_waiting
    assert delivered_on == [loop_thread]
    assert stall < 0.3
    assert reads < 0.1
    assert figures == (
        pytest.approx(0.1),
        pytest.approx(0.0),
        pytest.approx(0.1),
    )
    assert budget.session_spent_usd == pytest.approx(0.11)
    assert _day_total(ledger) == pytest.approx(0.11)


def test_steps_queued_behind_a_stuck_peer_cost_one_wait_not_one_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    async def _queued() -> list[Any]:
        reserves = [
            budget_step_off_loop(budget, lambda: budget.reserve_before_call(0.01))
            for _ in range(4)
        ]
        settles = [
            budget_step_off_loop(budget, lambda: budget.settle_usd(0.01))
            for _ in range(2)
        ]
        return await asyncio.gather(*reserves, *settles, return_exceptions=True)

    peer = _PeerHoldsTheLock(ledger)
    try:
        started = time.monotonic()
        outcomes = asyncio.run(_queued())
        elapsed = time.monotonic() - started
    finally:
        peer.release()

    assert [type(outcome) for outcome in outcomes] == [DayLedgerBusyError] * 4 + [
        type(None)
    ] * 2
    # One 0.5 s wait; six waits in turn would take 3 s.
    assert elapsed < 1.2
    assert budget.reserved_usd == 0.0
    assert not ledger.exists()
    assert budget._pending_day_deltas == {budget._day_key: pytest.approx(0.02)}
    # The peer is gone: the next write acquires the lock and lands the deferred spend.
    budget.settle_usd(0.01)
    assert _day_total(ledger) == pytest.approx(0.03)
    assert budget._pending_day_deltas == {}


def test_a_peer_seen_stuck_by_one_budget_fails_the_next_reserve_on_its_ledger_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.3)
    ledger = tmp_path / "day.json"
    first, second = _budget(ledger), _budget(ledger)

    peer = _PeerHoldsTheLock(ledger)
    try:
        with pytest.raises(DayLedgerBusyError):
            first.reserve_before_call(0.01)
        started = time.monotonic()
        with pytest.raises(DayLedgerBusyError, match="still holds it"):
            second.reserve_before_call(0.01)
        at_once = time.monotonic() - started
    finally:
        peer.release()
    assert at_once < 0.1

    # A step that acquires the lock ends the busy state: the next wait is whole.
    assert second.reserve_before_call(0.01) == pytest.approx(0.01)
    peer = _PeerHoldsTheLock(ledger)
    try:
        started = time.monotonic()
        with pytest.raises(DayLedgerBusyError):
            first.reserve_before_call(0.01)
        waited = time.monotonic() - started
    finally:
        peer.release()
    assert waited >= 0.25
    assert first.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.01)


def test_a_cancelled_caller_stops_waiting_for_a_stuck_peer_and_changes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.1)

    async def _timed_out(step: Any) -> float:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await step()
        return time.monotonic() - started

    async def _main() -> tuple[float, float]:
        reserve = await _timed_out(lambda: _one_call(budget))
        settle = await _timed_out(
            lambda: budget_step_off_loop(budget, lambda: budget.settle_usd(0.01))
        )
        return reserve, settle

    peer = _PeerHoldsTheLock(ledger)
    try:
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            reserve_s, settle_s = asyncio.run(_main())
    finally:
        peer.release()

    # The shipped wait is 30 s; the cancelled callers return within the deadline's reach.
    assert reserve_s < 1.0
    assert settle_s < 1.0
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.1)
    assert budget._pending_day_deltas == {budget._day_key: pytest.approx(0.01)}
    abandoned = [
        r.getMessage() for r in caplog.records if "cancelled" in r.getMessage()
    ]
    assert len(abandoned) == 2
    budget.settle_usd(0.01)
    assert _day_total(ledger) == pytest.approx(0.12)
    assert budget._pending_day_deltas == {}


def test_budgets_in_one_process_never_meet_at_the_ledger_flock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow_fsync: None
) -> None:
    ledger = tmp_path / "day.json"
    budgets = [_budget(ledger) for _ in range(8)]
    busy_tries: list[int] = []
    errors: list[BaseException] = []
    real_flock = lock_module.fcntl.flock

    def counting_flock(fd: int, op: int) -> None:
        try:
            real_flock(fd, op)
        except BlockingIOError:
            busy_tries.append(op)
            raise

    monkeypatch.setattr(lock_module.fcntl, "flock", counting_flock)

    def charge(budget: CostBudget) -> None:
        try:
            for _ in range(3):
                reserved = budget.reserve_before_call(0.004)
                budget.consume_reservation(reserved, _USAGE)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=charge, args=(b,)) for b in budgets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert errors == []
    assert busy_tries == []
    assert _day_total(ledger) == pytest.approx(24 * _CHARGE)


def test_an_abandoned_wait_leaves_the_next_step_its_whole_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    async def _abandoned() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await budget_step_off_loop(
                    budget, lambda: budget.reserve_before_call(0.01)
                )

    peer = _PeerHoldsTheLock(ledger)
    try:
        asyncio.run(_abandoned())
        started = time.monotonic()
        with pytest.raises(DayLedgerBusyError, match="within"):
            budget.reserve_before_call(0.01)
        waited = time.monotonic() - started
    finally:
        peer.release()

    assert waited >= 0.45
    assert budget.reserved_usd == 0.0
