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
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    DayLedgerBusyError,
)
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


def test_a_wait_that_runs_out_fails_the_reserves_queued_behind_it_on_every_budget_of_its_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    ledger = tmp_path / "day.json"
    first, second = _budget(ledger), _budget(ledger)
    outcomes: dict[str, tuple[float, Any]] = {}

    def reserve(name: str, budget: CostBudget) -> None:
        started = time.monotonic()
        try:
            outcome: Any = budget.reserve_before_call(0.01)
        except DayLedgerBusyError as exc:
            outcome = exc
        outcomes[name] = (time.monotonic() - started, outcome)

    peer = _PeerHoldsTheLock(ledger)
    releaser = threading.Timer(0.2, peer.release)
    try:
        waiting = threading.Thread(target=reserve, args=("first", first))
        waiting.start()
        time.sleep(0.15)
        queued = threading.Thread(target=reserve, args=("second", second))
        queued.start()
        waiting.join(10)
        queued.join(10)
        # Issued after the wait ran out, while the peer still holds the lock:
        # this reserve waits its whole wait and takes the lock once the peer
        # lets go.
        releaser.start()
        started = time.monotonic()
        late = first.reserve_before_call(0.01)
        late_waited = time.monotonic() - started
    finally:
        releaser.cancel()
        releaser.join()
        peer.release()

    first_waited, first_outcome = outcomes["first"]
    second_waited, second_outcome = outcomes["second"]
    assert isinstance(first_outcome, DayLedgerBusyError)
    assert "within 0.50s" in str(first_outcome)
    assert first_waited >= 0.45
    # Queued at the gate during that wait: refused when it ran out, not after
    # a wait of its own.
    assert isinstance(second_outcome, DayLedgerBusyError)
    assert "while this call was queued" in str(second_outcome)
    # It says what is known: a wait ran out and the lock was busy on its one try.
    assert "a wait on this ledger ran out" in str(second_outcome)
    assert "the lock was busy on its one try" in str(second_outcome)
    assert "past the" not in str(second_outcome)
    assert second_waited < 0.45
    assert late == pytest.approx(0.01)
    assert 0.15 <= late_waited < 0.45
    assert second.reserved_usd == 0.0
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
        r.getMessage()
        for r in caplog.records
        if "stopped waiting for the day ledger lock" in r.getMessage()
        and "the caller was cancelled" in r.getMessage()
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


def _sampled_while_waiting(
    budget: CostBudget, ledger: Path, step: Any
) -> list[tuple[float, float, float]]:
    """The figures read while step waits for a peer holding the ledger lock."""
    samples: list[tuple[float, float, float]] = []
    peer = _PeerHoldsTheLock(ledger)
    worker = threading.Thread(target=step)
    try:
        worker.start()
        while not budget._lock.locked():
            time.sleep(0.001)
        for _ in range(20):
            samples.append(
                (budget.session_spent_usd, budget.reserved_usd, budget.day_spent_usd)
            )
            time.sleep(0.01)
    finally:
        peer.release()
        worker.join(10)
    return samples


def test_the_figures_read_while_a_step_waits_keep_what_that_step_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reserved, session and day spend move together when a step's write lands."""
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    # 1000 prompt tokens at 0.001 USD each.
    usage = Usage(prompt_tokens=1000, completion_tokens=0)

    def _figures() -> tuple[float, float, float]:
        return (budget.session_spent_usd, budget.reserved_usd, budget.day_spent_usd)

    reserved = budget.reserve_before_call(1.0)
    during_consume = _sampled_while_waiting(
        budget, ledger, lambda: budget.consume_reservation(reserved, usage)
    )
    after_consume = _figures()
    budget.reserve_before_call(0.5)
    during_release = _sampled_while_waiting(
        budget, ledger, lambda: budget.release_reservation(0.5)
    )
    after_release = _figures()
    during_settle = _sampled_while_waiting(
        budget, ledger, lambda: budget.settle_usd(0.25)
    )
    after_settle = _figures()

    assert all(s == pytest.approx((0.0, 1.0, 1.0)) for s in during_consume)
    assert after_consume == pytest.approx((1.0, 0.0, 1.0))
    assert all(s == pytest.approx((1.0, 0.5, 1.5)) for s in during_release)
    assert after_release == pytest.approx((1.0, 0.0, 1.0))
    assert all(s == pytest.approx((1.0, 0.0, 1.0)) for s in during_settle)
    assert after_settle == pytest.approx((1.25, 0.0, 1.25))

    # A step whose ledger write raises still hands its reservation back.
    def _corrupt(*_args: Any, **_kwargs: Any) -> Any:
        raise ConfigurationError("simulated corrupt ledger")

    budget.reserve_before_call(0.5)
    monkeypatch.setattr(budget, "_apply_day_deltas_locked", _corrupt)
    with pytest.raises(ConfigurationError):
        budget.consume_reservation(0.5, usage)
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(1.25)


def test_a_release_whose_ledger_write_raises_hands_back_only_its_hold(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.25)
    budget.reserve_before_call(0.5)
    assert (budget.session_spent_usd, budget.reserved_usd, budget.day_spent_usd) == (
        pytest.approx((0.25, 0.5, 0.75))
    )
    ledger.write_text("not a ledger", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="corrupt"):
        budget.release_reservation(0.5)

    # The hold is handed back; session and day spend keep their last figures.
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(0.25)
    assert budget.day_spent_usd == pytest.approx(0.75)
    assert not budget._holds


def test_a_deferred_consume_measures_its_charge_against_the_day_without_its_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The day ceiling crossing a deferred write reports is the day before the charge."""
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.1)
    ledger = tmp_path / "day.json"
    bus = AgentEventBus()
    crossings: list[BudgetExceededEvent] = []
    bus.subscribe(BudgetExceededEvent, crossings.append)
    budget = CostBudget(
        day_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        day_ledger_path=ledger,
        events=bus,
    )
    budget.settle_usd(0.2)
    reserved = budget.reserve_before_call(0.3)
    assert budget.day_spent_usd == pytest.approx(0.5)
    peer = _PeerHoldsTheLock(ledger)
    try:
        # 900 prompt tokens: 0.9 USD, on a day that holds 0.2 once the hold
        # of 0.3 is undone, so it crosses the 1.0 ceiling from 0.2.
        budget.consume_reservation(
            reserved, Usage(prompt_tokens=900, completion_tokens=0)
        )
    finally:
        peer.release()

    assert budget._pending_day_deltas == {budget._day_key: pytest.approx(0.6)}
    assert budget.day_spent_usd == pytest.approx(1.1)
    assert budget.reserved_usd == 0.0
    assert len(crossings) == 1
    assert crossings[0].observed == pytest.approx(0.2)
    assert crossings[0].estimate == pytest.approx(0.9)
    assert _day_total(ledger) == pytest.approx(0.5)


class _FlappingPeer:
    """A peer process that holds the ledger lock until told, then frees it in turns."""

    def __init__(self, ledger: Path, *, hold: float, free: float) -> None:
        self._handle = _lock_path(ledger).open("a+", encoding="utf-8")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self._stop = threading.Event()
        self._flap = threading.Event()
        self._still_hold = 0.0
        self._thread = threading.Thread(target=self._run, args=(hold, free))
        self._thread.start()

    def flap_after(self, still_hold: float) -> None:
        """Keep the lock still_hold seconds more, then hold and free it in turns."""
        self._still_hold = still_hold
        self._flap.set()

    def _run(self, hold: float, free: float) -> None:
        fileno = self._handle.fileno()
        self._flap.wait()
        self._stop.wait(self._still_hold)
        while not self._stop.is_set():
            fcntl.flock(fileno, fcntl.LOCK_UN)
            time.sleep(free)
            fcntl.flock(fileno, fcntl.LOCK_EX)
            self._stop.wait(hold)
        fcntl.flock(fileno, fcntl.LOCK_UN)

    def stop(self) -> None:
        self._stop.set()
        self._flap.set()
        self._thread.join(10)
        self._handle.close()


def test_reserves_issued_after_a_wait_ran_out_take_the_lock_from_a_busy_live_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wait that ran out does not make the reserves issued after it try only once."""
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.6)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.1)
    # Holds the lock until the first reserve's wait has run out, 0.2 s past
    # it, then 0.1 s of every 0.2 s: each free window is five lock retries
    # long, so a reserve that waits takes the lock in the first one it meets.
    peer = _FlappingPeer(ledger, hold=0.1, free=0.1)
    outcomes: list[Any] = []
    waits: list[float] = []
    try:
        with pytest.raises(DayLedgerBusyError, match="within 0.60s"):
            budget.reserve_before_call(0.01)
        peer.flap_after(0.2)
        for _ in range(8):
            started = time.monotonic()
            try:
                outcomes.append(budget.reserve_before_call(0.01))
            except DayLedgerBusyError as exc:
                outcomes.append(exc)
            waits.append(time.monotonic() - started)
    finally:
        peer.stop()

    assert outcomes == [pytest.approx(0.01)] * 8
    # The first reserve after the wait ran out met the lock held and waited
    # for it rather than trying once; none waited its whole wait.
    assert waits[0] >= 0.15
    assert max(waits) < 0.6
    assert budget.reserved_usd == pytest.approx(0.08)
    assert _day_total(ledger) == pytest.approx(0.18)


def test_sync_calls_on_one_budget_queued_behind_a_stuck_peer_cost_one_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calls waiting for the budget's own lock during a wait that runs out fail with it."""
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.4)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.1)
    outcomes: list[Any] = []

    def reserve() -> None:
        try:
            outcomes.append(budget.reserve_before_call(0.01))
        except DayLedgerBusyError as exc:
            outcomes.append(exc)

    peer = _PeerHoldsTheLock(ledger)
    threads = [threading.Thread(target=reserve) for _ in range(3)]
    try:
        started = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        elapsed = time.monotonic() - started
    finally:
        peer.release()

    assert [type(outcome) for outcome in outcomes] == [DayLedgerBusyError] * 3
    # One 0.4 s wait; three in turn would take 1.2 s.
    assert elapsed < 0.9
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.1)


def test_a_cancelled_caller_stops_waiting_at_the_ledger_gate_another_budget_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 3.0)
    ledger = tmp_path / "day.json"
    holder, waiter = _budget(ledger), _budget(ledger)
    holder.settle_usd(0.1)
    gate = budget_module._ledger_lane(ledger).gate

    async def _cancelled_at_the_gate() -> float:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await budget_step_off_loop(
                    waiter, lambda: waiter.reserve_before_call(0.01)
                )
        return time.monotonic() - started

    peer = _PeerHoldsTheLock(ledger)
    # A sync settle of another budget on the ledger holds the gate while it
    # waits for the peer.
    settler = threading.Thread(target=holder.settle_usd, args=(0.01,))
    try:
        settler.start()
        while not gate.locked():
            time.sleep(0.001)
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            elapsed = asyncio.run(_cancelled_at_the_gate())
    finally:
        peer.release()
        settler.join(10)

    assert elapsed < 1.0
    assert waiter.reserved_usd == 0.0
    assert any(
        "the caller was cancelled" in r.getMessage()
        and "stopped waiting for the day ledger lock" in r.getMessage()
        for r in caplog.records
    )
    assert _day_total(ledger) == pytest.approx(0.11)


def test_day_spent_rolls_to_the_new_utc_day_and_never_waits_for_a_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = ["2026-01-01"]
    monkeypatch.setattr(budget_module, "_utc_day_key", lambda: day[0])
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.3)
    ledger.write_text(
        json.dumps({"2026-01-01": 0.3, "2026-01-02": 0.7, "2026-01-03": 0.2}),
        encoding="utf-8",
    )

    day[0] = "2026-01-02"
    assert budget.day_spent_usd == pytest.approx(0.7)
    assert budget._day_key == "2026-01-02"

    # A step holds the budget across the next roll: the read neither waits
    # nor rolls, and returns the new day's figure from the ledger.
    day[0] = "2026-01-03"
    read: list[float] = []
    reader = threading.Thread(target=lambda: read.append(budget.day_spent_usd))
    budget._lock.acquire()
    try:
        reader.start()
        reader.join(2.0)
        returned_while_held = not reader.is_alive()
    finally:
        budget._lock.release()
        reader.join(10)

    assert returned_while_held
    assert read == [pytest.approx(0.2)]
    assert budget._day_key == "2026-01-02"
    assert budget.day_spent_usd == pytest.approx(0.2)
    assert budget._day_key == "2026-01-03"


def test_an_abandoned_wait_leaves_the_steps_queued_behind_it_their_whole_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    budget.settle_usd(0.1)

    async def _abandoned_then_queued() -> tuple[Any, float]:
        async def abandoned() -> None:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.1):
                    await budget_step_off_loop(
                        budget, lambda: budget.reserve_before_call(0.01)
                    )

        async def queued() -> tuple[Any, float]:
            started = time.monotonic()
            try:
                outcome: Any = await budget_step_off_loop(
                    budget, lambda: budget.reserve_before_call(0.01)
                )
            except DayLedgerBusyError as exc:
                outcome = exc
            return outcome, time.monotonic() - started

        _, result = await asyncio.gather(abandoned(), queued())
        return result

    peer = _PeerHoldsTheLock(ledger)
    try:
        outcome, waited = asyncio.run(_abandoned_then_queued())
    finally:
        peer.release()

    assert isinstance(outcome, DayLedgerBusyError)
    assert "within 0.50s" in str(outcome)
    assert waited >= 0.45
    assert budget.reserved_usd == 0.0


def test_a_step_queued_after_a_wait_ran_out_waits_in_full_behind_a_step_that_tries_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a whole wait that runs out fails the steps queued during it."""
    monkeypatch.setattr(budget_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.5)
    ledger = tmp_path / "day.json"
    first, second, third = _budget(ledger), _budget(ledger), _budget(ledger)
    first.settle_usd(0.1)
    real_flock = lock_module.fcntl.flock

    def slow_try_for_the_second(fd: int, op: int) -> None:
        # The second step's one try takes 0.3 s, so the third queues behind it.
        if threading.current_thread().name == "second" and op & fcntl.LOCK_NB:
            time.sleep(0.3)
        real_flock(fd, op)

    monkeypatch.setattr(lock_module.fcntl, "flock", slow_try_for_the_second)
    outcomes: dict[str, Any] = {}

    def reserve(budget: CostBudget) -> None:
        try:
            outcomes[threading.current_thread().name] = budget.reserve_before_call(0.01)
        except DayLedgerBusyError as exc:
            outcomes[threading.current_thread().name] = exc

    peer = _PeerHoldsTheLock(ledger)
    releaser = threading.Timer(1.0, peer.release)
    threads = {
        name: threading.Thread(target=reserve, args=(budget,), name=name)
        for name, budget in (("first", first), ("second", second), ("third", third))
    }
    try:
        releaser.start()
        threads["first"].start()
        time.sleep(0.1)
        threads["second"].start()
        # The first wait runs out at 0.5 s; the second tries once until 0.8 s.
        time.sleep(0.5)
        threads["third"].start()
        for thread in threads.values():
            thread.join(10)
    finally:
        releaser.cancel()
        releaser.join()
        peer.release()

    assert "within 0.50s" in str(outcomes["first"])
    assert "while this call was queued" in str(outcomes["second"])
    # Queued after the wait ran out: it waits, and takes the lock at 1.0 s.
    assert outcomes["third"] == pytest.approx(0.01)
    assert _day_total(ledger) == pytest.approx(0.11)
