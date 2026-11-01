# <NOT_REVIEWED>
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
import fairlib.core.file_cost_ledger as ledger_module
import fairlib.core.persistence as persistence_module
import fairlib.core.posix_file_lock as lock_module
from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation
from tests.core.ledger_gate import reached_the_lock_wait
from tests.fake_adapter import FakeAdapter

fcntl = pytest.importorskip("fcntl")

# These tests bound the lock wait in wall-clock seconds on an idle CPU, so they
# run in the serial pass of make qa, not beside the parallel workers.
pytestmark = pytest.mark.serial

_MESSAGES = [Message.user("hello there")]
# 10 prompt tokens at 0.001 USD each.
_USAGE = Usage(prompt_tokens=10, completion_tokens=0)
_CHARGE = 0.01
_REPO = Path(__file__).resolve().parents[2]


class _FourTokens(FakeAdapter):
    def estimate_token_count(self, text: str) -> int:
        return 4


def _budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=1000.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        ledger=FileCostLedger(ledger),
    )


def _day_total(ledger: Path) -> float:
    """The ledger's day values summed; its reserved keys folded and seq are not days."""
    document = json.loads(ledger.read_text(encoding="utf-8"))
    return sum(v for k, v in document.items() if k not in ("folded", "seq"))


def _deferred(ledger: Path, day_key: str) -> float:
    """What the ledger's side files not yet folded hold for day_key."""
    side = ledger.with_name(ledger.name + ".deferred")
    if not side.is_dir():
        return 0.0
    recorded: set[str] = set()
    if ledger.exists():
        recorded = set(json.loads(ledger.read_text(encoding="utf-8")).get("folded", []))
    return sum(
        json.loads(path.read_text(encoding="utf-8")).get(day_key, 0.0)
        for path in side.glob("*.json")
        if path.stem not in recorded
    )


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
        None,
        identity=None,
        messages=_MESSAGES,
        budget=budget,
        llm=ChatModel(_FourTokens()),
    ) as call:
        call.completed(Message.assistant("ok", usage=_USAGE))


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
import asyncio, os, sys, time
from pathlib import Path

real_fsync = os.fsync

def slowed(fd):
    time.sleep(0.02)
    real_fsync(fd)

os.fsync = slowed

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Usage

ledger, go = Path(sys.argv[1]), Path(sys.argv[2])
budget = CostBudget(
    day_usd_ceiling=1000.0,
    pricing=CostRates(usd_per_prompt_token=0.001),
    ledger=FileCostLedger(ledger),
)
while not go.exists():
    time.sleep(0.005)
for _ in range(10):
    reserved = asyncio.run(budget.reserve_before_call(0.01))
    asyncio.run(
        budget.consume_reservation(reserved, Usage(prompt_tokens=10, completion_tokens=0))
    )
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
        asyncio.run(budget.settle_usd(0.5))
        waited = time.monotonic() - started
    finally:
        releaser.join()
        peer.release()

    assert waited >= 0.9
    assert _day_total(ledger) == pytest.approx(0.5)
    assert budget._pending_day_deltas == {}


@pytest.mark.asyncio
async def test_a_call_writes_the_ledger_once_at_reserve_and_once_at_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    writes: list[str] = []
    exclusive_locks: list[int] = []
    real_write = ledger_module.write_text_atomic
    real_flock = lock_module.fcntl.flock

    def counting_write(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        return real_write(path, text, **kwargs)

    def counting_flock(fd: int, op: int) -> None:
        if op & fcntl.LOCK_EX:
            exclusive_locks.append(op)
        real_flock(fd, op)

    monkeypatch.setattr(ledger_module, "write_text_atomic", counting_write)
    monkeypatch.setattr(lock_module.fcntl, "flock", counting_flock)

    async with ModelInvocation(
        None,
        identity=None,
        messages=_MESSAGES,
        budget=budget,
        llm=ChatModel(_FourTokens()),
    ) as call:
        call.completed(Message.assistant("ok", usage=_USAGE))

    assert len(writes) == 2
    assert len(exclusive_locks) == 2
    assert _day_total(ledger) == pytest.approx(_CHARGE)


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
        session_usd_ceiling=0.5,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=FileCostLedger(ledger),
        events=bus,
    )
    asyncio.run(budget.settle_usd(0.1))
    peer = _PeerHoldsTheLock(ledger)
    releaser = threading.Timer(1.0, peer.release)

    async def _main() -> tuple[float, float, tuple[float, float, float], bool, int]:
        stalls, (beat, stop) = _loop_stalls()
        heartbeat = asyncio.create_task(beat())
        await asyncio.sleep(0.02)
        # A peer holds the ledger lock for 1 s, so this settle waits for it while
        # the refusal below reaches the event loop.
        releaser.start()
        settling = asyncio.ensure_future(budget.settle_usd(0.01))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        with pytest.raises(BudgetExceededError):
            await budget.gate_before_call(1.0)
        figures = (
            budget.session_spent_usd,
            budget.reserved_usd,
            await budget.day_spent_usd(),
        )
        budget.attach(AgentEventBus())
        reads = time.monotonic() - started
        step_still_waiting = not settling.done()
        await asyncio.wait({settling}, timeout=10)
        stop()
        await heartbeat
        return max(stalls), reads, figures, step_still_waiting, threading.get_ident()

    try:
        stall, reads, figures, step_still_waiting, loop_thread = asyncio.run(_main())
    finally:
        releaser.cancel()
        releaser.join()
        peer.release()

    assert step_still_waiting
    assert delivered_on == [loop_thread]
    assert stall < 0.3
    assert reads < 0.1
    # The session moves when the settle's write lands, and the day counts it being written.
    assert figures == (
        pytest.approx(0.1),
        pytest.approx(0.0),
        pytest.approx(0.11),
    )
    assert budget.session_spent_usd == pytest.approx(0.11)
    assert _day_total(ledger) == pytest.approx(0.11)


def test_a_cancelled_caller_stops_waiting_for_a_stuck_peer_and_changes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    asyncio.run(budget.settle_usd(0.1))

    async def _timed_out(step: Any) -> float:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await step()
        return time.monotonic() - started

    async def _main() -> tuple[float, float]:
        reserve = await _timed_out(lambda: _one_call(budget))
        settle = await _timed_out(lambda: budget.settle_usd(0.01))
        return reserve, settle

    peer = _PeerHoldsTheLock(ledger)
    try:
        with caplog.at_level(logging.WARNING, logger=ledger_module.__name__):
            reserve_s, settle_s = asyncio.run(_main())
    finally:
        peer.release()

    # The shipped wait is 30 s; the cancelled callers return within the deadline's reach.
    assert reserve_s < 1.0
    assert settle_s < 1.0
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.1)
    assert budget._pending_day_deltas == {}
    assert _deferred(ledger, budget._day_key) == pytest.approx(0.01)
    abandoned = [
        r.getMessage()
        for r in caplog.records
        if "stopped waiting for the day ledger lock" in r.getMessage()
        and "the caller was cancelled" in r.getMessage()
    ]
    assert len(abandoned) == 2
    asyncio.run(budget.settle_usd(0.01))
    assert _day_total(ledger) == pytest.approx(0.12)
    assert budget._pending_day_deltas == {}


def _sampled_while_waiting(
    budget: CostBudget, ledger: Path, step: Any, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[float, float, float]]:
    """The figures read while step waits for a peer holding the ledger lock."""
    samples: list[tuple[float, float, float]] = []
    peer = _PeerHoldsTheLock(ledger)
    worker = threading.Thread(target=step)
    with monkeypatch.context() as patch:
        waiting = reached_the_lock_wait(patch)
        try:
            worker.start()
            assert waiting.wait(10)
            for _ in range(20):
                samples.append(
                    (
                        budget.session_spent_usd,
                        budget.reserved_usd,
                        asyncio.run(budget.day_spent_usd()),
                    )
                )
                time.sleep(0.01)
        finally:
            peer.release()
            worker.join(10)
    return samples


def test_the_figures_read_while_a_step_waits_keep_what_that_step_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reserved and session spend move when a write lands; the day counts it being written."""
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    # 1500 prompt tokens at 0.001 USD each, so that a consume of 1.0 has 0.5 to write.
    usage = Usage(prompt_tokens=1500, completion_tokens=0)

    def _figures() -> tuple[float, float, float]:
        return (
            budget.session_spent_usd,
            budget.reserved_usd,
            asyncio.run(budget.day_spent_usd()),
        )

    reserved = asyncio.run(budget.reserve_before_call(1.0))
    during_consume = _sampled_while_waiting(
        budget,
        ledger,
        lambda: asyncio.run(budget.consume_reservation(reserved, usage)),
        monkeypatch,
    )
    after_consume = _figures()
    asyncio.run(budget.reserve_before_call(0.5))
    during_release = _sampled_while_waiting(
        budget,
        ledger,
        lambda: asyncio.run(budget.release_reservation(0.5)),
        monkeypatch,
    )
    after_release = _figures()
    during_settle = _sampled_while_waiting(
        budget, ledger, lambda: asyncio.run(budget.settle_usd(0.25)), monkeypatch
    )
    after_settle = _figures()

    assert all(s == pytest.approx((0.0, 1.0, 1.5)) for s in during_consume)
    assert after_consume == pytest.approx((1.5, 0.0, 1.5))
    assert all(s == pytest.approx((1.5, 0.5, 2.0)) for s in during_release)
    assert after_release == pytest.approx((1.5, 0.0, 1.5))
    assert all(s == pytest.approx((1.5, 0.0, 1.75)) for s in during_settle)
    assert after_settle == pytest.approx((1.75, 0.0, 1.75))

    # A step whose ledger write raises still hands its reservation back.
    asyncio.run(budget.reserve_before_call(0.5))
    ledger.write_text("not a ledger", encoding="utf-8")
    asyncio.run(budget.consume_reservation(0.5, usage))
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(1.75)


def test_a_release_whose_ledger_write_raises_hands_back_only_its_hold(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    asyncio.run(budget.settle_usd(0.25))
    asyncio.run(budget.reserve_before_call(0.5))
    assert (
        budget.session_spent_usd,
        budget.reserved_usd,
        asyncio.run(budget.day_spent_usd()),
    ) == (pytest.approx((0.25, 0.5, 0.75)))
    ledger.write_text("not a ledger", encoding="utf-8")

    asyncio.run(budget.release_reservation(0.5))

    # The hold is handed back, session spend keeps its figure, and the day's total
    # is the ledger's, which cannot be read.
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(0.25)
    with pytest.raises(ConfigurationError, match="corrupt"):
        asyncio.run(budget.day_spent_usd())
    assert not budget._holds


def test_a_deferred_consume_measures_its_charge_against_the_day_without_its_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The day ceiling crossing a deferred write reports is the day before the charge."""
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.1)
    ledger = tmp_path / "day.json"
    bus = AgentEventBus()
    crossings: list[BudgetExceededEvent] = []
    bus.subscribe(BudgetExceededEvent, crossings.append)
    budget = CostBudget(
        day_usd_ceiling=1.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=FileCostLedger(ledger),
        events=bus,
    )
    asyncio.run(budget.settle_usd(0.2))
    reserved = asyncio.run(budget.reserve_before_call(0.3))
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(0.5)
    peer = _PeerHoldsTheLock(ledger)
    try:
        # 900 prompt tokens: 0.9 USD, on a day that holds 0.2 once the hold
        # of 0.3 is undone, so it crosses the 1.0 ceiling from 0.2.
        asyncio.run(
            budget.consume_reservation(
                reserved, Usage(prompt_tokens=900, completion_tokens=0)
            )
        )
    finally:
        peer.release()

    assert budget._pending_day_deltas == {}
    assert _deferred(ledger, budget._day_key) == pytest.approx(0.6)
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(1.1)
    assert budget.reserved_usd == 0.0
    assert len(crossings) == 1
    assert crossings[0].observed == pytest.approx(0.2)
    assert crossings[0].estimate == pytest.approx(0.9)
    assert _day_total(ledger) == pytest.approx(0.5)


def test_a_step_cancelled_while_queued_behind_another_budget_leaves_nothing_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 3.0)
    ledger = tmp_path / "day.json"
    holder, waiter = _budget(ledger), _budget(ledger)
    asyncio.run(holder.settle_usd(0.1))
    peer = _PeerHoldsTheLock(ledger)

    async def _main() -> asyncio.Task[Any]:
        settling = asyncio.ensure_future(holder.settle_usd(0.01))
        queued = asyncio.ensure_future(waiter.reserve_before_call(0.01))
        await asyncio.sleep(0.1)
        queued.cancel()
        await asyncio.sleep(0.1)
        peer.release()
        await asyncio.wait({settling, queued}, timeout=10)
        return queued

    try:
        queued = asyncio.run(_main())
    finally:
        peer.release()

    assert queued.cancelled()
    assert waiter.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.11)


def test_day_spent_rolls_to_the_new_utc_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = ["2026-01-01"]
    monkeypatch.setattr(budget_module, "_utc_day_key", lambda: day[0])
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    asyncio.run(budget.settle_usd(0.3))
    ledger.write_text(
        json.dumps({"2026-01-01": 0.3, "2026-01-02": 0.7}),
        encoding="utf-8",
    )

    day[0] = "2026-01-02"
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(0.7)
    assert budget._day_key == "2026-01-02"


def test_a_side_file_that_cannot_be_written_keeps_the_delta_in_process_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ledger_module._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.05)
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    asyncio.run(budget.settle_usd(1.0))

    def no_space(path: Path, deltas: dict[str, float]) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ledger_module, "_write_side_file", no_space)
    peer = _PeerHoldsTheLock(ledger)
    try:
        with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
            asyncio.run(budget.settle_usd(0.25))
    finally:
        peer.release()
    assert budget._pending_day_deltas == {budget._day_key: pytest.approx(0.25)}
    assert any(
        r.levelno == logging.WARNING
        and "a side file" in r.getMessage()
        and "kept in process" in r.getMessage()
        for r in caplog.records
    )
    assert not ledger.with_name(ledger.name + ".deferred").exists()
    asyncio.run(budget.reserve_before_call(0.0))
    assert _day_total(ledger) == pytest.approx(1.25)
    assert budget._pending_day_deltas == {}
