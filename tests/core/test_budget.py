# <NOT_REVIEWED>
"""Unit tests for CostBudget pre-call gate and settlement."""

import asyncio
import logging
from pathlib import Path

import pytest

from fairlib.core.budget import BudgetScope, CostBudget, CostRates
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import BudgetExceededError, ConfigurationError, FairlibError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.message import Message, Usage
from tests.fake_adapter import FakeAdapter


def test_budget_scope_is_plain_enum():
    """BudgetScope follows the plain-Enum convention (not str, Enum)."""
    assert not issubclass(BudgetScope, str)
    assert isinstance(BudgetScope.SESSION, BudgetScope)
    assert BudgetScope.SESSION.value == "session"


def test_unlimited_ceilings_never_refuse():
    budget = CostBudget(
        session_usd_ceiling=0.0,
        day_usd_ceiling=0.0,
        rates=CostRates(usd_per_prompt_token=1.0, usd_per_completion_token=1.0),
    )
    asyncio.run(budget.gate_before_call(1_000_000.0))
    asyncio.run(budget.settle_usd(50.0))
    assert budget.session_spent_usd == 50.0


def test_session_gate_refuses_before_call_and_emits_once():
    bus = AgentEventBus()
    events = []
    bus.subscribe(BudgetExceededEvent, events.append)
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.02),
        estimated_completion_tokens=0,
        events=bus,
    )
    llm = ChatModel(FakeAdapter())
    # 400 chars -> 100 prompt tokens -> 1.0 USD estimate; ceiling is 1.0 so
    # projected == ceiling is allowed; one more token tips it.
    messages = [Message.user("x" * 404)]
    with pytest.raises(BudgetExceededError) as exc_info:
        asyncio.run(budget.gate_before_model(llm, messages))
    err = exc_info.value
    assert err.scope == BudgetScope.SESSION
    assert err.limit == 1.0
    assert len(events) == 1
    assert events[0].scope == BudgetScope.SESSION
    # Second refusal does not re-emit.
    with pytest.raises(BudgetExceededError):
        asyncio.run(budget.gate_before_model(llm, messages))
    assert len(events) == 1


def test_day_ledger_persists(tmp_path: Path):
    ledger = tmp_path / "day.json"
    first = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    asyncio.run(first.settle_usd(1.5))
    second = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    assert asyncio.run(second.day_spent_usd()) == pytest.approx(1.5)
    with pytest.raises(BudgetExceededError) as exc_info:
        asyncio.run(second.gate_before_call(4.0))
    assert exc_info.value.scope == BudgetScope.DAY


def test_corrupt_day_ledger_fails_closed(tmp_path: Path):
    ledger = tmp_path / "day.json"
    ledger.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="corrupt|unreadable"):
        CostBudget(
            day_usd_ceiling=5.0,
            rates=CostRates(usd_per_prompt_token=1.0),
            day_ledger_path=ledger,
        )


@pytest.mark.asyncio
async def test_settle_ledger_failure_keeps_reply_and_fails_closed(
    tmp_path: Path, monkeypatch
):
    """Settle I/O failure must not discard paid output; corrupt file stays closed."""
    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        session_usd_ceiling=10.0,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = ChatModel(FakeAdapter())
    messages = [Message.user("hello")]

    def _boom(*_a, **_k):
        raise ConfigurationError("day ledger simulated corrupt")

    monkeypatch.setattr(budget, "_apply_day_deltas_locked", _boom)

    async with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        reply = call.completed(
            Message.assistant(
                "paid reply", usage=Usage(prompt_tokens=4, completion_tokens=2)
            )
        )
    assert reply.text == "paid reply"

    # Readable file: fail-closed may clear on the next reserve (repair path).
    # Corrupt bytes must keep refusing until the file itself is repaired.
    ledger.write_text("{not-json", encoding="utf-8")
    with pytest.raises(
        ConfigurationError, match="previously failed|corrupt|unreadable"
    ):
        await budget.reserve_before_call(0.01)
    ledger.write_text("{}", encoding="utf-8")
    await budget.reserve_before_call(0.01)


@pytest.mark.asyncio
async def test_release_ledger_failure_does_not_mask_provider_error(
    tmp_path: Path, monkeypatch
):
    """Release ledger failure must not replace the provider error."""
    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        session_usd_ceiling=10.0,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = ChatModel(FakeAdapter())
    messages = [Message.user("hello")]

    def _boom(*_a, **_k):
        raise ConfigurationError("day ledger simulated corrupt")

    monkeypatch.setattr(budget, "_apply_day_deltas_locked", _boom)

    with pytest.raises(RuntimeError, match="provider boom"):
        async with ModelInvocation(
            None, identity=None, messages=messages, budget=budget, llm=llm
        ):
            raise RuntimeError("provider boom")
    ledger.write_text("{not-json", encoding="utf-8")
    with pytest.raises(
        ConfigurationError, match="previously failed|corrupt|unreadable"
    ):
        await budget.reserve_before_call(0.01)


def test_day_ledger_lock_uses_nonblocking_acquire(tmp_path: Path, monkeypatch):
    """Ledger flock is LOCK_NB with bounded retry, not unbounded LOCK_EX."""
    import fairlib.core.posix_file_lock as lock_mod

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    seen = []

    real_flock = lock_mod.fcntl.flock

    def _spy(fd, op):
        seen.append(op)
        return real_flock(fd, op)

    monkeypatch.setattr(lock_mod.fcntl, "flock", _spy)
    asyncio.run(budget.settle_usd(0.5))
    assert any(op & lock_mod.fcntl.LOCK_NB for op in seen if isinstance(op, int))


@pytest.mark.asyncio
async def test_day_ledger_lock_timeout_keeps_spend_and_allows_next_reserve(
    tmp_path: Path, monkeypatch
):
    """Busy peer lock at settle must keep spend and not poison later reserves.

    Corrupt-ledger settle still fails closed (see
    test_settle_ledger_failure_keeps_reply_and_fails_closed). A lock timeout is
    contention, not corruption: charge session/day in-process and leave the
    next reserve able to run once the peer releases.
    """
    import fairlib.core.budget as budget_mod
    import fairlib.core.posix_file_lock as lock_mod
    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        session_usd_ceiling=10.0,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = ChatModel(FakeAdapter())
    messages = [Message.user("hello")]

    monkeypatch.setattr(budget_mod._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.05)
    monkeypatch.setattr(budget_mod._DayLedgerFileLock, "_LOCK_RETRY_S", 0.01)

    real_flock = lock_mod.fcntl.flock
    block_ex = {"on": False}

    def _flock(fd, op):
        if block_ex["on"] and (op & lock_mod.fcntl.LOCK_EX):
            raise BlockingIOError()
        return real_flock(fd, op)

    monkeypatch.setattr(lock_mod.fcntl, "flock", _flock)

    async with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        call.completed(
            Message.assistant(
                "first", usage=Usage(prompt_tokens=4, completion_tokens=2)
            )
        )
    spent_after_first = budget.session_spent_usd
    assert spent_after_first > 0.0

    real_consume = budget.consume_reservation

    async def _consume_with_busy_lock(reserved_usd, usage):
        block_ex["on"] = True
        try:
            return await real_consume(reserved_usd, usage)
        finally:
            block_ex["on"] = False

    monkeypatch.setattr(budget, "consume_reservation", _consume_with_busy_lock)

    async with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        reply = call.completed(
            Message.assistant(
                "paid reply", usage=Usage(prompt_tokens=4, completion_tokens=2)
            )
        )
    assert reply.text == "paid reply"
    # Lock timeout must not drop the paid call's session spend, and must not
    # permanently refuse reserves ("until the ledger is repaired").
    spend_kept = budget.session_spent_usd > spent_after_first
    reserve_ok = True
    try:
        await budget.reserve_before_call(0.01)
    except ConfigurationError:
        reserve_ok = False
    assert spend_kept and reserve_ok, (
        f"spend_kept={spend_kept} (session={budget.session_spent_usd} "
        f"after_first={spent_after_first}); reserve_ok={reserve_ok}"
    )


@pytest.mark.asyncio
async def test_settle_oserror_keeps_session_spend_and_does_not_undercount(
    tmp_path: Path, monkeypatch
):
    """Transient settle write failure must keep spend, like busy-lock.

    OSError at the actual-spend persist must not leave session_spent at 0 while
    a readable ledger lets the next reserve clear fail-closed. After fix: spend
    stays in-process (pending path), session_spent includes the paid call, and a
    later successful settle flushes the deferred delta to disk.
    """
    import json

    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        session_usd_ceiling=0.05,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = ChatModel(FakeAdapter())
    messages = [Message.user("hello")]
    fail_once = {"done": False}
    replace_n = {"n": 0}
    real_replace = Path.replace

    def _replace(self, target):
        # Reserve writes once; consume undoes the provisional and writes
        # the actual spend in one write. Fail only that second ledger
        # replace, so the settle's write raises OSError.
        if self.name.endswith(".tmp") and Path(target) == ledger:
            replace_n["n"] += 1
            if replace_n["n"] == 2 and not fail_once["done"]:
                fail_once["done"] = True
                raise OSError(28, "No space left on device")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _replace)

    async with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        reply = call.completed(
            Message.assistant("paid", usage=Usage(prompt_tokens=3, completion_tokens=0))
        )
    assert reply.text == "paid"
    # Paid call cost = 3 * 0.01 = 0.03; must not vanish on write failure.
    assert budget.session_spent_usd == pytest.approx(0.03)

    monkeypatch.setattr(Path, "replace", real_replace)
    await budget.settle_usd(0.01)
    on_disk = json.loads(ledger.read_text(encoding="utf-8"))
    days = {k: v for k, v in on_disk.items() if k not in ("folded", "seq")}
    assert sum(float(v) for v in days.values()) == pytest.approx(0.04)


@pytest.mark.asyncio
async def test_settle_flush_oserror_keeps_session_spend_and_reconciles(
    tmp_path: Path, monkeypatch
):
    """OSError on every write after the reserve must not drop paid spend.

    Fail every replace after the reserve write, so the settle's undo and
    charge stay in process. Spend must still reach session_spent; fail-closed
    must not stick; the next transactions write it to disk.
    """
    import json

    from fairlib.core.model_invocation import ModelInvocation

    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        session_usd_ceiling=0.05,
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01),
        day_ledger_path=ledger,
        estimated_completion_tokens=0,
    )
    llm = ChatModel(FakeAdapter())
    messages = [Message.user("hello")]
    replace_n = {"n": 0}
    fail_after_reserve = {"on": True}
    real_replace = Path.replace

    def _replace(self, target):
        if self.name.endswith(".tmp") and Path(target) == ledger:
            replace_n["n"] += 1
            # Replace 1 = reserve provisional. From 2 onward (undo + flush +
            # actual) keep failing while the flag is set.
            if replace_n["n"] >= 2 and fail_after_reserve["on"]:
                raise OSError(28, "No space left on device")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _replace)

    async with ModelInvocation(
        None, identity=None, messages=messages, budget=budget, llm=llm
    ) as call:
        reply = call.completed(
            Message.assistant("paid", usage=Usage(prompt_tokens=3, completion_tokens=0))
        )
    assert reply.text == "paid"
    assert budget.session_spent_usd == pytest.approx(0.03)

    fail_after_reserve["on"] = False
    monkeypatch.setattr(Path, "replace", real_replace)
    # Must still accept a tiny reserve (ledger not permanently unusable).
    await budget.reserve_before_call(0.01)
    await budget.release_reservation(0.01)
    await budget.settle_usd(0.01)
    on_disk = json.loads(ledger.read_text(encoding="utf-8"))
    days = {k: v for k, v in on_disk.items() if k not in ("folded", "seq")}
    assert sum(float(v) for v in days.values()) == pytest.approx(0.04)


def test_cost_budget_attachments_release_when_buses_collected():
    """Shared CostBudget must not pin every attached agent bus forever."""
    import gc

    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    buses = [AgentEventBus() for _ in range(20)]
    for bus in buses:
        budget.attach(bus)
    assert len(budget._attachments) == 20
    del buses, bus
    gc.collect()
    live = AgentEventBus()
    budget.attach(live)
    assert len(budget._attachments) == 1


def test_consume_reservation_none_usage_charges_reserved_floor():
    """Missing usage must charge the reserved estimate, never silent $0."""
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    asyncio.run(budget.reserve_before_call(0.5))
    asyncio.run(budget.consume_reservation(0.5, None))
    assert budget.session_spent_usd == pytest.approx(0.5)
    assert budget.reserved_usd == pytest.approx(0.0)


def test_settle_usage_none_charges_floor_usd():
    """settle_usage(None) must charge floor_usd so billable calls cannot settle at $0."""
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    asyncio.run(budget.settle_usage(None, floor_usd=0.25))
    assert budget.session_spent_usd == pytest.approx(0.25)


def test_post_spend_hard_stop_settles_then_refuses_next_gate():
    """Settling past a finite ceiling must keep spend and refuse the next gate."""
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    asyncio.run(budget.settle_usd(1.5))  # must not raise on post-spend cross
    assert budget.session_spent_usd == pytest.approx(1.5)
    with pytest.raises(BudgetExceededError):
        asyncio.run(budget.gate_before_call(0.01))
    with pytest.raises(BudgetExceededError):
        asyncio.run(budget.reserve_before_call(0.01))


def test_flush_pending_clears_only_after_successful_replace(
    tmp_path: Path, monkeypatch
):
    """A ledger transaction keeps deferred deltas when its write fails."""
    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        day_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    day_key = budget._day_key
    with budget._lock:
        budget._pending_day_deltas[day_key] = 1.0

    real_replace = Path.replace

    def _boom(self, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(OSError):
        with budget._lock:
            budget._ledger_transaction(lambda data: None)
    monkeypatch.setattr(Path, "replace", real_replace)
    assert budget._pending_day_deltas.get(day_key) == pytest.approx(1.0)


def test_reserve_before_call_counts_pending_day_deltas(tmp_path: Path):
    """reserve_before_call must flush busy-deferred deltas before the day gate."""
    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    with budget._lock:
        budget._pending_day_deltas[budget._day_key] = 9.0
        budget._day_spent = 9.0
    # Disk alone is 0; with pending 9.0, estimate 5.0 must refuse (9+5 > 10).
    with pytest.raises(BudgetExceededError) as excinfo:
        asyncio.run(budget.reserve_before_call(5.0))
    assert excinfo.value.scope is BudgetScope.DAY


def test_cost_budget_attach_accepts_second_bus_and_publishes_to_both():
    """One CostBudget must attach to several agent buses and emit on each."""
    bus_a = AgentEventBus()
    bus_b = AgentEventBus()
    seen_a: list = []
    seen_b: list = []
    bus_a.subscribe(BudgetExceededEvent, seen_a.append)
    bus_b.subscribe(BudgetExceededEvent, seen_b.append)
    budget = CostBudget(
        session_usd_ceiling=0.01,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
        events=bus_a,
    )
    budget.attach(bus_b)  # must not raise ConfigurationError
    with pytest.raises(BudgetExceededError):
        asyncio.run(budget.reserve_before_call(1.0))
    assert len(seen_a) >= 1
    assert len(seen_b) >= 1


def test_day_ledger_lock_busy_retries_then_raises(tmp_path: Path, monkeypatch):
    """Contended flock retries until the lock timeout ceiling, then raises."""
    import fairlib.core.budget as budget_mod
    import fairlib.core.posix_file_lock as lock_mod
    from fairlib.core.errors import DayLedgerBusyError

    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    sleeps: list[float] = []
    clock = {"t": 0.0}

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds

    def _monotonic() -> float:
        return clock["t"]

    def _flock(fd: int, op: int) -> None:
        raise BlockingIOError()

    monkeypatch.setattr(lock_mod.time, "sleep", _sleep)
    monkeypatch.setattr(lock_mod.time, "monotonic", _monotonic)
    monkeypatch.setattr(lock_mod.fcntl, "flock", _flock)
    with pytest.raises(DayLedgerBusyError, match="within 30.00s") as exc_info:
        asyncio.run(budget.reserve_before_call(0.1))
    assert isinstance(exc_info.value, FairlibError)
    assert not isinstance(exc_info.value, ConfigurationError)
    assert sleeps
    assert sum(sleeps) == pytest.approx(
        30.0, abs=budget_mod._DayLedgerFileLock._LOCK_RETRY_S
    )


@pytest.mark.parametrize("operation", ["reserve_before_call", "gate_before_call"])
def test_unusable_day_ledger_busy_recheck_propagates_and_recovers(
    tmp_path: Path, monkeypatch, operation: str
):
    """A busy re-check refuses with contention and recovers after lock release."""
    import fairlib.core.budget as budget_mod
    from fairlib import DayLedgerBusyError

    fcntl = pytest.importorskip("fcntl")
    ledger = tmp_path / "day.json"
    ledger.write_text("{}", encoding="utf-8")
    budget = CostBudget(
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    budget.mark_ledger_unusable()
    monkeypatch.setattr(budget_mod._DayLedgerFileLock, "_LOCK_TIMEOUT_S", 0.0)

    with ledger.with_suffix(".json.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(DayLedgerBusyError) as exc_info:
            asyncio.run(getattr(budget, operation)(0.1))
        assert isinstance(exc_info.value, FairlibError)
        assert not isinstance(exc_info.value, ConfigurationError)
        assert budget.reserved_usd == 0.0
        assert budget._ledger_unusable

    assert asyncio.run(budget.reserve_before_call(0.1)) == pytest.approx(0.1)
    assert budget.reserved_usd == pytest.approx(0.1)
    assert not budget._ledger_unusable


def test_load_day_spent_counts_deferred_deltas_beside_the_disk_total(
    tmp_path: Path, monkeypatch
):
    """The lock-free load adds deltas kept in process to the on-disk day total."""
    ledger = tmp_path / "day.json"
    asyncio.run(
        CostBudget(
            day_usd_ceiling=100.0,
            rates=CostRates(usd_per_prompt_token=1.0),
            day_ledger_path=ledger,
        ).settle_usd(5.0)
    )
    budget = CostBudget(
        day_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    with budget._lock:
        budget._pending_day_deltas[budget._day_key] = 0.02

    real_replace = Path.replace

    def _boom(self, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "replace", _boom)
    loaded = budget._load_day_spent(budget._day_key)
    monkeypatch.setattr(Path, "replace", real_replace)
    assert loaded == pytest.approx(5.02)


def test_budget_exceeded_warns_once_without_attached_bus(caplog):
    """Crossing a ceiling with no attach logs one no-live-bus warning per scope."""
    budget = CostBudget(
        session_usd_ceiling=0.01,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        with pytest.raises(BudgetExceededError):
            asyncio.run(budget.reserve_before_call(1.0))
        with pytest.raises(BudgetExceededError):
            asyncio.run(budget.reserve_before_call(1.0))
    records = [
        r
        for r in caplog.records
        if "BudgetExceededEvent with no live attached bus" in r.getMessage()
    ]
    assert len(records) == 1
    assert "scope=BudgetScope.SESSION" in records[0].getMessage()


def test_negative_ceiling_rejected():
    with pytest.raises(ConfigurationError):
        CostBudget(session_usd_ceiling=-1.0)


def _ledger_budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=5.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )


@pytest.mark.parametrize(
    "content",
    [
        b'{"2026-01-01": 1.0, "note": "\xff"}',
        b'{"2026-01-01": 1' + b"0" * 6000 + b"}",
        b"[" * 200_000 + b"]" * 200_000,
        b'{"2026-01-01": 1.0, "2026-01-01": 2.0}',
    ],
    ids=["not-utf8", "int-too-long", "nested-too-deep", "repeated-day"],
)
def test_a_day_ledger_the_strict_reader_refuses_fails_closed_typed(
    tmp_path: Path, content: bytes
) -> None:
    ledger = tmp_path / "day.json"
    ledger.write_bytes(content)
    with pytest.raises(ConfigurationError, match="day ledger"):
        _ledger_budget(ledger)

    ledger.write_text("{}", encoding="utf-8")
    budget = _ledger_budget(ledger)
    ledger.write_bytes(content)
    with pytest.raises(ConfigurationError, match="day ledger"):
        asyncio.run(budget.reserve_before_call(1.0))
    with pytest.raises(ConfigurationError, match="day ledger"):
        asyncio.run(budget.gate_before_call(1.0))


def test_a_missing_day_ledger_starts_the_day_at_zero(tmp_path: Path) -> None:
    ledger = tmp_path / "sub" / "day.json"
    budget = _ledger_budget(ledger)
    assert asyncio.run(budget.day_spent_usd()) == 0.0
    assert asyncio.run(budget.reserve_before_call(1.0)) == 1.0
    assert ledger.is_file()


def test_settle_under_a_stuck_peer_defers_and_the_next_write_carries_it(
    tmp_path: Path, monkeypatch, caplog
):
    """A settle that outwaits a stuck peer keeps the charge, logs it, and the next write lands it."""
    import json

    import fairlib.core.budget as budget_mod
    import fairlib.core.posix_file_lock as lock_mod

    ledger = tmp_path / "day.json"
    budget = CostBudget(
        day_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=ledger,
    )
    clock = {"t": 0.0}
    stuck = {"on": True}
    real_flock = lock_mod.fcntl.flock

    def _sleep(seconds: float) -> None:
        clock["t"] += seconds

    def _flock(fd: int, op: int) -> None:
        if stuck["on"] and op & lock_mod.fcntl.LOCK_EX:
            raise BlockingIOError()
        real_flock(fd, op)

    monkeypatch.setattr(lock_mod.time, "sleep", _sleep)
    monkeypatch.setattr(lock_mod.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(lock_mod.fcntl, "flock", _flock)
    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        asyncio.run(budget.settle_usd(0.5))
    assert budget.session_spent_usd == pytest.approx(0.5)
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(0.5)
    assert any("deferred" in r.getMessage() for r in caplog.records)

    stuck["on"] = False
    writes: list[str] = []
    real_write = budget_mod.write_text_atomic

    def _counting(path, text, **kwargs):
        writes.append(text)
        return real_write(path, text, **kwargs)

    monkeypatch.setattr(budget_mod, "write_text_atomic", _counting)
    asyncio.run(budget.reserve_before_call(0.25))

    assert len(writes) == 1
    on_disk = json.loads(ledger.read_text(encoding="utf-8"))
    assert sum(v for k, v in on_disk.items() if k not in ("folded", "seq")) == (
        pytest.approx(0.75)
    )
    assert budget._pending_day_deltas == {}


def test_an_unreadable_day_ledger_is_a_configuration_error(tmp_path: Path):
    """A ledger the process cannot read fails closed with a typed error, never an empty day."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    ledger = tmp_path / "day.json"
    ledger.write_text('{"2026-01-01": 1.0}', encoding="utf-8")
    ledger.chmod(0)
    try:
        with pytest.raises(ConfigurationError, match="is unreadable"):
            CostBudget(
                day_usd_ceiling=10.0,
                rates=CostRates(usd_per_prompt_token=1.0),
                day_ledger_path=ledger,
            )
    finally:
        ledger.chmod(0o600)


def test_release_hands_the_hold_back_on_a_budget_without_a_ledger():
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
    )
    asyncio.run(budget.reserve_before_call(0.5))
    assert budget.reserved_usd == pytest.approx(0.5)

    asyncio.run(budget.release_reservation(0.5))

    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == 0.0
    # The headroom is free again: a reserve of the whole ceiling is granted.
    assert asyncio.run(budget.reserve_before_call(1.0)) == pytest.approx(1.0)


def _ledger_budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        day_ledger_path=ledger,
    )


def test_a_ledger_path_that_is_a_symbolic_link_is_refused_at_construction(
    tmp_path: Path,
):
    target = tmp_path / "real.json"
    target.write_text('{"2026-01-01": 1.0}', encoding="utf-8")
    ledger = tmp_path / "day.json"
    ledger.symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        _ledger_budget(ledger)
    assert target.read_text(encoding="utf-8") == '{"2026-01-01": 1.0}'


def test_a_ledger_link_swapped_in_between_transactions_is_refused(tmp_path: Path):
    ledger = tmp_path / "day.json"
    budget = _ledger_budget(ledger)
    asyncio.run(budget.settle_usd(1.0))
    target = tmp_path / "victim.json"
    target.write_text("{}", encoding="utf-8")
    ledger.unlink()
    ledger.symlink_to(target)
    with pytest.raises(ConfigurationError, match="symbolic link"):
        asyncio.run(budget.reserve_before_call(0.1))
    assert ledger.is_symlink()
    assert target.read_text(encoding="utf-8") == "{}"


def test_a_negative_day_value_fails_closed(tmp_path: Path):
    import json

    from fairlib.core.budget import _utc_day_key

    ledger = tmp_path / "day.json"
    budget = _ledger_budget(ledger)
    ledger.write_text(json.dumps({_utc_day_key(): -100.0}), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="negative"):
        asyncio.run(budget.reserve_before_call(0.1))
    with pytest.raises(ConfigurationError, match="negative"):
        _ledger_budget(ledger)
    assert budget.reserved_usd == 0.0


def test_reserved_is_exactly_zero_once_every_reservation_is_handed_back():
    """Reservations settled in another order than they were made leave no residue."""
    budget = CostBudget()
    for estimate in (0.1, 0.2, 0.3):
        asyncio.run(budget.reserve_before_call(estimate))
    asyncio.run(budget.release_reservation(0.3))
    # Holds still open are never snapped away: 0.3 of them is left here.
    assert budget.reserved_usd == pytest.approx(0.3)
    asyncio.run(budget.consume_reservation(0.1, None))
    assert budget.reserved_usd == pytest.approx(0.2)
    asyncio.run(budget.release_reservation(0.2))
    assert budget.reserved_usd == 0.0


@pytest.mark.parametrize(
    ("left_open", "reserved"),
    [(9e-13, 0.0), (1.1e-12, 1.1e-12)],
    ids=["below-tolerance-snaps", "above-tolerance-kept"],
)
def test_reserved_snaps_to_zero_only_below_the_hold_tolerance(left_open, reserved):
    budget = CostBudget()
    asyncio.run(budget.reserve_before_call(1e-6))
    asyncio.run(budget.reserve_before_call(left_open))
    asyncio.run(budget.release_reservation(1e-6))
    if reserved == 0.0:
        assert budget.reserved_usd == 0.0
    else:
        assert budget.reserved_usd == pytest.approx(reserved, rel=1e-3)
