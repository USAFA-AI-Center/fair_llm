# <NOT_REVIEWED>
"""A budget's steps are coroutines, and a file ledger's work runs off the event loop."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

import fairlib.core.budget as budget_module
import fairlib.core.file_cost_ledger as ledger_module
from fairlib.conformance.partners import MinimalCostLedger
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    BudgetExceededEvent,
    ModelInvocationEvent,
    StreamSource,
)
from fairlib.core.file_cost_ledger import FileCostLedger
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import TextDelta
from fairlib.core.model_invocation import ModelInvocation, resolve_model_identity
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelDescription
from tests.core.ledger_gate import gated_ledger_write
from tests.fake_adapter import FakeAdapter

_MESSAGES = [Message.user("hello there")]
# 10 prompt tokens at 0.001 USD each.
_USAGE = Usage(prompt_tokens=10, completion_tokens=0)
_CHARGE = 0.01
_TWICE_THE_USAGE = Usage(prompt_tokens=20, completion_tokens=0)
_BOUND_SECONDS = 10


def _on_a_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _FourTokens(FakeAdapter):
    def estimate_token_count(self, text: str) -> int:
        return 4


def _budget_on(held: FileCostLedger) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=1000.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        ledger=held,
    )


def _budget(ledger: Path) -> CostBudget:
    return _budget_on(FileCostLedger(ledger))


def _day_total(ledger: Path) -> float:
    """The ledger's day values summed; its reserved keys folded and seq are not days."""
    document = json.loads(ledger.read_text(encoding="utf-8"))
    return sum(v for k, v in document.items() if k not in ("folded", "seq"))


@pytest.fixture
def ledger_writes(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each ledger write ran on a thread that runs an event loop."""
    seen: list[bool] = []
    real = ledger_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        seen.append(_on_a_loop_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", recording)
    return seen


async def _cancel_in_the_gate(
    task: asyncio.Future[Any], entered: threading.Event, proceed: threading.Event
) -> None:
    """Cancel task once its step has reached the gate, then let the step finish."""
    assert await asyncio.to_thread(entered.wait, _BOUND_SECONDS)
    task.cancel()
    await asyncio.sleep(0)
    proceed.set()


async def _one_call(budget: CostBudget) -> None:
    async with ModelInvocation(
        None,
        identity=None,
        messages=_MESSAGES,
        budget=budget,
        llm=ChatModel(_FourTokens()),
    ) as call:
        call.completed(Message.assistant("ok", usage=_USAGE))


def test_an_async_invocation_writes_the_day_ledger_off_the_event_loop(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    asyncio.run(_one_call(budget))

    assert len(ledger_writes) >= 2
    assert not any(ledger_writes)
    assert _day_total(ledger) == pytest.approx(_CHARGE)
    assert budget.reserved_usd == 0.0


def test_a_consumed_stream_writes_the_day_ledger_off_the_event_loop(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = ChatModel(FakeAdapter(Message.assistant("streamed", usage=_USAGE)))
    with cost_budget_scope(budget):
        result = asyncio.run(
            consume_model_stream(
                llm, list(_MESSAGES), events=None, source=StreamSource.PLANNER
            )
        )

        assert result.text == "streamed"
        assert len(ledger_writes) >= 2
        assert not any(ledger_writes)
        assert _day_total(ledger) == pytest.approx(_CHARGE)
        assert budget.reserved_usd == 0.0


def test_concurrent_async_charges_from_two_budgets_on_one_ledger_lose_no_update(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "day.json"
    first, second = _budget(ledger), _budget(ledger)

    async def _many() -> None:
        await asyncio.gather(
            *(_one_call(first if index % 2 else second) for index in range(24))
        )

    asyncio.run(_many())

    assert first._pending_day_deltas == {} and second._pending_day_deltas == {}
    assert _day_total(ledger) == pytest.approx(24 * _CHARGE)
    assert first.reserved_usd == 0.0 and second.reserved_usd == 0.0
    assert first.session_spent_usd + second.session_spent_usd == pytest.approx(
        24 * _CHARGE
    )


def test_a_call_cancelled_while_its_reserve_runs_hands_the_reservation_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    entered, proceed = gated_ledger_write(monkeypatch)
    reached_body: list[bool] = []

    async def _call() -> None:
        async with ModelInvocation(
            None,
            identity=None,
            messages=_MESSAGES,
            budget=budget,
            llm=ChatModel(_FourTokens()),
        ):
            reached_body.append(True)

    async def _main() -> None:
        task = asyncio.ensure_future(_call())
        await _cancel_in_the_gate(task, entered, proceed)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND_SECONDS)

    asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))

    assert reached_body == []
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.0)


def _describe() -> ModelDescription:
    return ModelDescription(
        adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
    )


@pytest.fixture
def ledger_threads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of the thread each ledger write ran on."""
    names: list[str] = []
    real = ledger_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        names.append(threading.current_thread().name)
        return real(*args, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", recording)
    return names


def _on_the_ledger_thread(names: list[str]) -> bool:
    return bool(names) and all(name.startswith("fairlib-day-ledger") for name in names)


def test_async_ledger_steps_run_on_the_day_ledger_thread(
    tmp_path: Path, ledger_threads: list[str]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    asyncio.run(_one_call(budget))

    assert len(ledger_threads) == 2
    assert _on_the_ledger_thread(ledger_threads)


def test_a_refused_async_reserve_publishes_its_event_on_the_loop_thread_first(
    tmp_path: Path,
) -> None:
    bus = AgentEventBus()
    order: list[str] = []
    threads: list[int] = []

    def on_exceeded(event: BudgetExceededEvent) -> None:
        order.append("event")
        threads.append(threading.get_ident())

    bus.subscribe(BudgetExceededEvent, on_exceeded)
    budget = CostBudget(
        day_usd_ceiling=0.003,
        pricing=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        ledger=FileCostLedger(tmp_path / "day.json"),
        events=bus,
    )

    async def _refused() -> int:
        try:
            await _one_call(budget)
        except BudgetExceededError:
            order.append("error")
        return threading.get_ident()

    loop_thread = asyncio.run(_refused())

    assert order == ["event", "error"]
    assert threads == [loop_thread]


def test_an_async_settle_that_crosses_publishes_its_event_on_the_loop_thread(
    tmp_path: Path,
) -> None:
    bus = AgentEventBus()
    threads: list[int] = []
    bus.subscribe(
        BudgetExceededEvent, lambda event: threads.append(threading.get_ident())
    )
    # The estimate (0.004) fits; the settled usage (0.01) crosses.
    budget = CostBudget(
        day_usd_ceiling=0.005,
        pricing=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        ledger=FileCostLedger(tmp_path / "day.json"),
        events=bus,
    )

    async def _crossing() -> int:
        await _one_call(budget)
        return threading.get_ident()

    loop_thread = asyncio.run(_crossing())

    assert threads == [loop_thread]
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(_CHARGE)


def test_a_hand_back_that_fails_still_cancels_warns_and_marks_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    entered = threading.Event()
    proceed = threading.Event()
    real = ledger_module.write_text_atomic

    def corrupting(path: Any, text: str, **kwargs: Any) -> Path:
        entered.set()
        proceed.wait(_BOUND_SECONDS)
        written = real(path, text, **kwargs)
        ledger.write_text("{not json", encoding="utf-8")
        return written

    monkeypatch.setattr(ledger_module, "write_text_atomic", corrupting)

    async def _main() -> bool:
        task = asyncio.ensure_future(budget.reserve_before_call(_CHARGE))
        await _cancel_in_the_gate(task, entered, proceed)
        await asyncio.wait({task}, timeout=_BOUND_SECONDS)
        return task.cancelled()

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        cancelled = asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))

    assert cancelled
    assert "CostBudget release failed; marking ledger unusable" in caplog.text
    assert budget.reserved_usd == 0.0
    with pytest.raises(ConfigurationError, match="repaired"):
        asyncio.run(budget.reserve_before_call(0.0))


def test_a_step_that_raises_under_cancellation_is_logged_and_chained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    held = FileCostLedger(tmp_path / "day.json")
    budget = _budget_on(held)
    entered = threading.Event()
    proceed = threading.Event()

    async def step(day: str, usd: float, ceiling: float) -> float:
        entered.set()
        try:
            await asyncio.to_thread(proceed.wait, _BOUND_SECONDS)
        except asyncio.CancelledError:
            pass
        raise ConfigurationError("day ledger corrupt")

    monkeypatch.setattr(held, "reserve", step)

    async def _main() -> BaseException:
        task = asyncio.ensure_future(budget.reserve_before_call(_CHARGE))
        await _cancel_in_the_gate(task, entered, proceed)
        try:
            await asyncio.wait_for(task, _BOUND_SECONDS)
        except asyncio.CancelledError as exc:
            return exc
        raise AssertionError("the cancellation did not propagate")

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        raised = asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))

    assert isinstance(raised.__cause__, ConfigurationError)
    assert any("day ledger corrupt" in r.getMessage() for r in caplog.records)


def test_a_stream_cancelled_while_its_reserve_runs_hands_the_reservation_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = ChatModel(FakeAdapter(Message.assistant("streamed", usage=_USAGE)))
    with cost_budget_scope(budget):
        entered, proceed = gated_ledger_write(monkeypatch)
        names: list[str] = []
        gated = ledger_module.write_text_atomic

        def naming(*args: Any, **kwargs: Any) -> Path:
            names.append(threading.current_thread().name)
            return gated(*args, **kwargs)

        monkeypatch.setattr(ledger_module, "write_text_atomic", naming)

        async def _main() -> None:
            task = asyncio.ensure_future(
                consume_model_stream(
                    llm, list(_MESSAGES), events=None, source=StreamSource.PLANNER
                )
            )
            await _cancel_in_the_gate(task, entered, proceed)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, _BOUND_SECONDS)

        asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))

        assert budget.reserved_usd == 0.0
        assert _day_total(ledger) == pytest.approx(0.0)
        assert len(names) == 2
        assert _on_the_ledger_thread(names)


def test_a_failed_stream_releases_its_reservation_on_the_ledger_thread(
    tmp_path: Path, ledger_threads: list[str]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = ChatModel(
        FakeAdapter((TextDelta("partial"), ConfigurationError("stream broke")))
    )
    with cost_budget_scope(budget):
        with pytest.raises(ConfigurationError, match="stream broke"):
            asyncio.run(
                consume_model_stream(
                    llm, list(_MESSAGES), events=None, source=StreamSource.PLANNER
                )
            )

        # The reserve wrote a positive hold and the release wrote it back.
        assert len(ledger_threads) == 2
        assert _on_the_ledger_thread(ledger_threads)
        assert budget.reserved_usd == 0.0
        assert _day_total(ledger) == pytest.approx(0.0)


def test_a_cancellation_during_exit_still_settles_and_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    bus = AgentEventBus()
    events: list[ModelInvocationEvent] = []
    bus.subscribe(ModelInvocationEvent, events.append)
    entered, proceed = gated_ledger_write(monkeypatch, at=2)

    async def _call() -> None:
        async with ModelInvocation(
            bus.emit,
            identity=resolve_model_identity(_describe),
            messages=_MESSAGES,
            budget=budget,
            llm=ChatModel(_FourTokens()),
        ) as call:
            call.completed(Message.assistant("ok", usage=_USAGE))

    async def _main() -> None:
        task = asyncio.ensure_future(_call())
        await _cancel_in_the_gate(task, entered, proceed)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND_SECONDS)

    asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))

    assert _day_total(ledger) == pytest.approx(_CHARGE)
    assert budget.reserved_usd == 0.0
    assert len(events) == 1


def test_budgets_on_one_ledger_path_share_one_ledger_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _budget(tmp_path / "day.json")
    second = _budget(tmp_path / "day.json")
    elsewhere = _budget(tmp_path / "other.json")
    threads: list[int] = []
    real = ledger_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", recording)

    for budget in (first, second, elsewhere, first):
        asyncio.run(budget.settle_usd(_CHARGE))

    on_first, on_second, on_elsewhere, on_first_again = threads
    assert on_first == on_second == on_first_again
    assert on_elsewhere != on_first


_LEDGER_STEPS = [
    "reserve_before_call",
    "reserve_before_model",
    "gate_before_call",
    "gate_before_model",
    "release_reservation",
    "settle_usage",
    "consume_reservation",
    "settle_usd",
    "day_spent_usd",
    "cost_usd",
    "estimate_call_usd",
]
_MEMORY_MEMBERS = [
    "is_unbounded",
    "attach",
    "from_settings",
]


@pytest.mark.parametrize("name", _LEDGER_STEPS)
def test_a_member_that_can_touch_the_ledger_is_a_coroutine_function(name: str) -> None:
    assert inspect.iscoroutinefunction(getattr(CostBudget, name))


@pytest.mark.parametrize("name", _MEMORY_MEMBERS)
def test_a_member_that_stays_in_memory_is_plain(name: str) -> None:
    assert not inspect.iscoroutinefunction(getattr(CostBudget, name))


@pytest.mark.parametrize("name", ["session_spent_usd", "reserved_usd"])
def test_a_figure_read_from_memory_is_a_plain_property(name: str) -> None:
    assert isinstance(inspect.getattr_static(CostBudget, name), property)


def _on_two_loops(first: Any, second: Any) -> None:
    """Run two coroutine functions, each on its own loop in its own thread.

    Starting them together does not put them in flight together: a test that needs
    that meets inside a step. A failure on either thread is raised here.
    """
    failures: list[BaseException] = []

    def run(main: Any) -> None:
        try:
            asyncio.run(asyncio.wait_for(main(), 60))
        except BaseException as exc:  # noqa: BLE001 - reported on the test's thread
            failures.append(exc)

    threads = [
        threading.Thread(target=run, args=(main,), daemon=True)
        for main in (first, second)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90)
    assert not any(thread.is_alive() for thread in threads)
    if failures:
        raise failures[0]


def _queued_on_the_ledger_thread(
    monkeypatch: pytest.MonkeyPatch,
    held: FileCostLedger,
    after_each: Callable[[], None] = lambda: None,
) -> list[int]:
    """The thread that queued each step on held's ledger thread, as they are queued."""
    executor = held._ledger_lane().executor
    real = executor.submit
    queued_by: list[int] = []

    def submit(*args: Any, **kwargs: Any) -> Any:
        future = real(*args, **kwargs)
        queued_by.append(threading.get_ident())
        after_each()
        return future

    monkeypatch.setattr(executor, "submit", submit)
    return queued_by


def _meet_on_the_ledger_thread(
    monkeypatch: pytest.MonkeyPatch, held: FileCostLedger
) -> list[bool]:
    """Hold the first ledger write until a second thread has queued a step behind it.

    The thread runs one step at a time, so a step there cannot wait for the other
    loop's step. The list returned receives whether the second step was queued.
    """
    both_queued = threading.Event()

    def on_queued() -> None:
        if len(set(queued_by)) == 2:
            both_queued.set()

    queued_by = _queued_on_the_ledger_thread(monkeypatch, held, on_queued)
    real = ledger_module.write_text_atomic
    met: list[bool] = []

    def held(path: Any, text: str, **kwargs: Any) -> Path:
        if not met:
            met.append(both_queued.wait(_BOUND_SECONDS))
        return real(path, text, **kwargs)

    monkeypatch.setattr(ledger_module, "write_text_atomic", held)
    return met


def _meet_inside_a_reserve(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Hold each thread's first reserve, inside the ledger call, until the other's is too.

    With no ledger a step runs on its loop's thread, so the two can wait for each
    other, and a lock held across a ledger call keeps them apart. The list returned
    receives, per thread, whether they met.
    """
    barrier = threading.Barrier(2, timeout=_BOUND_SECONDS)
    real = budget_module._ProcessLedger.reserve
    seen: set[int] = set()
    met: list[bool] = []

    async def meeting(
        self: Any, day: str, usd: float, ceiling: float
    ) -> Optional[float]:
        thread = threading.get_ident()
        if thread not in seen:
            seen.add(thread)
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                met.append(False)
            else:
                met.append(True)
        return await real(self, day, usd, ceiling)

    monkeypatch.setattr(budget_module._ProcessLedger, "reserve", meeting)
    return met


async def _charge_many(budget: CostBudget, count: int) -> None:
    async def charge() -> None:
        amount = await budget.reserve_before_call(_CHARGE)
        await budget.consume_reservation(amount, None)

    await asyncio.gather(*(charge() for _ in range(count)))


@pytest.mark.parametrize("with_ledger", [True, False], ids=["ledger", "no_ledger"])
def test_two_event_loops_charge_one_budget_and_lose_no_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_ledger: bool
) -> None:
    ledger = tmp_path / "day.json"
    held = FileCostLedger(ledger)
    budget = CostBudget(
        day_usd_ceiling=1000.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=held if with_ledger else None,
    )
    met = (
        _meet_on_the_ledger_thread(monkeypatch, held)
        if with_ledger
        else _meet_inside_a_reserve(monkeypatch)
    )

    _on_two_loops(lambda: _charge_many(budget, 12), lambda: _charge_many(budget, 12))

    assert met == ([True] if with_ledger else [True, True])
    assert budget.session_spent_usd == pytest.approx(24 * _CHARGE)
    assert budget.reserved_usd == 0.0
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(24 * _CHARGE)
    if with_ledger:
        assert _day_total(ledger) == pytest.approx(24 * _CHARGE)


def test_two_budgets_on_one_ledger_path_on_two_event_loops_lose_no_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    held = FileCostLedger(ledger)
    first, second = _budget_on(held), _budget(ledger)
    met = _meet_on_the_ledger_thread(monkeypatch, held)

    _on_two_loops(lambda: _charge_many(first, 12), lambda: _charge_many(second, 12))

    assert met == [True]
    assert first.reserved_usd == 0.0 and second.reserved_usd == 0.0
    assert first.session_spent_usd == pytest.approx(12 * _CHARGE)
    assert second.session_spent_usd == pytest.approx(12 * _CHARGE)
    assert first._pending_day_deltas == {} and second._pending_day_deltas == {}
    assert _day_total(ledger) == pytest.approx(24 * _CHARGE)


def test_a_refusal_on_a_second_loop_publishes_on_that_loops_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other loop has one step ahead of the refusal and one behind it."""
    bus = AgentEventBus()
    published_on: list[int] = []
    bus.subscribe(
        BudgetExceededEvent, lambda event: published_on.append(threading.get_ident())
    )
    held = FileCostLedger(tmp_path / "day.json")
    budget = CostBudget(
        day_usd_ceiling=1.0,
        pricing=CostRates(usd_per_prompt_token=0.001),
        ledger=held,
        events=bus,
    )
    ahead_held, ahead_may_end = gated_ledger_write(monkeypatch)
    refusal_queued = threading.Event()
    behind_queued = threading.Event()

    def on_queued() -> None:
        (refusal_queued if len(queued_by) == 2 else behind_queued).set()

    queued_by = _queued_on_the_ledger_thread(monkeypatch, held, on_queued)
    threads: dict[str, int] = {}

    async def refused() -> None:
        threads["refused"] = threading.get_ident()
        assert await asyncio.to_thread(ahead_held.wait, _BOUND_SECONDS)
        with pytest.raises(BudgetExceededError):
            await budget.reserve_before_call(100.0)

    async def other() -> None:
        threads["other"] = threading.get_ident()
        ahead = asyncio.ensure_future(budget.reserve_before_call(_CHARGE))
        assert await asyncio.to_thread(refusal_queued.wait, _BOUND_SECONDS)
        behind = asyncio.ensure_future(budget.settle_usd(_CHARGE))
        assert await asyncio.to_thread(behind_queued.wait, _BOUND_SECONDS)
        ahead_may_end.set()
        await asyncio.gather(ahead, behind)

    _on_two_loops(refused, other)

    assert queued_by == [threads["other"], threads["refused"], threads["other"]]
    assert published_on == [threads["refused"]]


def _cancel_while_writing(
    monkeypatch: pytest.MonkeyPatch, start_step: Any
) -> asyncio.Future[Any]:
    """Run start_step to its first ledger write, cancel it there, let it finish."""
    entered, proceed = gated_ledger_write(monkeypatch)

    async def _main() -> asyncio.Future[Any]:
        task = asyncio.ensure_future(start_step())
        await _cancel_in_the_gate(task, entered, proceed)
        await asyncio.wait({task}, timeout=_BOUND_SECONDS)
        return task

    return asyncio.run(asyncio.wait_for(_main(), _BOUND_SECONDS * 2))


@pytest.mark.parametrize("entry", ["reserve_before_call", "reserve_before_model"])
def test_a_reserve_cancelled_while_it_writes_hands_its_hold_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    def step() -> Any:
        if entry == "reserve_before_call":
            return budget.reserve_before_call(0.01)
        return budget.reserve_before_model(ChatModel(_FourTokens()), _MESSAGES)

    task = _cancel_while_writing(monkeypatch, step)

    assert task.cancelled()
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.0)


def test_a_consume_cancelled_while_it_writes_charges_once_and_hands_its_hold_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    # The usage charges more than the hold, so the settle has something to write.
    amount = asyncio.run(budget.reserve_before_call(0.004))

    task = _cancel_while_writing(
        monkeypatch, lambda: budget.consume_reservation(amount, _USAGE)
    )

    assert task.cancelled()
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(_CHARGE)
    assert _day_total(ledger) == pytest.approx(_CHARGE)


def test_a_settle_cancelled_while_it_writes_charges_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)

    task = _cancel_while_writing(monkeypatch, lambda: budget.settle_usd(_CHARGE))

    assert task.cancelled()
    assert budget.session_spent_usd == pytest.approx(_CHARGE)
    assert _day_total(ledger) == pytest.approx(_CHARGE)


def test_a_release_cancelled_while_it_writes_hands_its_hold_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    amount = asyncio.run(budget.reserve_before_call(_CHARGE))

    task = _cancel_while_writing(
        monkeypatch, lambda: budget.release_reservation(amount)
    )

    assert task.cancelled()
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "post_call",
    [
        lambda budget, amount: budget.consume_reservation(amount, _TWICE_THE_USAGE),
        lambda budget, amount: budget.release_reservation(amount),
        lambda budget, amount: budget.settle_usd(amount),
        lambda budget, amount: budget.settle_usage(_USAGE),
    ],
    ids=["consume", "release", "settle_usd", "settle_usage"],
)
def test_a_post_call_step_on_a_corrupt_ledger_keeps_the_caller_and_the_next_reserve_refuses(
    tmp_path: Path, post_call: Any, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    amount = asyncio.run(budget.reserve_before_call(_CHARGE))
    ledger.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        asyncio.run(post_call(budget, amount))

    assert "marking ledger unusable" in caplog.text
    with pytest.raises(ConfigurationError, match="repaired"):
        asyncio.run(budget.reserve_before_call(0.0))


def test_a_bad_amount_is_refused_at_a_post_call_step_and_leaves_the_ledger_usable(
    tmp_path: Path,
) -> None:
    budget = _budget(tmp_path / "day.json")
    with pytest.raises(ConfigurationError, match="finite number"):
        asyncio.run(budget.settle_usd(float("nan")))
    assert asyncio.run(budget.reserve_before_call(0.0)) == 0.0


@pytest.mark.parametrize("with_ledger", [True, False], ids=["ledger", "no_ledger"])
def test_a_usage_that_cannot_be_priced_charges_the_floor_and_leaves_the_ledger_usable(
    tmp_path: Path, with_ledger: bool, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = tmp_path / "day.json"
    budget = CostBudget(
        day_usd_ceiling=1000.0,
        # Both finite, and their product is not.
        pricing=CostRates(usd_per_prompt_token=1e300),
        ledger=FileCostLedger(ledger) if with_ledger else None,
    )
    amount = asyncio.run(budget.reserve_before_call(_CHARGE))

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        asyncio.run(budget.consume_reservation(amount, Usage(prompt_tokens=2**62)))

    assert "charging its floor" in caplog.text
    assert "marking ledger unusable" not in caplog.text
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == _CHARGE
    assert asyncio.run(budget.day_spent_usd()) == _CHARGE
    if with_ledger:
        assert _day_total(ledger) == _CHARGE
    assert asyncio.run(budget.reserve_before_call(_CHARGE)) == _CHARGE


def test_day_spent_reads_the_ledger_off_the_event_loop_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = ["2026-01-01"]
    monkeypatch.setattr(budget_module, "utc_day_key", lambda: day[0])
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    asyncio.run(budget.settle_usd(0.3))
    ledger.write_text(json.dumps({"2026-01-01": 0.3, "2026-01-02": 0.7}))
    reads: list[bool] = []
    real = ledger_module._read_day_spent_unlocked

    def recording(path: Path, day_key: str) -> float:
        reads.append(_on_a_loop_thread())
        return real(path, day_key)

    monkeypatch.setattr(ledger_module, "_read_day_spent_unlocked", recording)

    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(0.3)
    day[0] = "2026-01-02"
    assert asyncio.run(budget.day_spent_usd()) == pytest.approx(0.7)
    assert reads == [False, False]


def test_a_budget_calls_its_ledger_on_the_callers_thread() -> None:
    steps: list[int] = []

    class _Recording(MinimalCostLedger):
        async def apply(self, deltas: Any) -> Any:
            steps.append(threading.get_ident())
            return await super().apply(deltas)

    budget = CostBudget(ledger=_Recording())

    async def _caller() -> int:
        await budget.settle_usd(_CHARGE)
        return threading.get_ident()

    assert steps == [] and [asyncio.run(_caller())] == steps
