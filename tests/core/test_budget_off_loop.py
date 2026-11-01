# <NOT_REVIEWED>
"""The day ledger's read-modify-write runs in a worker thread on the async paths."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List

import pytest

import fairlib.core.budget as budget_module
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    BudgetExceededEvent,
    ModelInvocationEvent,
    StreamSource,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation, resolve_model_identity
from fairlib.core.streaming import consume_model_stream
from fairlib.core.types import ModelCapabilities, ModelDescription

_MESSAGES = [Message.user("hello there")]
# 10 prompt tokens at 0.001 USD each.
_USAGE = Usage(prompt_tokens=10, completion_tokens=0)
_CHARGE = 0.01


def _on_a_loop_thread() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return 4


class _StreamingLLM(AbstractChatModel):
    """Streams one chunk whose usage the stream settles."""

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message.assistant("unused")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message.assistant("streamed", usage=_USAGE)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


def _budget(ledger: Path) -> CostBudget:
    return CostBudget(
        day_usd_ceiling=1000.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        day_ledger_path=ledger,
    )


def _day_total(ledger: Path) -> float:
    """The ledger's day values summed; its reserved keys folded and seq are not days."""
    document = json.loads(ledger.read_text(encoding="utf-8"))
    return sum(v for k, v in document.items() if k not in ("folded", "seq"))


@pytest.fixture
def ledger_writes(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each ledger write ran on a thread that runs an event loop."""
    seen: list[bool] = []
    real = budget_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        seen.append(_on_a_loop_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", recording)
    return seen


async def _one_call(budget: CostBudget) -> None:
    async with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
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


def test_a_sync_invocation_still_charges_the_ledger_on_its_own_thread(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    caller = threading.get_ident()
    threads: list[int] = []
    real_reserve = budget.reserve_before_call

    def recording_reserve(estimated_usd: float) -> float:
        threads.append(threading.get_ident())
        return real_reserve(estimated_usd)

    budget.reserve_before_call = recording_reserve  # type: ignore[method-assign]
    with ModelInvocation(
        None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
    ) as call:
        call.completed(Message.assistant("ok", usage=_USAGE))

    assert threads == [caller]
    assert _day_total(ledger) == pytest.approx(_CHARGE)


def test_a_consumed_stream_writes_the_day_ledger_off_the_event_loop(
    tmp_path: Path, ledger_writes: list[bool]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = _StreamingLLM()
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
    entered = threading.Event()
    proceed = threading.Event()
    real = budget_module.write_text_atomic
    writes: list[str] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        if not writes:
            entered.set()
            proceed.wait(10)
        writes.append(text)
        return real(path, text, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", gated)
    reached_body: list[bool] = []

    async def _call() -> None:
        async with ModelInvocation(
            None, identity=None, messages=_MESSAGES, budget=budget, llm=_StubLLM()
        ):
            reached_body.append(True)

    async def _main() -> None:
        task = asyncio.ensure_future(_call())
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_main())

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
    real = budget_module.write_text_atomic

    def recording(*args: Any, **kwargs: Any) -> Path:
        names.append(threading.current_thread().name)
        return real(*args, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", recording)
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
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        day_ledger_path=tmp_path / "day.json",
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
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
        day_ledger_path=tmp_path / "day.json",
        events=bus,
    )

    async def _crossing() -> int:
        await _one_call(budget)
        return threading.get_ident()

    loop_thread = asyncio.run(_crossing())

    assert threads == [loop_thread]
    assert budget.day_spent_usd == pytest.approx(_CHARGE)


def _gated_first_write(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """Hold the first ledger write until proceed is set; entered marks it started."""
    entered = threading.Event()
    proceed = threading.Event()
    real = budget_module.write_text_atomic
    seen: list[bool] = []

    def gated(path: Any, text: str, **kwargs: Any) -> Path:
        if not seen:
            seen.append(True)
            entered.set()
            proceed.wait(10)
        return real(path, text, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", gated)
    return entered, proceed


def _step_budget(tmp_path: Path) -> CostBudget:
    return _budget(tmp_path / "day.json")


def test_an_undo_that_raises_still_cancels_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from fairlib.core.budget import budget_step_off_loop

    budget = _step_budget(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()

    def step() -> float:
        entered.set()
        proceed.wait(10)
        return 1.0

    def undo(_result: float) -> None:
        raise ConfigurationError("undo refused")

    async def _main() -> bool:
        task = asyncio.ensure_future(budget_step_off_loop(budget, step, undo=undo))
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return task.cancelled()

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        cancelled = asyncio.run(_main())

    assert cancelled
    assert any("undo refused" in r.getMessage() for r in caplog.records)


def test_a_step_that_raises_under_cancellation_is_logged_and_chained(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from fairlib.core.budget import budget_step_off_loop

    budget = _step_budget(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()

    def step() -> float:
        entered.set()
        proceed.wait(10)
        raise ConfigurationError("day ledger corrupt")

    async def _main() -> BaseException:
        task = asyncio.ensure_future(budget_step_off_loop(budget, step))
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        try:
            await task
        except asyncio.CancelledError as exc:
            return exc
        raise AssertionError("the cancellation did not propagate")

    with caplog.at_level(logging.WARNING, logger="fairlib.core.budget"):
        raised = asyncio.run(_main())

    assert isinstance(raised.__cause__, ConfigurationError)
    assert any("day ledger corrupt" in r.getMessage() for r in caplog.records)


def test_a_stream_cancelled_while_its_reserve_runs_hands_the_reservation_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = _StreamingLLM()
    with cost_budget_scope(budget):
        entered, proceed = _gated_first_write(monkeypatch)
        names: list[str] = []
        gated = budget_module.write_text_atomic

        def naming(*args: Any, **kwargs: Any) -> Path:
            names.append(threading.current_thread().name)
            return gated(*args, **kwargs)

        monkeypatch.setattr(budget_module, "write_text_atomic", naming)

        async def _main() -> None:
            task = asyncio.ensure_future(
                consume_model_stream(
                    llm, list(_MESSAGES), events=None, source=StreamSource.PLANNER
                )
            )
            await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            await asyncio.sleep(0)
            proceed.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_main())

        assert budget.reserved_usd == 0.0
        assert _day_total(ledger) == pytest.approx(0.0)
        assert len(names) == 2
        assert _on_the_ledger_thread(names)


class _FailingStreamingLLM(_StreamingLLM):
    """Streams one chunk, then fails before the stream ends."""

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message.assistant("partial")
        raise ConfigurationError("stream broke")


def test_a_failed_stream_releases_its_reservation_on_the_ledger_thread(
    tmp_path: Path, ledger_threads: list[str]
) -> None:
    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    llm = _FailingStreamingLLM()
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
    entered = threading.Event()
    proceed = threading.Event()
    real = budget_module.write_text_atomic
    writes: list[str] = []

    def gated_settle(path: Any, text: str, **kwargs: Any) -> Path:
        writes.append(text)
        if len(writes) == 2:
            entered.set()
            proceed.wait(10)
        return real(path, text, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", gated_settle)

    async def _call() -> None:
        async with ModelInvocation(
            bus.emit,
            identity=resolve_model_identity(_describe),
            messages=_MESSAGES,
            budget=budget,
            llm=_StubLLM(),
        ) as call:
            call.completed(Message.assistant("ok", usage=_USAGE))

    async def _main() -> None:
        task = asyncio.ensure_future(_call())
        await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_main())

    assert _day_total(ledger) == pytest.approx(_CHARGE)
    assert budget.reserved_usd == 0.0
    assert len(events) == 1


def test_an_invocation_inside_a_stream_scope_adopts_the_streams_hold_on_the_ledger_thread(
    tmp_path: Path,
) -> None:
    """The ledger step sees the caller's context: the stream's hold is claimed, charged once."""
    from fairlib.core.model_invocation import (
        StreamBudgetHold,
        request_digest,
        stream_budget_scope,
    )

    ledger = tmp_path / "day.json"
    budget = _budget(ledger)
    usage = Usage(prompt_tokens=4, completion_tokens=0)

    async def _main() -> StreamBudgetHold:
        reserved = budget.reserve_before_model(_StubLLM(), _MESSAGES)
        hold = StreamBudgetHold(budget, reserved, request_digest(_MESSAGES))
        with stream_budget_scope(hold):
            async with ModelInvocation(
                lambda event: None,
                identity=("model", "provider"),
                messages=_MESSAGES,
                budget=budget,
                llm=_StubLLM(),
            ) as call:
                call.completed(Message.assistant("ok", usage=usage))
        return hold

    hold = asyncio.run(_main())

    assert hold.claimed
    assert budget.reserved_usd == 0.0
    assert _day_total(ledger) == pytest.approx(0.004)


def test_budgets_on_one_ledger_path_share_one_ledger_thread(tmp_path: Path) -> None:
    from fairlib.core.budget import budget_step_off_loop

    first = _budget(tmp_path / "day.json")
    second = _budget(tmp_path / "day.json")
    elsewhere = _budget(tmp_path / "other.json")

    async def _threads() -> list[int]:
        return [
            await budget_step_off_loop(budget, threading.get_ident)
            for budget in (first, second, elsewhere, first)
        ]

    on_first, on_second, on_elsewhere, on_first_again = asyncio.run(_threads())

    assert on_first == on_second == on_first_again
    assert on_elsewhere != on_first
