"""Regression tests for ACCEPTED actor-critic remediations (PR #193)."""

from __future__ import annotations

import json
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, List

import pytest
from pydantic import BaseModel

from fairlib.core.budget import CostBudget, CostRates
from fairlib.core.config_schemas import BudgetLimits
from fairlib.core.errors import BudgetExceededError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent, StreamSource
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.core.message import Message, Usage
from fairlib.core.model_invocation import ModelInvocation
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.orchestration.ledger import RunResourceLedger
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)


class _StreamLLM(AbstractChatModel):
    """Minimal native streamer that records whether astream was entered."""

    def __init__(self) -> None:
        self.astream_entered = False
        self._cost_budget = None

    def estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)

    def describe_config(self) -> dict:
        return {"model_name": "stream-stub", "provider": "test"}

    def get_model_capabilities(self) -> dict:
        return {"supports_streaming": True}

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content="ok")

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(
            role="assistant",
            content="ok",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
        )

    def stream(self, messages: List[Message], **kwargs: Any):
        yield Message(role="assistant", content="ok")

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        self.astream_entered = True
        yield Message(
            role="assistant",
            content="hello",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        )


def test_gate_uses_full_transported_messages_not_history_only():
    """A1/B8: system+tools estimate must refuse when history-only would pass."""
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
    )
    llm = _StubLLM()
    history = [Message(role="user", content="hi")]
    history_est = budget.estimate_call_usd(llm, history)
    prepared = [
        Message(role="system", content="x" * 20_000),
        Message(role="user", content="hi"),
    ]
    prepared_est = budget.estimate_call_usd(llm, prepared)
    assert history_est < 0.05 < prepared_est
    budget.gate_before_model(llm, history)
    assert budget.reserved_usd == 0.0
    with pytest.raises(BudgetExceededError):
        budget.gate_before_model(llm, prepared)


def test_model_invocation_reserves_exact_messages():
    """A1: ModelInvocation gates on the messages it wraps."""
    bus = AgentEventBus()
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=0.001),
        events=bus,
    )
    llm = _StubLLM()
    messages = [
        Message(role="system", content="x" * 20_000),
        Message(role="user", content="hi"),
    ]
    with pytest.raises(BudgetExceededError):
        with ModelInvocation(
            bus, identity=("stub", "test"), messages=messages, budget=budget, llm=llm
        ):
            pass
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == 0.0


def test_two_reserves_cannot_exceed_ceiling_before_settle():
    """A2: in-flight estimates count against the ceiling."""
    budget = CostBudget(
        session_usd_ceiling=0.15,
        rates=CostRates(usd_per_prompt_token=1.0),
    )
    budget.reserve_before_call(0.1)
    with pytest.raises(BudgetExceededError):
        budget.reserve_before_call(0.1)
    budget.release_reservation(0.1)
    budget.settle_usd(0.1)
    assert budget.session_spent_usd == pytest.approx(0.1)
    assert budget.reserved_usd == 0.0


def test_external_counter_shared_across_capability_clones():
    """A3: worker clones share one run-scoped EXTERNAL counter."""
    parent = BasicSecurityManager(external_call_ceiling=1)
    child = parent.with_capability_bag(None)
    parent.record_external_tool_call()
    assert child.get_external_tool_count() == 1
    with pytest.raises(BudgetExceededError):
        child.check_external_tool_budget(tool_name="x")
    child.begin_run()  # clone must not reset shared counter
    assert parent.get_external_tool_count() == 1


def _worker_settle(path: str, amount: float, barrier: object) -> None:
    barrier.wait()
    budget = CostBudget(
        day_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=Path(path),
    )
    budget.settle_usd(amount)


def test_concurrent_day_ledger_settles_accumulate(tmp_path: Path):
    """A4: multi-process day deltas accumulate under flock."""
    ledger = tmp_path / "day.json"
    barrier = multiprocessing.Barrier(2)
    procs = [
        multiprocessing.Process(target=_worker_settle, args=(str(ledger), 1.5, barrier))
        for _ in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    data = json.loads(ledger.read_text(encoding="utf-8"))
    assert sum(float(v) for v in data.values()) == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_budget_exceeded_in_batch_does_not_cancel_siblings():
    """A5: batch captures EXTERNAL refuse; siblings still return."""
    from fairlib.core.message import Action

    class _Empty(BaseModel):
        pass

    class _Ext(AbstractTool):
        name = "ext"
        description = "e"
        input_schema = _Empty
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL

        async def acall(self, tool_input: _Empty) -> TextResult:
            return TextResult(result="ok")

    class _Read(AbstractTool):
        name = "read"
        description = "r"
        input_schema = _Empty
        output_schema = TextResult
        side_effect = SideEffect.EXTERNAL_READ

        async def acall(self, tool_input: _Empty) -> TextResult:
            return TextResult(result="read-ok")

    security = BasicSecurityManager(external_call_ceiling=1)
    registry = ToolRegistry()
    registry.register_tool(_Ext())
    registry.register_tool(_Read())
    executor = ToolExecutor(registry, security_manager=security)

    results = await executor.aexecute_batch(
        [Action("ext", {}), Action("ext", {}), Action("read", {})]
    )
    assert len(results) == 3
    assert results[0].succeeded is True
    assert results[1].succeeded is False
    assert results[2].succeeded is True


def test_threaded_external_record_never_exceeds_ceiling():
    """A6: concurrent record paths fail closed at the ceiling."""
    security = BasicSecurityManager(external_call_ceiling=1)
    barrier = threading.Barrier(2)
    results: list[int] = []

    def worker() -> None:
        barrier.wait()
        try:
            security.record_external_tool_call()
            results.append(1)
        except BudgetExceededError:
            results.append(0)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [0, 1]
    assert security.get_external_tool_count() == 1


def test_ledger_rejects_budget_kwarg():
    """B6: RunResourceLedger no longer accepts budget= (second USD ledger)."""
    with pytest.raises(TypeError):
        RunResourceLedger("run", budget=object())  # type: ignore[call-arg]


def test_corrupt_ledger_persist_fails_closed(tmp_path: Path):
    """B8: corrupt ledger fails closed with non-zero rates (not zero-rate refuse)."""
    ledger = tmp_path / "day.json"
    ledger.write_text("{not-json", encoding="utf-8")
    before = ledger.read_bytes()
    with pytest.raises(ConfigurationError, match="corrupt|unreadable"):
        CostBudget(
            day_usd_ceiling=5.0,
            rates=CostRates(usd_per_prompt_token=1.0),
            day_ledger_path=ledger,
        )
    assert ledger.read_bytes() == before


def test_finite_ceiling_with_zero_rates_rejected():
    with pytest.raises(ConfigurationError, match="non-zero"):
        CostBudget(session_usd_ceiling=1.0, rates=CostRates())


def test_model_invocation_releases_reservation_after_settle():
    bus = AgentEventBus()
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.02),
        events=bus,
    )
    llm = _StubLLM()
    messages = [Message(role="user", content="hello")]
    with ModelInvocation(
        bus, identity=("stub", "test"), messages=messages, budget=budget, llm=llm
    ) as call:
        assert budget.reserved_usd > 0.0
        call.completed(
            Message(
                role="assistant",
                content="ok",
                usage=Usage(prompt_tokens=10, completion_tokens=5),
            )
        )
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(0.2)


def test_settle_while_reserved_does_not_false_refuse():
    """B2: release-before-settle; next fitting reserve must succeed."""
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=1.0),
    )
    budget.reserve_before_call(0.6)
    budget.release_reservation(0.6)
    budget.settle_usd(0.5)
    budget.reserve_before_call(0.4)
    assert budget.reserved_usd == pytest.approx(0.4)
    assert budget.session_spent_usd == pytest.approx(0.5)


def test_budget_exceeded_emit_does_not_deadlock():
    """B2: subscriber reading reserved_usd under emit must finish quickly."""
    bus = AgentEventBus()
    budget = CostBudget(
        session_usd_ceiling=0.5,
        rates=CostRates(usd_per_prompt_token=1.0),
        events=bus,
    )

    def _read_state(event: BudgetExceededEvent) -> None:
        _ = budget.reserved_usd
        _ = budget.session_spent_usd

    bus.subscribe(BudgetExceededEvent, _read_state)
    started = time.monotonic()
    with pytest.raises(BudgetExceededError):
        budget.reserve_before_call(1.0)
    assert time.monotonic() - started < 2.0


def test_external_emit_does_not_deadlock():
    security = BasicSecurityManager(external_call_ceiling=1)
    bus = AgentEventBus()
    security.bind_event_bus(bus)

    def _read_state(event: BudgetExceededEvent) -> None:
        _ = security.get_external_tool_count()

    bus.subscribe(BudgetExceededEvent, _read_state)
    security.record_external_tool_call()
    started = time.monotonic()
    with pytest.raises(BudgetExceededError):
        security.record_external_tool_call()
    assert time.monotonic() - started < 2.0


def test_ledger_emit_does_not_deadlock():
    bus = AgentEventBus()
    from fairlib.core.events import ResourceLimitCrossedEvent
    from fairlib.core.interfaces.orchestration import RunLimits

    ledger = RunResourceLedger("run", RunLimits(usd_ceiling=1.0), events=bus)

    def _read_state(event: ResourceLimitCrossedEvent) -> None:
        _ = ledger.usd_spent

    bus.subscribe(ResourceLimitCrossedEvent, _read_state)
    started = time.monotonic()
    with pytest.raises(BudgetExceededError):
        ledger.record_usd(1.5)
    assert time.monotonic() - started < 2.0


def _worker_reserve(path: str, amount: float, barrier: object, result: object) -> None:
    barrier.wait()
    budget = CostBudget(
        day_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        day_ledger_path=Path(path),
    )
    try:
        budget.reserve_before_call(amount)
        result.value = 1
    except BudgetExceededError:
        result.value = 0


def test_multiprocess_day_reserve_cannot_overshoot(tmp_path: Path):
    """B3: shared day provisional prevents two reserves over the day ceiling."""
    ledger = tmp_path / "day.json"
    barrier = multiprocessing.Barrier(2)
    results = [multiprocessing.Value("i", -1), multiprocessing.Value("i", -1)]
    procs = [
        multiprocessing.Process(
            target=_worker_reserve, args=(str(ledger), 0.6, barrier, results[i])
        )
        for i in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    assert sorted(r.value for r in results) == [0, 1]


def test_non_numeric_day_ledger_fails_closed(tmp_path: Path):
    """B3: non-numeric day values must not undercount as 0.0."""
    ledger = tmp_path / "day.json"
    from fairlib.core.budget import _utc_day_key

    ledger.write_text(json.dumps({_utc_day_key(): "not-a-number"}), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="non-numeric"):
        CostBudget(
            day_usd_ceiling=5.0,
            rates=CostRates(usd_per_prompt_token=1.0),
            day_ledger_path=ledger,
        )


def test_reattach_does_not_double_settle():
    """B4: re-attach unsubscribes the prior bus subscription."""
    bus_a = AgentEventBus()
    bus_b = AgentEventBus()
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
        events=bus_a,
    )
    budget.attach(bus_b)
    usage = Usage(prompt_tokens=1, completion_tokens=0)
    from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome

    event = ModelInvocationEvent(
        model_name="stub",
        provider="test",
        duration_ms=1.0,
        outcome=ModelInvocationOutcome.COMPLETED,
        request_digest="x",
        message_count=1,
        usage=usage,
    )
    bus_a.emit(event)
    bus_b.emit(event)
    assert budget.session_spent_usd == pytest.approx(1.0)


def test_gate_before_call_is_check_only():
    """B4: gate_* must not leave a reservation hold."""
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=1.0),
    )
    budget.settle_usd(1.0)
    budget.gate_before_call(9.0)
    assert budget.reserved_usd == 0.0
    budget.reserve_before_call(9.0)
    assert budget.reserved_usd == pytest.approx(9.0)


def test_bind_cost_budget_refuses_second_budget():
    """B4: exclusive bind on the model spend slot."""
    llm = _StreamLLM()
    first = CostBudget(
        session_usd_ceiling=10.0, rates=CostRates(usd_per_prompt_token=1.0)
    )
    second = CostBudget(
        session_usd_ceiling=10.0, rates=CostRates(usd_per_prompt_token=1.0)
    )
    llm.bind_cost_budget(first)
    with pytest.raises(ConfigurationError, match="already bound"):
        llm.bind_cost_budget(second)
    llm.bind_cost_budget(None)
    llm.bind_cost_budget(second)


def test_day_ledger_path_in_budget_limits_schema():
    """B7: settings schema exposes day_ledger_path."""
    assert "day_ledger_path" in BudgetLimits.model_fields
    limits = BudgetLimits(day_ledger_path="/tmp/day.json")
    assert limits.day_ledger_path == "/tmp/day.json"


@pytest.mark.asyncio
async def test_consume_model_stream_refuses_before_provider_io():
    """B1: streaming path reserves before astream and never opens transport."""
    llm = _StreamLLM()
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
    )
    llm.bind_cost_budget(budget)
    messages = [
        Message(role="system", content="x" * 20_000),
        Message(role="user", content="hi"),
    ]
    with pytest.raises(BudgetExceededError):
        await consume_model_stream(
            llm, messages, events=None, source=StreamSource.PLANNER
        )
    assert llm.astream_entered is False
    assert budget.reserved_usd == 0.0


@pytest.mark.asyncio
async def test_consume_model_stream_settles_usage():
    """B1: successful native stream settles actual usage."""
    llm = _StreamLLM()
    budget = CostBudget(
        session_usd_ceiling=10.0,
        rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.02),
    )
    llm.bind_cost_budget(budget)
    result = await consume_model_stream(
        llm,
        [Message(role="user", content="hi")],
        events=None,
        source=StreamSource.PLANNER,
    )
    assert result.text == "hello"
    assert budget.reserved_usd == 0.0
    assert budget.session_spent_usd == pytest.approx(0.2)
