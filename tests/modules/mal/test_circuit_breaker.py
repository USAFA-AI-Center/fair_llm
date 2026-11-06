# <NOT_REVIEWED>
import asyncio
import time

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core._circuit_breaker import (
    BreakerState,
    CircuitBreaker,
    CircuitBreakerRegistry,
    counts_against_breaker,
)
from fairlib.core._resilience import Resilience
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.message import Message
from fairlib.core.types import ModelNeeds


def _ignore(event):
    """An emit target for a Resilience whose breaker changes the test does not read."""


def _whole(guard, fn):
    """Await fn under guard, on a whole call's deadline."""
    return guard.invoke_async(fn, call=guard.call(per_wait=False))


def _per_chunk(guard, fn):
    """Read fn's generator under guard, on a stream's deadline."""
    return guard.stream_async(fn, call=guard.call(per_wait=True))


def test_counts_against_breaker_health_kinds_only():
    for kind in (
        DegradedResponse.Kind.CONNECTION,
        DegradedResponse.Kind.TIMEOUT,
        DegradedResponse.Kind.SERVER_ERROR,
        DegradedResponse.Kind.RATE_LIMIT,
    ):
        assert counts_against_breaker(
            DegradedResponse.for_kind(kind, "unhealthy", provider="x")
        ), kind
    assert not counts_against_breaker(
        DegradedResponse.for_kind(
            DegradedResponse.Kind.CONTEXT_LENGTH, "c", provider="x"
        )
    )


def test_breaker_opens_after_threshold():
    breaker = CircuitBreaker(
        failure_threshold=2, window_seconds=60, cooldown_seconds=30
    )
    breaker.record_failure("demo")
    breaker.record_failure("demo")
    with pytest.raises(DegradedResponse) as tripped:
        breaker.before_call("demo")
    assert tripped.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN


def test_context_length_failures_do_not_open_breaker():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=2, window_seconds=60
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONTEXT_LENGTH, "too long", provider="openai"
    )

    async def fail():
        raise exc

    for _ in range(5):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("openai", fail))

    assert registry.get("openai").state == BreakerState.CLOSED


def test_breaker_recovers_after_success():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=0.01
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    time.sleep(0.02)

    async def ok():
        return "ok"

    assert asyncio.run(registry.acall("demo", ok)) == "ok"
    assert registry.get("demo").state.value == "closed"


def test_half_open_allows_only_one_probe():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=0.01
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))
    time.sleep(0.02)

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_probe():
        started.set()
        await release.wait()
        return "ok"

    async def run_concurrent():
        first = asyncio.create_task(registry.acall("demo", slow_probe))
        await started.wait()
        with pytest.raises(DegradedResponse) as blocked:
            await registry.acall("demo", slow_probe)
        assert blocked.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN
        release.set()
        return await first

    assert asyncio.run(run_concurrent()) == "ok"


def test_probe_failure_reopens_with_fresh_cooldown():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=0.05
    )

    async def raise_fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", raise_fail))
    time.sleep(0.06)

    async def probe_fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", probe_fail))
    assert registry.get("demo").state == BreakerState.OPEN

    with pytest.raises(DegradedResponse) as tripped:
        asyncio.run(registry.acall("demo", probe_fail))
    assert tripped.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN


def test_failures_age_out_of_window():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=3, window_seconds=0.05, cooldown_seconds=1.0
    )

    async def fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    for _ in range(2):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("demo", fail))

    time.sleep(0.06)

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    assert registry.get("demo").state == BreakerState.CLOSED


def test_per_provider_isolation():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=30
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="openai"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("openai", fail))

    assert registry.get("openai").state == BreakerState.OPEN
    assert registry.get("ollama").state == BreakerState.CLOSED


def test_circuit_open_carries_retry_after():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=0.5
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    with pytest.raises(DegradedResponse) as tripped:
        asyncio.run(registry.acall("demo", fail))
    assert tripped.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN
    assert tripped.value.retryable is False
    assert tripped.value.retry_after is not None
    assert tripped.value.retry_after > 0


def test_interleaved_success_does_not_reset_failure_window():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=3, window_seconds=60, cooldown_seconds=30
    )

    async def fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    async def ok():
        return 1

    for _ in range(2):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("demo", fail))
        asyncio.run(registry.acall("demo", ok))

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    assert registry.get("demo").state == BreakerState.OPEN


def test_open_straggler_success_does_not_clear_cooldown():
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=30)
    breaker.record_failure("demo")
    assert breaker.state == BreakerState.OPEN
    opened_at = breaker._opened_at
    assert opened_at is not None

    breaker.record_success("demo")

    assert breaker.state == BreakerState.OPEN
    assert breaker._opened_at == opened_at


def test_open_straggler_failure_does_not_extend_cooldown():
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=30)
    breaker.record_failure("demo")
    assert breaker.state == BreakerState.OPEN
    opened_at = breaker._opened_at
    assert opened_at is not None

    breaker.record_failure("demo")

    assert breaker.state == BreakerState.OPEN
    assert breaker._opened_at == opened_at


@pytest.mark.asyncio
async def test_half_open_probe_cancelled_releases_slot():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=0.01
    )
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        await registry.acall("demo", fail)

    await asyncio.sleep(0.02)

    async def slow_probe():
        await asyncio.sleep(0.2)

    task = asyncio.create_task(registry.acall("demo", slow_probe))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async def ok():
        return "ok"

    assert await registry.acall("demo", ok) == "ok"


@pytest.mark.asyncio
async def test_invoke_async_wait_for_timeout_records_failure(breaker_settings):
    breaker_settings(enabled=True, failure_threshold=2, window_seconds=60)
    resilience = Resilience(provider="test", timeout=0.05, emit=_ignore)
    registry = resilience._breaker_registry

    async def slow():
        await asyncio.sleep(1.0)
        return Message.assistant("hi")

    with pytest.raises(DegradedResponse) as tripped:
        await _whole(resilience, slow)
    assert tripped.value.kind == DegradedResponse.Kind.TIMEOUT
    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_invoke_async_transport_timeout_records_once_via_acall(breaker_settings):
    breaker_settings(enabled=True, failure_threshold=2, window_seconds=60)
    resilience = Resilience(provider="test", timeout=120.0, emit=_ignore)
    registry = resilience._breaker_registry

    async def transport_timeout():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.TIMEOUT,
            "upstream timed out at deadline",
            provider="test",
        )

    with pytest.raises(DegradedResponse):
        await _whole(resilience, transport_timeout)

    breaker = registry.get("test")
    assert len(breaker._failure_times) == 1


@pytest.mark.asyncio
async def test_disabled_registry_skips_breaker(breaker_settings):
    breaker_settings(enabled=False)
    resilience = Resilience(provider="test", timeout=1.0, emit=_ignore)
    registry = resilience._breaker_registry

    async def ok():
        return Message.assistant("hi")

    msg = await _whole(resilience, ok)
    assert msg.text == "hi"
    assert registry.get("test").state == BreakerState.CLOSED
    assert len(registry.get("test")._failure_times) == 0


@pytest.mark.asyncio
async def test_bind_event_bus_emits_open_and_closed(breaker_settings):
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BreakerStateChangeEvent

    bus = AgentEventBus()
    events: list = []
    bus.subscribe(BreakerStateChangeEvent, events.append)

    breaker_settings(enabled=True, failure_threshold=1, cooldown_seconds=0.01)
    registry = Resilience(
        provider="openai", timeout=1.0, emit=bus.emit
    )._breaker_registry

    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="openai"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        await registry.acall("openai", fail)

    assert any(e.new_state == "open" for e in events)

    await asyncio.sleep(0.02)

    async def ok():
        return "ok"

    await registry.acall("openai", ok)
    assert any(e.new_state == "closed" for e in events)


def test_state_change_listener_outside_lock_no_deadlock():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=30
    )
    breaker = registry.get("demo")
    reentered = []

    def reenter_listener(provider, old_state, new_state, failure_count):
        reentered.append(True)
        try:
            breaker.before_call(provider)
        except DegradedResponse:
            pass

    registry.add_state_change_listener(reenter_listener)
    breaker.record_failure("demo")
    assert reentered


@pytest.mark.asyncio
async def test_raising_listener_does_not_mask_degraded_response():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=30
    )
    received = []

    def raising_listener(provider, old_state, new_state, failure_count):
        raise RuntimeError("listener boom")

    def collecting_listener(provider, old_state, new_state, failure_count):
        received.append(new_state)

    registry.add_state_change_listener(raising_listener)
    registry.add_state_change_listener(collecting_listener)

    async def fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    with pytest.raises(DegradedResponse) as tripped:
        await registry.acall("demo", fail)

    assert tripped.value.kind == DegradedResponse.Kind.SERVER_ERROR
    assert BreakerState.OPEN in received


@pytest.mark.asyncio
async def test_shared_adapter_different_buses_both_receive_events(breaker_settings):
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BreakerStateChangeEvent

    bus_a = AgentEventBus()
    bus_b = AgentEventBus()
    events_a: list = []
    events_b: list = []
    bus_a.subscribe(BreakerStateChangeEvent, events_a.append)
    bus_b.subscribe(BreakerStateChangeEvent, events_b.append)

    breaker_settings(enabled=True, failure_threshold=1, cooldown_seconds=0.01)
    # The fan-out is the model's: Resilience delivers through the adapter's
    # emit, which reaches every bus bound to the model.
    model = ChatModel(ScriptedAdapter([]))
    model.bind_event_bus(bus_a)
    model.bind_event_bus(bus_b)
    registry = Resilience(
        provider="openai", timeout=1.0, emit=model._emit_event
    )._breaker_registry

    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="openai"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        await registry.acall("openai", fail)

    assert any(e.new_state == "open" for e in events_a)
    assert any(e.new_state == "open" for e in events_b)


@pytest.mark.asyncio
async def test_shared_adapter_same_bus_dedupes_events(breaker_settings):
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BreakerStateChangeEvent

    bus = AgentEventBus()
    events: list = []
    bus.subscribe(BreakerStateChangeEvent, events.append)

    breaker_settings(enabled=True, failure_threshold=1, cooldown_seconds=0.01)
    model = ChatModel(ScriptedAdapter([]))
    model.bind_event_bus(bus)
    model.bind_event_bus(bus)
    registry = Resilience(
        provider="openai", timeout=1.0, emit=model._emit_event
    )._breaker_registry

    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="openai"
    )

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        await registry.acall("openai", fail)

    open_events = [e for e in events if e.new_state == "open"]
    assert len(open_events) == 1


def test_simple_agent_wires_event_bus_to_llm():
    from unittest.mock import MagicMock

    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.core.tool_executor import ToolExecutor
    from fairlib.modules.agent.simple_agent import SimpleAgent
    from fairlib.modules.memory.base import WorkingMemory

    llm = ChatModel(ScriptedAdapter([]))
    llm.bind_event_bus = MagicMock(wraps=llm.bind_event_bus)
    agent = SimpleAgent(
        llm=llm,
        planner=MagicMock(
            spec=AbstractPlanner,
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        ),
        tool_executor=MagicMock(
            spec=ToolExecutor, event_bus=None, security_manager=None
        ),
        memory=WorkingMemory(),
    )
    # The model is bound for each run, not at construction.
    llm.bind_event_bus.assert_not_called()
    assert agent.llm is llm


def test_half_open_recovery_clears_failure_window():
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=3, cooldown_seconds=0.01
    )

    async def fail():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo"
        )

    async def ok():
        return "ok"

    for _ in range(3):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("demo", fail))

    time.sleep(0.02)
    asyncio.run(registry.acall("demo", ok))
    assert registry.get("demo").state == BreakerState.CLOSED
    assert len(registry.get("demo")._failure_times) == 0

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))
    assert registry.get("demo").state == BreakerState.CLOSED


@pytest.mark.asyncio
async def test_stream_async_chunk_timeout_counts_once(breaker_settings):
    breaker_settings(enabled=True, failure_threshold=10, window_seconds=60)
    resilience = Resilience(provider="test", timeout=0.05, emit=_ignore)
    registry = resilience._breaker_registry

    async def stalling_stream():
        yield Message.assistant("chunk1")
        await asyncio.sleep(1.0)
        yield Message.assistant("chunk2")

    with pytest.raises(DegradedResponse):
        async for _ in _per_chunk(resilience, stalling_stream):
            pass

    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_stream_async_midstream_failure_counts_once(breaker_settings):
    breaker_settings(enabled=True, failure_threshold=10, window_seconds=60)
    resilience = Resilience(provider="test", timeout=None, emit=_ignore)
    registry = resilience._breaker_registry
    fail = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION, "conn", provider="test"
    )

    async def failing_stream():
        yield Message.assistant("chunk1")
        raise fail

    with pytest.raises(DegradedResponse):
        async for _ in _per_chunk(resilience, failing_stream):
            pass

    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_stream_async_success_on_stop_iteration(breaker_settings):
    breaker_settings(enabled=True, failure_threshold=1, window_seconds=60)
    resilience = Resilience(provider="test", timeout=None, emit=_ignore)
    registry = resilience._breaker_registry

    async def ok_stream():
        yield Message.assistant("only")

    chunks = []
    async for chunk in _per_chunk(resilience, ok_stream):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert registry.get("test").state == BreakerState.CLOSED


def test_resilience_requires_an_emit_target():
    with pytest.raises(TypeError):
        Resilience(provider="p")  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError, match="requires emit"):
        Resilience(provider="p", emit=None)  # type: ignore[arg-type]


# Each adapter's failure counts at the ChatModel around it, which holds the breaker.
_ADAPTERS = [
    pytest.param("openai", id="openai"),
    pytest.param("anthropic", id="anthropic"),
    pytest.param("gemini", id="gemini"),
    pytest.param("ollama", id="ollama"),
    pytest.param("load_balancer", id="load_balancer"),
    pytest.param("huggingface", id="huggingface"),
]


@pytest.mark.parametrize("provider", _ADAPTERS)
def test_a_model_trips_its_breaker_and_states_it_on_the_bus(provider, breaker_settings):
    """A failed transport call counts, and the change reaches the bound bus."""
    import contextlib
    import importlib
    from unittest.mock import patch

    from fairlib.conformance.model_adapters import ModelScenario
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BreakerStateChangeEvent

    module = importlib.import_module(
        f"tests.modules.mal.conformance.test_{provider}_conformance"
    )
    breaker_settings(enabled=True, failure_threshold=1)
    changes = []
    bus = AgentEventBus()
    bus.subscribe(BreakerStateChangeEvent, changes.append)
    # The load balancer's fake is its client factory.
    served = (
        patch.object(module.lb_module, "new_http_client", module._fake_client)
        if provider == "load_balancer"
        else contextlib.nullcontext()
    )
    with served:
        model = ChatModel(module._make(ModelScenario.TRANSIENT_FAILURE))
        model.bind_event_bus(bus)
        with pytest.raises(DegradedResponse) as first:
            asyncio.run(asyncio.wait_for(model.ainvoke([Message.user("hi")]), 5))
        assert first.value.kind is not DegradedResponse.Kind.CIRCUIT_OPEN
        assert [(c.old_state, c.new_state) for c in changes] == [("closed", "open")]
        with pytest.raises(DegradedResponse) as second:
            asyncio.run(asyncio.wait_for(model.ainvoke([Message.user("hi")]), 5))
        assert second.value.kind is DegradedResponse.Kind.CIRCUIT_OPEN
