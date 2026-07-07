import asyncio
import time
from unittest.mock import patch

import pytest

from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message
from fairlib.modules.mal.circuit_breaker import (
    BreakerState,
    CircuitBreaker,
    CircuitBreakerRegistry,
    counts_against_breaker,
    maybe_record_breaker_failure,
)
from fairlib.modules.mal.resilience import Resilience


def test_counts_against_breaker_health_kinds_only():
    assert counts_against_breaker(
        DegradedResponse.for_kind(DegradedResponse.Kind.TIMEOUT, "t", provider="x")
    )
    assert not counts_against_breaker(
        DegradedResponse.for_kind(DegradedResponse.Kind.CONTEXT_LENGTH, "c", provider="x")
    )


def test_breaker_opens_after_threshold():
    breaker = CircuitBreaker(failure_threshold=2, window_seconds=60, cooldown_seconds=30)
    breaker.record_failure("demo")
    breaker.record_failure("demo")
    with pytest.raises(DegradedResponse) as tripped:
        breaker.before_call("demo")
    assert tripped.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN


def test_context_length_failures_do_not_open_breaker():
    registry = CircuitBreakerRegistry(failure_threshold=2, window_seconds=60)
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONTEXT_LENGTH, "too long", provider="openai"
    )

    async def fail():
        raise exc

    for _ in range(5):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("openai", fail))

    assert registry.state_of("openai") == BreakerState.CLOSED


def test_breaker_recovers_after_success():
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=0.01)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    time.sleep(0.02)

    async def ok():
        return "ok"

    assert asyncio.run(registry.acall("demo", ok)) == "ok"
    assert registry.state_of("demo").value == "closed"


def test_half_open_allows_only_one_probe():
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=0.01)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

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
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=0.05)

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
    assert registry.state_of("demo") == BreakerState.OPEN

    with pytest.raises(DegradedResponse) as tripped:
        asyncio.run(registry.acall("demo", probe_fail))
    assert tripped.value.kind == DegradedResponse.Kind.CIRCUIT_OPEN


def test_failures_age_out_of_window():
    registry = CircuitBreakerRegistry(failure_threshold=3, window_seconds=0.05, cooldown_seconds=1.0)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

    async def fail():
        raise exc

    for _ in range(2):
        with pytest.raises(DegradedResponse):
            asyncio.run(registry.acall("demo", fail))

    time.sleep(0.06)

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    assert registry.state_of("demo") == BreakerState.CLOSED


def test_per_provider_isolation():
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=30)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="openai")

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("openai", fail))

    assert registry.state_of("openai") == BreakerState.OPEN
    assert registry.state_of("ollama") == BreakerState.CLOSED


def test_circuit_open_carries_retry_after():
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=0.5)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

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
    registry = CircuitBreakerRegistry(failure_threshold=3, window_seconds=60, cooldown_seconds=30)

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

    assert registry.state_of("demo") == BreakerState.OPEN


def test_state_change_listener():
    events = []
    registry = CircuitBreakerRegistry(
        failure_threshold=1,
        cooldown_seconds=0.01,
        on_state_change=lambda p, old, new, count: events.append((p, old, new, count)),
    )
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

    async def fail():
        raise exc

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))

    assert any(e[2] == BreakerState.OPEN for e in events)


@pytest.mark.asyncio
async def test_half_open_probe_cancelled_releases_slot():
    registry = CircuitBreakerRegistry(failure_threshold=1, cooldown_seconds=0.01)
    exc = DegradedResponse.for_kind(DegradedResponse.Kind.SERVER_ERROR, "fail", provider="demo")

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
async def test_invoke_async_wait_for_timeout_records_failure():
    registry = CircuitBreakerRegistry(failure_threshold=2, window_seconds=60)
    resilience = Resilience(provider="test", timeout=0.05, breaker=registry)

    async def slow():
        await asyncio.sleep(1.0)
        return Message(role="assistant", content="hi")

    with pytest.raises(DegradedResponse) as tripped:
        await resilience.invoke_async(slow)
    assert tripped.value.kind == DegradedResponse.Kind.TIMEOUT
    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_invoke_async_transport_timeout_records_once_via_acall():
    registry = CircuitBreakerRegistry(failure_threshold=2, window_seconds=60)
    resilience = Resilience(provider="test", timeout=120.0, breaker=registry)

    async def transport_timeout():
        raise DegradedResponse.for_kind(
            DegradedResponse.Kind.TIMEOUT,
            "upstream timed out at deadline",
            provider="test",
        )

    with pytest.raises(DegradedResponse):
        await resilience.invoke_async(transport_timeout)

    breaker = registry.get("test")
    assert len(breaker._failure_times) == 1


@pytest.mark.asyncio
async def test_disabled_registry_skips_breaker():
    from fairlib.modules.mal.circuit_breaker import _PassthroughRegistry

    with patch(
        "fairlib.modules.mal.resilience.build_breaker_registry",
        return_value=_PassthroughRegistry(),
    ):
        resilience = Resilience(provider="test", timeout=1.0)

        async def ok():
            return Message(role="assistant", content="hi")

        msg = await resilience.invoke_async(ok)
        assert msg.content == "hi"


def test_concurrent_interleaving_does_not_double_count():
    """Deterministic interleaving from auswein7 round-2 NEW-2 PoC."""
    breaker = CircuitBreakerRegistry(failure_threshold=10, window_seconds=60).get("test")
    exc = DegradedResponse.for_kind(
        DegradedResponse.Kind.SERVER_ERROR, "fail", provider="test"
    )

    breaker.before_call("test")
    maybe_record_breaker_failure(breaker, "test", exc)
    breaker.before_call("test")
    maybe_record_breaker_failure(breaker, "test", exc)

    assert len(breaker._failure_times) == 1


def test_half_open_recovery_clears_failure_window():
    registry = CircuitBreakerRegistry(failure_threshold=3, cooldown_seconds=0.01)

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
    assert registry.state_of("demo") == BreakerState.CLOSED
    assert len(registry.get("demo")._failure_times) == 0

    with pytest.raises(DegradedResponse):
        asyncio.run(registry.acall("demo", fail))
    assert registry.state_of("demo") == BreakerState.CLOSED


@pytest.mark.asyncio
async def test_stream_async_chunk_timeout_counts_once():
    registry = CircuitBreakerRegistry(failure_threshold=10, window_seconds=60)
    resilience = Resilience(provider="test", timeout=0.05, breaker=registry)

    async def stalling_stream():
        yield Message(role="assistant", content="chunk1")
        await asyncio.sleep(1.0)
        yield Message(role="assistant", content="chunk2")

    with pytest.raises(DegradedResponse):
        async for _ in resilience.stream_async(stalling_stream):
            pass

    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_stream_async_midstream_failure_counts_once():
    registry = CircuitBreakerRegistry(failure_threshold=10, window_seconds=60)
    resilience = Resilience(provider="test", timeout=None, breaker=registry)
    fail = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION, "conn", provider="test"
    )

    async def failing_stream():
        yield Message(role="assistant", content="chunk1")
        raise fail

    with pytest.raises(DegradedResponse):
        async for _ in resilience.stream_async(failing_stream):
            pass

    assert len(registry.get("test")._failure_times) == 1


@pytest.mark.asyncio
async def test_stream_async_success_on_stop_iteration():
    registry = CircuitBreakerRegistry(failure_threshold=1, window_seconds=60)
    resilience = Resilience(provider="test", timeout=None, breaker=registry)

    async def ok_stream():
        yield Message(role="assistant", content="only")

    chunks = []
    async for chunk in resilience.stream_async(ok_stream):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert registry.state_of("test") == BreakerState.CLOSED
