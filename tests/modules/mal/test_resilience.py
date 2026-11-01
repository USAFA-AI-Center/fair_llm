# <NOT_REVIEWED>
"""Tests for the MAL resilience layer (wall-clock timeout helpers)."""

import asyncio
import logging
import math
import time

import pytest

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.message import Message
from fairlib.modules.mal.resilience import Resilience, log_breaker_change, retyped


def _ignore(event):
    """An emit target for a Resilience whose breaker changes the test does not read."""


class TestNormalizeTimeout:
    def test_none_is_the_unbounded_default(self):
        assert Resilience.normalize_timeout(None) is None

    def test_positive_numbers_become_float_seconds(self):
        assert Resilience.normalize_timeout(120) == 120.0
        assert Resilience.normalize_timeout(0.5) == 0.5

    def test_numeric_string_from_config_is_accepted(self):
        assert Resilience.normalize_timeout("120") == 120.0

    @pytest.mark.parametrize("bad", [0, -1, -0.5, float("nan"), "abc", object()])
    def test_invalid_values_rejected_with_typed_error(self, bad):
        with pytest.raises(ConfigurationError):
            Resilience.normalize_timeout(bad)

    def test_nan_string_rejected(self):
        with pytest.raises(ConfigurationError):
            Resilience.normalize_timeout("nan")
        assert math.isnan(float("nan"))


class TestResilienceConstruction:
    def test_timeout_off_by_default(self):
        assert Resilience(provider="test", emit=_ignore).timeout is None

    def test_member_timeout_is_normalized(self):
        assert Resilience(provider="test", timeout="30", emit=_ignore).timeout == 30.0

    def test_invalid_timeout_rejected_at_construction(self):
        with pytest.raises(ConfigurationError):
            Resilience(provider="test", timeout=0, emit=_ignore)


class TestInvokeAsync:
    @pytest.mark.asyncio
    async def test_completes_within_timeout(self):
        async def ok():
            return Message.assistant("hi")

        result = await Resilience(
            provider="test", timeout=1.0, emit=_ignore
        ).invoke_async(ok)
        assert result.text == "hi"

    @pytest.mark.asyncio
    async def test_unblocks_at_deadline_not_at_hang_duration(self):
        # The elapsed-time assertion that matters: the caller must be
        # released near the configured timeout, not after the full hang.
        async def hang():
            await asyncio.sleep(5)
            return Message.assistant("never")

        start = time.monotonic()
        with pytest.raises(DegradedResponse) as exc:
            await Resilience(provider="test", timeout=0.2, emit=_ignore).invoke_async(
                hang
            )
        elapsed = time.monotonic() - start

        assert exc.value.kind == DegradedResponse.Kind.TIMEOUT
        assert "wall-clock deadline" in str(exc.value)
        assert elapsed < 1.0, f"caller blocked {elapsed:.2f}s for a 0.2s deadline"

    @pytest.mark.asyncio
    async def test_inner_timeout_error_not_blamed_on_deadline(self):
        # A TimeoutError raised BY the wrapped call (unified with the
        # builtin on Python 3.11+) must not be reported as the wall-clock
        # deadline when the budget was clearly not consumed.
        async def fails_fast():
            raise TimeoutError("upstream socket timed out after 2s")

        with pytest.raises(DegradedResponse) as exc:
            await Resilience(provider="test", timeout=120.0, emit=_ignore).invoke_async(
                fails_fast
            )

        assert exc.value.kind == DegradedResponse.Kind.TIMEOUT
        assert "wall-clock deadline" not in str(exc.value)

    @pytest.mark.asyncio
    async def test_timeout_none_runs_unbounded(self):
        async def ok():
            return Message.assistant("unbounded")

        result = await Resilience(
            provider="test", timeout=None, emit=_ignore
        ).invoke_async(ok)
        assert result.text == "unbounded"


class TestStreamAsync:
    @pytest.mark.asyncio
    async def test_chunks_yielded_incrementally_with_no_aggregate_cap(self):
        # Five chunks 0.06s apart under a 0.15s per-chunk deadline: the
        # aggregate (0.3s) exceeds one timeout period, but a healthy
        # stream that keeps producing must not be cut off, and chunks
        # must arrive as produced, not buffered until the end.
        async def gen():
            for i in range(5):
                await asyncio.sleep(0.06)
                yield Message.assistant(str(i))

        arrivals = []
        start = time.monotonic()
        async for chunk in Resilience(
            provider="test", timeout=0.15, emit=_ignore
        ).stream_async(gen):
            arrivals.append((chunk.text, time.monotonic() - start))

        assert [content for content, _ in arrivals] == ["0", "1", "2", "3", "4"]
        assert arrivals[-1][1] > 0.15
        assert arrivals[0][1] < arrivals[-1][1] / 2

    @pytest.mark.asyncio
    async def test_stall_raises_timeout_after_delivering_partial_output(self):
        async def gen():
            yield Message.assistant("a")
            yield Message.assistant("b")
            await asyncio.sleep(5)
            yield Message.assistant("never")

        received = []
        start = time.monotonic()
        with pytest.raises(DegradedResponse) as exc:
            async for chunk in Resilience(
                provider="test", timeout=0.2, emit=_ignore
            ).stream_async(gen):
                received.append(chunk.text)
        elapsed = time.monotonic() - start

        assert received == ["a", "b"]
        assert exc.value.kind == DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.5, f"stall took {elapsed:.2f}s to surface"

    @pytest.mark.asyncio
    async def test_timeout_none_streams_unbounded(self):
        async def gen():
            yield Message.assistant("only")

        chunks = [
            c
            async for c in Resilience(
                provider="test", timeout=None, emit=_ignore
            ).stream_async(gen)
        ]
        assert [c.text for c in chunks] == ["only"]


class TestCircuitOpenQuery:
    """Resilience.circuit_open answers without changing the breaker."""

    def _tripped(self, breaker_settings, cooldown_seconds: float):
        breaker_settings(
            enabled=True, failure_threshold=1, cooldown_seconds=cooldown_seconds
        )
        guard = Resilience(provider="p", emit=_ignore)
        registry = guard._breaker_registry
        registry.get("p").record_failure("p")
        return guard, registry

    def test_a_disabled_breaker_is_never_open(self, breaker_settings):
        breaker_settings(enabled=False)
        guard = Resilience(provider="p", emit=_ignore)
        assert guard.circuit_open() is False

    def test_an_unseen_provider_is_not_open_and_gets_no_breaker(self, breaker_settings):
        breaker_settings(enabled=True)
        guard = Resilience(provider="p", emit=_ignore)
        assert guard.circuit_open() is False
        assert guard._breaker_registry._breakers == {}

    def test_an_open_breaker_in_cooldown_is_open(self, breaker_settings):
        from fairlib.modules.mal.circuit_breaker import BreakerState as _State

        guard, registry = self._tripped(breaker_settings, cooldown_seconds=30.0)
        assert guard.circuit_open() is True
        assert registry.get("p").state is _State.OPEN

    def test_an_elapsed_cooldown_is_not_open_and_stays_unprobed(self, breaker_settings):
        from fairlib.modules.mal.circuit_breaker import BreakerState as _State

        guard, registry = self._tripped(breaker_settings, cooldown_seconds=0.001)
        time.sleep(0.01)
        assert guard.circuit_open() is False
        # The query takes no probe slot and moves no state.
        assert registry.get("p").state is _State.OPEN
        assert registry.get("p")._probe_in_flight is False


class TestEmitContract:
    """Resilience publishes breaker changes through its one required emit."""

    @pytest.mark.parametrize(
        "emit", ["not callable", 5, object()], ids=["str", "int", "object"]
    )
    def test_a_non_callable_emit_is_refused(self, emit):
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="requires emit"):
            Resilience(provider="test", emit=emit)  # type: ignore[arg-type]

    def test_each_state_change_is_emitted_once(self, breaker_settings):
        from fairlib.core.errors import DegradedResponse
        from fairlib.core.events import BreakerStateChangeEvent

        seen = []
        breaker_settings(enabled=True, failure_threshold=1, cooldown_seconds=30.0)
        resilience = Resilience(provider="p", emit=seen.append)

        async def fail():
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.SERVER_ERROR, "down", provider="p"
            )

        with pytest.raises(DegradedResponse):
            asyncio.run(resilience.invoke_async(fail))
        assert [type(event) for event in seen] == [BreakerStateChangeEvent]
        assert (seen[0].old_state, seen[0].new_state) == ("closed", "open")

    def test_resilience_has_no_bind_event_bus(self):
        assert not hasattr(Resilience(provider="p", emit=_ignore), "bind_event_bus")

    def test_invoke_async_returns_the_call_s_own_value(self):
        marker = object()

        async def call():
            return marker

        assert (
            asyncio.run(Resilience(provider="p", emit=_ignore).invoke_async(call))
            is marker
        )


class _NamelessMeta(type):
    @property
    def __name__(cls):  # noqa: D401 - a hostile metaclass
        raise RuntimeError("hostile name")


class _Nameless(metaclass=_NamelessMeta):
    pass


def test_an_uncallable_emit_whose_type_name_raises_is_refused_typed():
    with pytest.raises(ConfigurationError, match="requires emit"):
        Resilience(provider="p", emit=_Nameless())


@pytest.mark.parametrize("timeout", [None, 1.0])
def test_a_caller_that_stops_reading_ends_the_guarded_generator(timeout):
    """The provider's stream ends with its reader, not when it is collected."""
    closed = []

    async def provider_stream():
        try:
            yield "first"
            yield "second"
        finally:
            closed.append(True)

    async def run():
        guard = Resilience(provider="p", timeout=timeout, emit=_ignore)
        reader = guard.stream_async(provider_stream)
        assert await asyncio.wait_for(reader.__anext__(), 5) == "first"
        await asyncio.wait_for(reader.aclose(), 5)
        # Read before the loop runs anything else, since the loop itself closes a
        # dropped generator soon after and again as it shuts down.
        assert closed == [True]

    asyncio.run(asyncio.wait_for(run(), 5))


def test_a_guard_with_no_bus_states_a_breaker_change_in_the_log(
    breaker_settings, caplog
):
    breaker_settings(enabled=True, failure_threshold=1)
    guard = Resilience(provider="p", emit=log_breaker_change)
    caplog.set_level(logging.INFO, logger=log_breaker_change.__module__)
    guard._breaker_registry.get("p").record_failure("p")
    assert any(
        "BreakerStateChangeEvent" in record.getMessage()
        and "'p'" in record.getMessage()
        for record in caplog.records
    )


def test_a_retyped_failure_keeps_all_but_its_kind():
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.BAD_REQUEST,
        "p call degraded (bad_request): worded",
        provider="p",
        raw_output="worded",
        retry_after=3.0,
        status_code=400,
    )
    again = retyped(failure, DegradedResponse.Kind.AUTH)
    assert again.kind is DegradedResponse.Kind.AUTH
    assert again.retryable is False
    assert (again.provider, again.raw_output, again.retry_after, again.status_code) == (
        "p",
        "worded",
        3.0,
        400,
    )
    assert "worded" in str(again)


@pytest.mark.parametrize("provider", ["p", None])
@pytest.mark.parametrize("raw_output", ["", None])
def test_a_retyped_failure_with_no_text_never_writes_none(provider, raw_output):
    failure = DegradedResponse.for_kind(
        DegradedResponse.Kind.BAD_REQUEST,
        "the classified message",
        provider=provider,
        raw_output=raw_output,
    )
    again = retyped(failure, DegradedResponse.Kind.AUTH)
    assert "None" not in str(again)
    assert "the classified message" in str(again)
    assert "auth" in str(again)
