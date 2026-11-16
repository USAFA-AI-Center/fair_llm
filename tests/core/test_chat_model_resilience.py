# tests/core/test_chat_model_resilience.py
"""The deadline, the retry rule and the breaker ChatModel puts around an adapter.

The adapters here state nothing about any of it: each only plays its transport, so
what these tests see is what ChatModel does for an adapter with no guard of its own.
"""

import asyncio
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, List, Optional, Sequence, Tuple

import pytest
import yaml

import fairlib
from fairlib import (
    AgentEventBus,
    BreakerStateChangeEvent,
    ModelInvocationEvent,
    ModelRequestEvent,
    ModelRetryEvent,
)
from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.config import settings
from fairlib.core.config_schemas import LLMSettings
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.events import ModelInvocationOutcome
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_events import (
    ModelEvent,
    ModelFinished,
    TextDelta,
    ToolCallDelta,
    UsageDelta,
)
from fairlib.core.trace import _TRACE_EVENT_TYPES
from fairlib.core.types import ModelDescription
from tests.fake_adapter import call_blocks

Kind = DegradedResponse.Kind
HELLO = [Message.user("hello")]
# The bound on any one test's call, so a hang fails the test and holds nothing.
BOUND = 5.0
# A deadline short enough to run often and long enough to outlast a busy scheduler.
SHORT = 0.15
TINY_WAIT = 0.001
_USAGE = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)
_RUNNING = Usage(prompt_tokens=30, completion_tokens=20)


def _transient(
    kind: Kind = Kind.SERVER_ERROR,
    retry_after: Optional[float] = None,
    usage: Optional[Usage] = None,
) -> DegradedResponse:
    return DegradedResponse.for_kind(
        kind,
        f"a {kind.value} failure",
        provider="scripted",
        retry_after=retry_after,
        usage=usage,
    )


class _Transport(ScriptedAdapter):
    """Plays its steps, counting the calls that reach it and the iterators closed.

    hangs hold the first calls.
    """

    def __init__(self, steps: Sequence[Any] = (), *, hangs: int = 0) -> None:
        super().__init__(list(steps))
        self.calls = 0
        self.closed = 0
        self.prepares = 0
        self.hangs = hangs

    def prepare(self, request: Any, *, stream: bool) -> Any:
        self.prepares += 1
        return super().prepare(request, stream=stream)

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.calls += 1
        try:
            if self.hangs:
                self.hangs -= 1
                await asyncio.Event().wait()
            async for event in super().generate(payload):
                yield event
        finally:
            self.closed += 1


class _Spaced(_Transport):
    """Waits before every event, so a stream can outlast a deadline chunk by chunk."""

    def __init__(self, gap: float, events: Sequence[Any]) -> None:
        super().__init__()
        self.gap = gap
        self.events = events

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.calls += 1
        for event in self.events:
            await asyncio.sleep(self.gap)
            yield event


class _Reads(_Transport):
    """Its settle fails as scripted, each entry once; an entry may take time first."""

    def __init__(
        self,
        settle_steps: Sequence[Any],
        steps: Sequence[Any] = ("the reply",),
        *,
        settle_takes: float = 0.0,
        settle_hangs: bool = False,
    ) -> None:
        super().__init__(steps)
        self.settle_steps = list(settle_steps)
        self.settles = 0
        self.settle_takes = settle_takes
        self.settle_hangs = settle_hangs

    async def settle(self) -> None:
        self.settles += 1
        if self.settle_takes:
            await asyncio.sleep(self.settle_takes)
        if self.settle_hangs:
            await asyncio.Event().wait()
        if self.settle_steps:
            raise self.settle_steps.pop(0)


class _Watched:
    """A model bound to a bus, with every model event kept in order."""

    def __init__(self, adapter: Any, **keywords: Any) -> None:
        self.adapter = adapter
        self.model = ChatModel(adapter, **keywords)
        self.events: List[Any] = []
        bus = AgentEventBus()
        for event_type in (
            ModelRequestEvent,
            ModelInvocationEvent,
            ModelRetryEvent,
            BreakerStateChangeEvent,
        ):
            bus.subscribe(event_type, self.events.append)
        self.model.bind_event_bus(bus)

    def of(self, event_type: type) -> List[Any]:
        return [event for event in self.events if isinstance(event, event_type)]


def _ainvoke(model: ChatModel) -> Message:
    return asyncio.run(asyncio.wait_for(model.ainvoke(list(HELLO)), BOUND))


def _astream(
    model: ChatModel,
) -> Tuple[List[Message], Optional[DegradedResponse]]:
    """The chunks a stream gave, and the failure that ended it, if one did."""
    chunks: List[Message] = []

    async def drain() -> None:
        async for chunk in model.astream(list(HELLO)):
            chunks.append(chunk)

    try:
        asyncio.run(asyncio.wait_for(drain(), BOUND))
    except DegradedResponse as failure:
        return chunks, failure
    return chunks, None


def _timed(call: Callable[[], Any]) -> Tuple[Any, float]:
    """What call raised or returned, and how long it took."""
    started = time.monotonic()
    try:
        result = call()
    except DegradedResponse as failure:
        result = failure
    return result, time.monotonic() - started


@pytest.fixture
def quick_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings.llm, "retry_backoff_seconds", TINY_WAIT)


@pytest.fixture
def breaker(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def enable(**values: Any) -> None:
        monkeypatch.setattr(settings.breaker, "enabled", True)
        for name, value in values.items():
            monkeypatch.setattr(settings.breaker, name, value)

    return enable


class TestConstruction:
    def test_the_defaults_are_no_deadline_and_no_resend(self) -> None:
        described = ChatModel(_Transport()).describe_config()
        assert "timeout" not in described.adapter_kwargs
        assert "max_retries" not in described.adapter_kwargs

    def test_what_was_set_is_described(self) -> None:
        described = ChatModel(
            _Transport(),
            timeout="30",  # pyright: ignore[reportArgumentType]
            max_retries=2,
        ).describe_config()
        assert described.adapter_kwargs["timeout"] == 30.0
        assert described.adapter_kwargs["max_retries"] == 2

    @pytest.mark.parametrize(
        "timeout",
        [
            0,
            -1,
            float("nan"),
            float("inf"),
            pytest.param(10**400, id="int_past_float"),
            pytest.param(10**5000, id="int_past_repr"),
            "soon",
            object(),
        ],
    )
    def test_a_timeout_that_is_no_positive_number_is_refused(
        self, timeout: Any
    ) -> None:
        with pytest.raises(ConfigurationError, match="timeout"):
            ChatModel(_Transport(), timeout=timeout)

    @pytest.mark.parametrize(
        "max_retries",
        [
            -1,
            pytest.param(-(10**5000), id="negative_int_past_repr"),
            1.5,
            True,
            "2",
            None,
        ],
    )
    def test_max_retries_that_is_no_non_negative_int_is_refused(
        self, max_retries: Any
    ) -> None:
        with pytest.raises(ConfigurationError, match="max_retries"):
            ChatModel(_Transport(), max_retries=max_retries)

    def test_a_description_that_states_no_provider_does_not_break_construction(
        self,
    ) -> None:
        class _Blank(_Transport):
            def describe_config(self) -> ModelDescription:
                raise AdapterError("this adapter cannot describe itself")

        model = ChatModel(_Blank(hangs=1), timeout=SHORT)
        failure, _ = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.TIMEOUT

    def test_the_settings_have_retry_off(self) -> None:
        assert LLMSettings().max_retries == 0
        assert LLMSettings().retry_backoff_seconds == 0.5

    @pytest.mark.parametrize(
        "values",
        [
            {"max_retries": -1},
            {"retry_backoff_seconds": 0},
            {"retry_backoff_seconds": -0.5},
        ],
    )
    def test_the_settings_refuse_a_bad_value(self, values: Any) -> None:
        with pytest.raises(ValueError):
            LLMSettings(**values)


class TestDeadlineOnAinvoke:
    def test_it_ends_a_hung_call_as_a_timeout_tagged_with_the_provider(self) -> None:
        model = ChatModel(_Transport(hangs=1), timeout=SHORT)
        failure, took = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.TIMEOUT
        assert failure.provider == "scripted"
        assert SHORT * 0.9 <= took < SHORT + 2.0

    def test_it_bounds_every_attempt_and_every_wait_together(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.01)

        class _FailsThenHangs(_Transport):
            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                self.calls += 1
                if self.calls <= 2:
                    raise _transient()
                await asyncio.Event().wait()
                yield TextDelta("never")

        adapter = _FailsThenHangs()
        model = ChatModel(adapter, timeout=SHORT, max_retries=100)
        failure, took = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.TIMEOUT
        assert adapter.calls == 3
        assert SHORT * 0.9 <= took < SHORT + 2.0

    def test_its_expiry_is_not_resent(self) -> None:
        adapter = _Transport(hangs=5)
        model = ChatModel(adapter, timeout=SHORT, max_retries=3)
        failure, _ = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.TIMEOUT
        assert adapter.calls == 1

    def test_a_timeout_the_transport_reports_itself_is_resent(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([_transient(Kind.TIMEOUT), "the reply"])
        model = ChatModel(adapter, timeout=BOUND, max_retries=1)
        assert _ainvoke(model).text == "the reply"
        assert adapter.calls == 2

    def test_a_raw_timeout_out_of_generate_is_not_blamed_on_the_deadline(
        self, quick_backoff: None
    ) -> None:
        raw = TimeoutError("upstream socket timed out after 2s")
        adapter = _Transport([raw, "the reply"])
        assert asyncio.run(
            ChatModel(adapter, timeout=BOUND, max_retries=1).ainvoke(HELLO)
        ).text == ("the reply")
        assert adapter.calls == 2
        failure = _timed(lambda: _ainvoke(ChatModel(_Transport([raw]), timeout=BOUND)))[
            0
        ]
        assert failure.kind is Kind.TIMEOUT
        assert "wall-clock deadline" not in str(failure)

    def test_a_raw_timeout_out_of_settle_is_not_blamed_on_the_deadline(self) -> None:
        raw = TimeoutError("upstream socket timed out after 2s")
        failure = _timed(lambda: _ainvoke(ChatModel(_Reads([raw]), timeout=BOUND)))[0]
        assert failure.kind is Kind.TIMEOUT
        assert "wall-clock deadline" not in str(failure)

    def test_a_cancelled_call_stays_a_cancellation(self) -> None:
        async def run() -> None:
            task = asyncio.ensure_future(
                ChatModel(_Transport(hangs=1), timeout=BOUND).ainvoke(list(HELLO))
            )
            await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.wait_for(task, BOUND)

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run())


class TestDeadlineOnAstream:
    def test_it_ends_a_hung_wait_for_a_chunk(self) -> None:
        adapter = _Spaced(
            0.0,
            [TextDelta("one "), TextDelta("two"), ModelFinished(Message.assistant(""))],
        )
        original = adapter.generate

        async def hangs_after_one(payload: object) -> AsyncIterator[ModelEvent]:
            async for event in original(payload):
                yield event
                await asyncio.Event().wait()

        adapter.generate = hangs_after_one  # type: ignore[method-assign]
        model = ChatModel(adapter, timeout=SHORT)
        started = time.monotonic()
        chunks, failure = _astream(model)
        assert [chunk.text for chunk in chunks] == ["one "]
        assert failure is not None and failure.kind is Kind.TIMEOUT
        assert time.monotonic() - started >= SHORT * 0.9

    def test_it_bounds_each_chunk_not_the_whole_stream(self) -> None:
        gap = SHORT / 3
        events: List[ModelEvent] = [TextDelta(f"{n} ") for n in range(6)]
        events.append(ModelFinished(Message.assistant(""), _USAGE))
        adapter = _Spaced(gap, events)
        started = time.monotonic()
        chunks, failure = _astream(ChatModel(adapter, timeout=SHORT))
        assert failure is None
        assert time.monotonic() - started > SHORT
        assert "".join(chunk.text for chunk in chunks) == "0 1 2 3 4 5 "

    def test_its_expiry_is_not_resent(self) -> None:
        adapter = _Transport(hangs=5)
        _, failure = _astream(ChatModel(adapter, timeout=SHORT, max_retries=3))
        assert failure is not None and failure.kind is Kind.TIMEOUT
        assert adapter.calls == 1

    def test_each_attempt_has_the_whole_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", TINY_WAIT)

        class _Slow(_Transport):
            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                await asyncio.sleep(SHORT * 0.6)
                async for event in super().generate(payload):
                    yield event

        adapter = _Slow([_transient(), _transient(), "the reply"])
        chunks, failure = _astream(ChatModel(adapter, timeout=SHORT, max_retries=2))
        assert failure is None
        assert "".join(chunk.text for chunk in chunks) == "the reply"
        assert adapter.calls == 3


class TestTheRetryRule:
    def test_a_retryable_failure_is_resent(self, quick_backoff: None) -> None:
        adapter = _Transport([_transient(), "the reply"])
        assert _ainvoke(ChatModel(adapter, max_retries=1)).text == "the reply"
        assert adapter.calls == 2

    def test_a_retryable_failure_on_a_stream_is_resent(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([_transient(), "the reply"])
        chunks, failure = _astream(ChatModel(adapter, max_retries=1))
        assert failure is None
        assert "".join(chunk.text for chunk in chunks) == "the reply"

    def test_a_raw_failure_is_classified_and_then_resent(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([ConnectionError("the port is closed"), "the reply"])
        assert _ainvoke(ChatModel(adapter, max_retries=1)).text == "the reply"
        assert adapter.calls == 2

    def test_max_retries_zero_calls_once(self) -> None:
        adapter = _Transport([_transient(), "the reply"])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter)))
        assert failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 1

    def test_the_attempts_stop_at_max_retries(self, quick_backoff: None) -> None:
        adapter = _Transport([_transient(), _transient(), _transient(Kind.CONNECTION)])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=2)))
        assert failure.kind is Kind.CONNECTION
        assert adapter.calls == 3

    @pytest.mark.parametrize(
        "kind", [Kind.AUTH, Kind.BAD_REQUEST, Kind.CONTEXT_LENGTH, Kind.CIRCUIT_OPEN]
    )
    def test_a_non_retryable_failure_is_not_resent(self, kind: Kind) -> None:
        adapter = _Transport([_transient(kind), "the reply"])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=3)))
        assert failure.kind is kind
        assert adapter.calls == 1

    def test_a_failure_carrying_usage_is_not_resent(self, quick_backoff: None) -> None:
        adapter = _Transport([_transient(usage=_USAGE), "the reply"])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=3)))
        assert failure.usage is _USAGE
        assert adapter.calls == 1

    def test_a_refusal_of_a_contract_breach_is_not_resent(self) -> None:
        adapter = _Transport([(TextDelta("no finish"),), "the reply"])
        with pytest.raises(AdapterError, match="no ModelFinished"):
            _ainvoke(ChatModel(adapter, max_retries=3))
        assert adapter.calls == 1

    def test_a_failure_after_a_delta_reached_a_stream_caller_is_not_resent(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([(TextDelta("partial "), _transient()), "the reply"])
        chunks, failure = _astream(ChatModel(adapter, max_retries=3))
        assert [chunk.text for chunk in chunks] == ["partial "]
        assert failure is not None and failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 1

    def test_a_failure_after_usage_reached_a_stream_caller_is_not_resent(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([(UsageDelta(_RUNNING), _transient()), "the reply"])
        _, failure = _astream(ChatModel(adapter, max_retries=3))
        assert failure is not None
        assert adapter.calls == 1

    def test_ainvoke_does_not_resend_after_a_usage_delta_it_kept_to_itself(
        self, quick_backoff: None
    ) -> None:
        """A provider that counted may have billed, whether or not a caller saw it."""
        adapter = _Transport([(UsageDelta(_RUNNING), _transient()), "the reply"])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=3)))
        assert failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 1

    def test_astream_does_not_resend_after_a_usage_delta_with_no_text(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport(
            [(TextDelta(""), UsageDelta(_RUNNING), _transient()), "the reply"]
        )
        chunks, failure = _astream(ChatModel(adapter, max_retries=3))
        assert [chunk.usage for chunk in chunks] == [_RUNNING]
        assert failure is not None and failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 1

    def test_a_tool_fragment_no_stream_caller_saw_does_not_stop_a_resend(
        self, quick_backoff: None
    ) -> None:
        fragment = ToolCallDelta("call-1", "lookup", '{"a"')
        adapter = _Transport(
            [(fragment, _transient()), (TextDelta(""), _transient()), "the reply"]
        )
        chunks, failure = _astream(ChatModel(adapter, max_retries=2))
        assert failure is None
        assert "".join(chunk.text for chunk in chunks) == "the reply"
        assert not call_blocks(chunks[-1])
        assert adapter.calls == 3

    def test_ainvoke_discards_the_partial_reply_of_a_failed_attempt(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([(TextDelta("a partial "), _transient()), "the reply"])
        reply = _ainvoke(ChatModel(adapter, max_retries=1))
        assert reply.text == "the reply"
        assert adapter.calls == 2

    def test_a_prepare_runs_once_per_call(self, quick_backoff: None) -> None:
        adapter = _Transport([_transient(), _transient(), "the reply"])
        _ainvoke(ChatModel(adapter, max_retries=2))
        assert adapter.prepares == 1

    def test_a_refusal_from_a_gate_reaches_no_attempt(self) -> None:
        adapter = _Transport(["the reply"])
        with pytest.raises(ConfigurationError):
            asyncio.run(
                asyncio.wait_for(
                    ChatModel(adapter, max_retries=3).ainvoke(
                        list(HELLO), tools=[object()]
                    ),
                    BOUND,
                )
            )
        assert adapter.calls == 0


class TestTheWait:
    def _retry_delays(self, watched: _Watched) -> List[float]:
        return [event.delay_seconds for event in watched.of(ModelRetryEvent)]

    def test_retry_after_is_honored(self) -> None:
        wait = 0.06
        watched = _Watched(
            _Transport([_transient(retry_after=wait), "the reply"]), max_retries=1
        )
        _, took = _timed(lambda: _ainvoke(watched.model))
        assert took >= wait * 0.9
        assert self._retry_delays(watched) == [wait]

    def test_the_backoff_doubles_from_the_setting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.01)
        watched = _Watched(
            _Transport([_transient(), _transient(), _transient(), "the reply"]),
            max_retries=3,
        )
        _ainvoke(watched.model)
        assert self._retry_delays(watched) == [0.01, 0.02, 0.04]

    @pytest.mark.parametrize("retry_after", [float("nan"), float("inf"), -1.0])
    def test_a_retry_after_no_clock_can_wait_never_breaks_the_call(
        self, retry_after: float, quick_backoff: None
    ) -> None:
        adapter = _Transport([_transient(retry_after=retry_after), "the reply"])
        assert _ainvoke(ChatModel(adapter, max_retries=1)).text == "the reply"

    def test_a_wait_past_the_deadline_ends_the_call_with_retry_after_intact(
        self,
    ) -> None:
        adapter = _Transport([_transient(Kind.RATE_LIMIT, retry_after=60.0), "reply"])
        watched = _Watched(adapter, timeout=SHORT, max_retries=3)
        failure, took = _timed(lambda: _ainvoke(watched.model))
        assert failure.kind is Kind.RATE_LIMIT
        assert failure.retry_after == 60.0
        assert took < SHORT
        assert adapter.calls == 1
        assert watched.of(ModelRetryEvent) == []

    def test_a_wait_past_the_deadline_on_a_stream_ends_it_the_same_way(self) -> None:
        adapter = _Transport([_transient(Kind.RATE_LIMIT, retry_after=60.0), "reply"])
        _, failure = _astream(ChatModel(adapter, timeout=SHORT, max_retries=3))
        assert failure is not None and failure.retry_after == 60.0
        assert adapter.calls == 1

    def test_a_backoff_past_the_deadline_ends_the_call_with_its_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 60.0)
        adapter = _Transport([_transient(), "reply"])
        failure, _ = _timed(
            lambda: _ainvoke(ChatModel(adapter, timeout=SHORT, max_retries=3))
        )
        assert failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 1

    def test_the_retry_after_ceiling_shortens_the_wait_and_keeps_the_stated_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.limits.mal, "max_retry_after_seconds", 0.01)
        stated = _transient(retry_after=60.0)
        watched = _Watched(_Transport([stated, "the reply"]), max_retries=1)
        assert _ainvoke(watched.model).text == "the reply"
        assert self._retry_delays(watched) == [0.01]
        assert stated.retry_after == 60.0

    def test_a_retry_after_under_the_ceiling_is_waited_as_stated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.limits.mal, "max_retry_after_seconds", 30.0)
        watched = _Watched(
            _Transport([_transient(retry_after=0.01), "the reply"]), max_retries=1
        )
        _ainvoke(watched.model)
        assert self._retry_delays(watched) == [0.01]

    def test_a_ceiling_of_zero_is_no_ceiling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.limits.mal, "max_retry_after_seconds", 0.0)
        watched = _Watched(
            _Transport([_transient(retry_after=0.02), "the reply"]), max_retries=1
        )
        _ainvoke(watched.model)
        assert self._retry_delays(watched) == [0.02]

    def test_the_ceiling_decides_whether_a_wait_fits_the_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.limits.mal, "max_retry_after_seconds", 0.01)
        adapter = _Transport([_transient(Kind.RATE_LIMIT, retry_after=60.0), "reply"])
        assert (
            _ainvoke(ChatModel(adapter, timeout=BOUND, max_retries=1)).text == "reply"
        )
        assert adapter.calls == 2

    def test_the_ceiling_does_not_touch_the_backoff(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.limits.mal, "max_retry_after_seconds", 0.001)
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.01)
        watched = _Watched(_Transport([_transient(), "the reply"]), max_retries=1)
        _ainvoke(watched.model)
        assert self._retry_delays(watched) == [0.01]


class TestEventsAndBudget:
    def test_one_request_and_one_invocation_across_attempts(
        self, quick_backoff: None
    ) -> None:
        watched = _Watched(
            _Transport([_transient(), _transient(), "the reply"]), max_retries=2
        )
        _ainvoke(watched.model)
        assert len(watched.of(ModelRequestEvent)) == 1
        (invocation,) = watched.of(ModelInvocationEvent)
        assert invocation.outcome is ModelInvocationOutcome.COMPLETED

    def test_one_request_on_a_stream_across_attempts(self, quick_backoff: None) -> None:
        watched = _Watched(_Transport([_transient(), "the reply"]), max_retries=1)
        _astream(watched.model)
        assert len(watched.of(ModelRequestEvent)) == 1
        (invocation,) = watched.of(ModelInvocationEvent)
        assert invocation.outcome is ModelInvocationOutcome.COMPLETED

    def test_one_failed_invocation_when_the_attempts_run_out(
        self, quick_backoff: None
    ) -> None:
        watched = _Watched(_Transport([_transient(), _transient()]), max_retries=1)
        _timed(lambda: _ainvoke(watched.model))
        assert len(watched.of(ModelRequestEvent)) == 1
        (invocation,) = watched.of(ModelInvocationEvent)
        assert invocation.outcome is ModelInvocationOutcome.FAILED

    def test_under_capture_the_request_is_published_once_with_the_payload(
        self, quick_backoff: None
    ) -> None:
        watched = _Watched(
            _Transport([_transient(), "the reply"]),
            max_retries=1,
            capture_rendered_prompt=True,
        )
        _ainvoke(watched.model)
        (request,) = watched.of(ModelRequestEvent)
        assert request.rendered is not None

    def test_a_retry_event_per_resend_with_its_fields(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings.llm, "retry_backoff_seconds", 0.002)
        watched = _Watched(
            _Transport(
                [_transient(Kind.CONNECTION), _transient(Kind.RATE_LIMIT), "the reply"]
            ),
            max_retries=5,
        )
        _ainvoke(watched.model)
        first, second = watched.of(ModelRetryEvent)
        assert (first.provider, first.model) == ("scripted", "scripted")
        assert (first.retry_attempt, first.max_retries) == (1, 5)
        assert first.kind == "connection"
        assert first.delay_seconds == 0.002
        assert (second.retry_attempt, second.max_retries) == (2, 5)
        assert second.kind == "rate_limit"
        assert second.delay_seconds == 0.004

    def test_the_retry_event_is_published_before_the_wait(self) -> None:
        seen: List[float] = []
        watched = _Watched(
            _Transport([_transient(retry_after=0.08), "the reply"]), max_retries=1
        )
        bus = AgentEventBus()
        bus.subscribe(ModelRetryEvent, lambda _: seen.append(time.monotonic()))
        watched.model.bind_event_bus(bus)
        started = time.monotonic()
        _ainvoke(watched.model)
        ended = time.monotonic()
        assert seen[0] - started < ended - seen[0]

    def test_a_budget_is_charged_once(self, quick_backoff: None) -> None:
        budget = CostBudget(
            pricing=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
            estimated_completion_tokens=100,
        )
        billed = Message.assistant("the reply", usage=_USAGE)
        model = ChatModel(
            _Transport([_transient(), _transient(), billed]), max_retries=2
        )

        async def call() -> None:
            with cost_budget_scope(budget):
                await model.ainvoke(list(HELLO))

        asyncio.run(asyncio.wait_for(call(), BOUND))
        assert budget.session_spent_usd == pytest.approx(0.05)
        assert budget.reserved_usd == 0.0

    @staticmethod
    def _spent(model: ChatModel, budget: CostBudget) -> DegradedResponse:
        async def call() -> DegradedResponse:
            with cost_budget_scope(budget):
                with pytest.raises(DegradedResponse) as caught:
                    await model.ainvoke(list(HELLO))
            return caught.value

        return asyncio.run(asyncio.wait_for(call(), BOUND))

    @staticmethod
    def _budget() -> CostBudget:
        return CostBudget(
            pricing=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
            estimated_completion_tokens=100,
        )

    def test_a_whole_call_failing_after_a_usage_delta_is_charged_the_last(self) -> None:
        budget = self._budget()
        steps = ((UsageDelta(Usage(3, 2)), UsageDelta(_RUNNING), _transient()),)
        failure = self._spent(ChatModel(_Transport(steps), max_retries=2), budget)
        assert failure.usage == _RUNNING
        assert budget.session_spent_usd == pytest.approx(0.5)
        assert budget.reserved_usd == 0.0

    def test_a_failure_stating_its_own_usage_keeps_it(self) -> None:
        budget = self._budget()
        steps = ((UsageDelta(_RUNNING), _transient(usage=_USAGE)),)
        failure = self._spent(ChatModel(_Transport(steps)), budget)
        assert failure.usage == _USAGE
        assert budget.session_spent_usd == pytest.approx(0.05)

    def test_a_deadline_passing_after_a_usage_delta_is_charged_the_last(self) -> None:
        budget = self._budget()

        class _CountedThenSilent(_Transport):
            async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
                yield UsageDelta(_RUNNING)
                await asyncio.Event().wait()

        failure = self._spent(ChatModel(_CountedThenSilent(), timeout=SHORT), budget)
        assert failure.kind is Kind.TIMEOUT
        assert failure.usage == _RUNNING
        assert budget.session_spent_usd == pytest.approx(0.5)

    def test_a_whole_call_failing_with_no_usage_delta_is_released(self) -> None:
        budget = self._budget()
        failure = self._spent(ChatModel(_Transport([_transient()])), budget)
        assert failure.usage is None
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0

    def test_a_resent_attempts_usage_is_not_charged_to_the_final_failure(
        self, quick_backoff: None
    ) -> None:
        budget = self._budget()
        steps = [_transient(), _transient()]
        failure = self._spent(ChatModel(_Transport(steps), max_retries=1), budget)
        assert failure.usage is None
        assert budget.session_spent_usd == 0.0

    def test_a_failed_stream_carries_the_last_usage_delta(self) -> None:
        steps = ((UsageDelta(_RUNNING), _transient()),)
        _, failure = _astream(ChatModel(_Transport(steps)))
        assert isinstance(failure, DegradedResponse)
        assert failure.usage == _RUNNING


class TestTheBreaker:
    def test_it_opens_across_attempts_and_ends_them(
        self, breaker: Callable[..., None], quick_backoff: None
    ) -> None:
        breaker(failure_threshold=2, cooldown_seconds=60.0)
        adapter = _Transport([_transient(), _transient(), _transient(), "the reply"])
        watched = _Watched(adapter, max_retries=5)
        failure, _ = _timed(lambda: _ainvoke(watched.model))
        assert failure.kind is Kind.CIRCUIT_OPEN
        assert failure.retry_after is not None
        assert adapter.calls == 2
        assert len(watched.of(ModelRetryEvent)) == 1

    def test_once_open_it_refuses_before_any_transport_call(
        self, breaker: Callable[..., None]
    ) -> None:
        breaker(failure_threshold=1, cooldown_seconds=60.0)
        adapter = _Transport([_transient(), "the reply"])
        model = ChatModel(adapter)
        _timed(lambda: _ainvoke(model))
        failure, _ = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.CIRCUIT_OPEN
        assert adapter.calls == 1

    def test_it_refuses_a_stream_too(self, breaker: Callable[..., None]) -> None:
        breaker(failure_threshold=1, cooldown_seconds=60.0)
        adapter = _Transport([_transient(), "the reply"])
        model = ChatModel(adapter)
        _astream(model)
        _, failure = _astream(model)
        assert failure is not None and failure.kind is Kind.CIRCUIT_OPEN
        assert adapter.calls == 1

    def test_a_deadline_counts_against_it(self, breaker: Callable[..., None]) -> None:
        breaker(failure_threshold=1, cooldown_seconds=60.0)
        adapter = _Transport(hangs=1)
        model = ChatModel(adapter, timeout=SHORT)
        _timed(lambda: _ainvoke(model))
        failure, _ = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.CIRCUIT_OPEN

    def test_its_changes_reach_a_bound_bus(self, breaker: Callable[..., None]) -> None:
        breaker(failure_threshold=1, cooldown_seconds=60.0)
        watched = _Watched(_Transport([_transient()]))
        _timed(lambda: _ainvoke(watched.model))
        (change,) = watched.of(BreakerStateChangeEvent)
        assert change.provider == "scripted"
        assert (change.old_state, change.new_state) == ("closed", "open")
        assert change.failure_count == 1

    def test_a_half_open_probe_closes_it(self, breaker: Callable[..., None]) -> None:
        breaker(failure_threshold=1, cooldown_seconds=0.01)
        adapter = _Transport([_transient(), "the reply"])
        watched = _Watched(adapter)
        _timed(lambda: _ainvoke(watched.model))
        time.sleep(0.02)
        assert _ainvoke(watched.model).text == "the reply"
        moves = [
            (change.old_state, change.new_state)
            for change in watched.of(BreakerStateChangeEvent)
        ]
        assert moves == [
            ("closed", "open"),
            ("open", "half_open"),
            ("half_open", "closed"),
        ]

    def test_a_half_open_probe_is_the_transport_call_after_a_read_was_made(
        self, breaker: Callable[..., None]
    ) -> None:
        breaker(failure_threshold=1, cooldown_seconds=0.01)
        adapter = _Transport(["the reply", _transient(), _transient()])
        watched = _Watched(adapter)
        _ainvoke(watched.model)
        _timed(lambda: _ainvoke(watched.model))
        time.sleep(0.02)
        failure, _ = _timed(lambda: _ainvoke(watched.model))
        assert failure.kind is Kind.SERVER_ERROR
        assert adapter.calls == 3
        moves = [change.new_state for change in watched.of(BreakerStateChangeEvent)]
        assert moves == ["open", "half_open", "open"]

    def test_a_stream_a_caller_abandons_leaves_no_probe_held(
        self, breaker: Callable[..., None]
    ) -> None:
        breaker(failure_threshold=1, cooldown_seconds=0.01)
        adapter = _Transport([_transient(), "one two", "the reply"])
        model = ChatModel(adapter)
        _timed(lambda: _ainvoke(model))
        time.sleep(0.02)

        async def read_one_chunk() -> None:
            stream = model.astream(list(HELLO))
            await stream.__anext__()
            await stream.aclose()  # type: ignore[attr-defined]

        asyncio.run(asyncio.wait_for(read_one_chunk(), BOUND))
        assert _ainvoke(model).text == "the reply"


class TestSettle:
    def test_a_failed_read_is_resent_under_the_rule(self, quick_backoff: None) -> None:
        adapter = _Reads([_transient(), ConnectionError("the port is closed")])
        watched = _Watched(adapter, max_retries=2)
        assert _ainvoke(watched.model).text == "the reply"
        assert adapter.settles == 3
        assert len(watched.of(ModelRetryEvent)) == 2

    def test_a_failed_read_on_a_stream_is_resent(self, quick_backoff: None) -> None:
        adapter = _Reads([_transient()])
        chunks, failure = _astream(ChatModel(adapter, max_retries=1))
        assert failure is None
        assert "".join(chunk.text for chunk in chunks) == "the reply"

    def test_a_non_retryable_read_is_not_resent(self) -> None:
        adapter = _Reads([_transient(Kind.AUTH)])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=3)))
        assert failure.kind is Kind.AUTH
        assert adapter.settles == 1

    def test_the_read_and_the_call_share_one_count_of_resends(
        self, quick_backoff: None
    ) -> None:
        adapter = _Reads([_transient()], [_transient(Kind.CONNECTION), "the reply"])
        failure, _ = _timed(lambda: _ainvoke(ChatModel(adapter, max_retries=1)))
        assert failure.kind is Kind.CONNECTION
        assert adapter.calls == 1

    def test_a_hung_read_ends_at_the_deadline(self) -> None:
        adapter = _Reads([], settle_hangs=True)
        failure, took = _timed(
            lambda: _ainvoke(ChatModel(adapter, timeout=SHORT, max_retries=3))
        )
        assert failure.kind is Kind.TIMEOUT
        assert adapter.settles == 1
        assert adapter.calls == 0
        assert took < SHORT + 2.0

    def test_a_hung_read_on_a_stream_ends_at_the_deadline(self) -> None:
        adapter = _Reads([], settle_hangs=True)
        _, failure = _astream(ChatModel(adapter, timeout=SHORT))
        assert failure is not None and failure.kind is Kind.TIMEOUT

    def test_the_read_spends_from_the_deadline_of_the_whole_call(self) -> None:
        deadline = 0.4
        adapter = _Reads([], [], settle_takes=deadline * 0.9)
        adapter.hangs = 1
        failure, took = _timed(lambda: _ainvoke(ChatModel(adapter, timeout=deadline)))
        assert failure.kind is Kind.TIMEOUT
        assert adapter.calls == 1
        assert took < deadline * 1.6

    def test_a_failed_invocation_reads_the_time_the_read_took(
        self, quick_backoff: None
    ) -> None:
        takes = 0.05
        adapter = _Reads([_transient(Kind.AUTH)], settle_takes=takes)
        watched = _Watched(adapter)
        _timed(lambda: _ainvoke(watched.model))
        (invocation,) = watched.of(ModelInvocationEvent)
        assert invocation.outcome is ModelInvocationOutcome.FAILED
        assert invocation.duration_ms >= takes * 1000 * 0.9

    def test_a_timed_out_read_reads_the_deadline_as_its_duration(self) -> None:
        watched = _Watched(_Reads([], settle_hangs=True), timeout=SHORT)
        _timed(lambda: _ainvoke(watched.model))
        (invocation,) = watched.of(ModelInvocationEvent)
        assert invocation.duration_ms >= SHORT * 1000 * 0.9
        assert invocation.error_type == "DegradedResponse"

    def test_failing_reads_open_the_breaker_and_then_it_refuses_the_read(
        self, breaker: Callable[..., None]
    ) -> None:
        breaker(failure_threshold=1, cooldown_seconds=60.0)
        adapter = _Reads([_transient(), _transient()])
        model = ChatModel(adapter)
        _timed(lambda: _ainvoke(model))
        failure, _ = _timed(lambda: _ainvoke(model))
        assert failure.kind is Kind.CIRCUIT_OPEN
        assert adapter.settles == 1

    def test_a_read_that_succeeds_may_close_a_half_open_breaker(
        self, breaker: Callable[..., None]
    ) -> None:
        breaker(failure_threshold=1, cooldown_seconds=0.01)
        adapter = _Reads([_transient()])
        watched = _Watched(adapter)
        _timed(lambda: _ainvoke(watched.model))
        time.sleep(0.02)
        assert _ainvoke(watched.model).text == "the reply"
        moves = [change.new_state for change in watched.of(BreakerStateChangeEvent)]
        assert moves == ["open", "half_open", "closed"]


class TestTheAdaptersIteratorIsClosed:
    """Each attempt's iterator is closed by the time the attempt's outcome is acted on."""

    @staticmethod
    async def _until(condition: Callable[[], bool]) -> None:
        while not condition():
            await asyncio.sleep(0.001)

    @staticmethod
    async def _drained(model: ChatModel) -> None:
        async for _ in model.astream(list(HELLO)):
            pass

    def test_a_failed_attempt_is_closed_before_the_wait_and_the_resend(
        self, quick_backoff: None
    ) -> None:
        adapter = _Transport([_transient(), "the reply"])
        seen: List[Tuple[int, int]] = []
        model = ChatModel(adapter, max_retries=1)
        bus = AgentEventBus()
        bus.subscribe(
            ModelRetryEvent, lambda _: seen.append((adapter.calls, adapter.closed))
        )
        model.bind_event_bus(bus)
        assert _ainvoke(model).text == "the reply"
        assert seen == [(1, 1)]
        assert adapter.closed == adapter.calls == 2

    def test_a_resent_stream_closes_every_attempt(self, quick_backoff: None) -> None:
        adapter = _Transport([_transient(), _transient(), "the reply"])
        _, failure = _astream(ChatModel(adapter, max_retries=2))
        assert failure is None
        assert adapter.closed == adapter.calls == 3

    def test_a_stream_abandoned_during_the_retry_wait_is_closed(self) -> None:
        adapter = _Transport([_transient(retry_after=BOUND * 2), "the reply"])
        waiting: List[ModelRetryEvent] = []
        model = ChatModel(adapter, max_retries=1)
        bus = AgentEventBus()
        bus.subscribe(ModelRetryEvent, waiting.append)
        model.bind_event_bus(bus)

        async def run() -> None:
            reader = asyncio.ensure_future(self._drained(model))
            await asyncio.wait_for(self._until(lambda: bool(waiting)), BOUND)
            reader.cancel()
            await asyncio.wait({reader}, timeout=BOUND)
            assert reader.cancelled()
            assert adapter.closed == adapter.calls == 1

        asyncio.run(run())

    def test_a_deadline_on_ainvoke_closes_the_hung_attempt(self) -> None:
        adapter = _Transport(hangs=1)

        async def run() -> None:
            with pytest.raises(DegradedResponse) as caught:
                await ChatModel(adapter, timeout=SHORT).ainvoke(list(HELLO))
            assert caught.value.kind is Kind.TIMEOUT
            assert adapter.closed == adapter.calls == 1

        asyncio.run(asyncio.wait_for(run(), BOUND))

    def test_a_deadline_on_astream_closes_the_hung_attempt(self) -> None:
        adapter = _Transport(hangs=1)

        async def run() -> None:
            with pytest.raises(DegradedResponse) as caught:
                await self._drained(ChatModel(adapter, timeout=SHORT))
            assert caught.value.kind is Kind.TIMEOUT
            assert adapter.closed == adapter.calls == 1

        asyncio.run(asyncio.wait_for(run(), BOUND))

    def test_a_cancelled_astream_closes_the_attempt(self) -> None:
        adapter = _Transport(hangs=1)

        async def run() -> None:
            reader = asyncio.ensure_future(self._drained(ChatModel(adapter)))
            await asyncio.wait_for(self._until(lambda: adapter.calls == 1), BOUND)
            reader.cancel()
            await asyncio.wait({reader}, timeout=BOUND)
            assert reader.cancelled()
            assert adapter.closed == adapter.calls == 1

        asyncio.run(run())

    def test_a_stream_its_reader_closes_after_a_chunk_closes_the_attempt(self) -> None:
        """The attempt is left suspended at a yield, where no failure reaches it."""
        adapter = _Transport(["one two three"])

        async def run() -> None:
            stream = ChatModel(adapter).astream(list(HELLO))
            await stream.__anext__()
            await stream.aclose()  # type: ignore[attr-defined]
            assert adapter.closed == adapter.calls == 1

        asyncio.run(asyncio.wait_for(run(), BOUND))


def test_the_shipped_settings_state_retry_off_with_its_backoff() -> None:
    shipped = yaml.safe_load(
        (Path(fairlib.__file__).parent / "config" / "settings.yml").read_text("utf-8")
    )
    assert shipped["llm"]["max_retries"] == 0
    assert shipped["llm"]["retry_backoff_seconds"] == 0.5


def test_a_trace_records_the_retry_event() -> None:
    assert ModelRetryEvent in _TRACE_EVENT_TYPES


def test_the_guard_modules_are_not_exported_at_the_root() -> None:
    for name in (
        "Resilience",
        "CircuitBreaker",
        "CircuitBreakerRegistry",
        "GuardedCall",
    ):
        assert name not in fairlib.__all__


@pytest.mark.parametrize(
    "call, adapter, phrase",
    [
        (
            _ainvoke,
            lambda: _Reads([], settle_hangs=True),
            "the model call, before its request was sent, while the adapter "
            "read what the model declares",
        ),
        (_ainvoke, lambda: _Transport(hangs=1), "the request"),
        (
            lambda model: _astream(model)[1],
            lambda: _Transport(hangs=1),
            "the streamed request",
        ),
    ],
)
def test_a_deadline_names_the_phase_it_cut_in_plain_words(
    call: Callable[[ChatModel], Any], adapter: Callable[[], Any], phrase: str
) -> None:
    failure, _ = _timed(lambda: call(ChatModel(adapter(), timeout=SHORT)))
    text = str(failure)
    assert f"scripted: {phrase} exceeded its {SHORT}s wall-clock deadline" in text
    assert not [word for word in ("settle", "ainvoke", "astream") if word in text]
