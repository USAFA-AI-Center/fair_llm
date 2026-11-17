# tests/core/test_stream_answer_events.py
"""consume_model_stream runs the filter a planner supplies and publishes the answer text.

Each piece of answer text the filter confirms is published as a
ModelStreamAnswerEvent right after the chunk that confirmed it, and the tail
finish releases is published before the end of a completed stream. A filter
that fails in an untyped way, or returns something that is not text, is
refused with ConfigurationError and the stream ends ERROR.
"""

import asyncio
import dataclasses
from typing import AsyncIterator, List, Optional

import pytest

import fairlib
from fairlib.core import events as events_mod
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    FairlibEvent,
    ModelStreamAnswerEvent,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.message import Message
from fairlib.core.model_events import ModelEvent, ModelFinished, ModelRequest, TextDelta
from fairlib.core.streaming import consume_model_stream
from fairlib.core.trace import _TRACE_EVENT_TYPES
from fairlib.modules.planning.react_planner import ReplyFormat
from tests.fake_adapter import FakeAdapter

_MESSAGES = [Message.user("hi")]
_STREAM_TYPES = (
    ModelStreamStartEvent,
    ModelStreamChunkEvent,
    ModelStreamAnswerEvent,
    ModelStreamEndEvent,
)


class _OneLate(AbstractStreamFilter):
    """Passes the text through one character late; finish releases the last one."""

    def __init__(self) -> None:
        self.held = ""
        self.fed: List[str] = []
        self.finished = 0

    def feed(self, delta: str) -> str:
        self.fed.append(delta)
        text = self.held + delta
        self.held = text[-1:]
        return text[:-1]

    def finish(self) -> str:
        self.finished += 1
        tail, self.held = self.held, ""
        return tail


class _Broken(AbstractStreamFilter):
    """Fails in feed or finish with the given exception, or returns the given value."""

    def __init__(self, member: str, failure: object) -> None:
        self.member = member
        self.failure = failure

    def _answer(self, member: str) -> str:
        if member != self.member:
            return ""
        if isinstance(self.failure, BaseException):
            raise self.failure
        return self.failure  # pyright: ignore[reportReturnType]

    def feed(self, delta: str) -> str:
        return self._answer("feed")

    def finish(self) -> str:
        return self._answer("finish")


def _model(deltas: List[str], end: str = "complete") -> ChatModel:
    """Streams the deltas, then completes, raises a DegradedResponse or stalls."""

    async def stream(request: ModelRequest) -> AsyncIterator[ModelEvent]:
        for delta in deltas:
            await asyncio.sleep(0)
            yield TextDelta(delta)
        if end == "raise":
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.CONNECTION, "the stream broke", provider="fake"
            )
        if end == "stall":
            await asyncio.sleep(10)
        yield ModelFinished(Message.assistant(""), None)

    return ChatModel(FakeAdapter(stream), timeout=None)


def _recorded(bus: AgentEventBus) -> List[FairlibEvent]:
    seen: List[FairlibEvent] = []
    for event_type in _STREAM_TYPES:
        bus.subscribe(event_type, seen.append)
    return seen


def _consume(
    llm: ChatModel,
    stream_filter: Optional[AbstractStreamFilter],
    *,
    bus: Optional[AgentEventBus] = None,
):
    return asyncio.run(
        asyncio.wait_for(
            consume_model_stream(
                llm,
                _MESSAGES,
                events=bus,
                source=StreamSource.PLANNER,
                step=3,
                stream_filter=stream_filter,
            ),
            30,
        )
    )


def _shape(seen: List[FairlibEvent]) -> List[tuple]:
    shape: List[tuple] = []
    for event in seen:
        if isinstance(event, (ModelStreamChunkEvent, ModelStreamAnswerEvent)):
            shape.append((type(event).__name__, event.text))
        elif isinstance(event, ModelStreamEndEvent):
            shape.append(("end", event.finish_reason))
        else:
            shape.append(("start",))
    return shape


def test_the_answer_text_is_published_as_the_filter_confirms_it() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    stream_filter = _OneLate()

    result = _consume(_model(["a", "bc", "d"]), stream_filter, bus=bus)

    assert result.text == "abcd"
    assert _shape(seen) == [
        ("start",),
        ("ModelStreamChunkEvent", "a"),
        ("ModelStreamChunkEvent", "bc"),
        ("ModelStreamAnswerEvent", "ab"),
        ("ModelStreamChunkEvent", "d"),
        ("ModelStreamAnswerEvent", "c"),
        ("ModelStreamAnswerEvent", "d"),
        ("end", StreamFinishReason.COMPLETED),
    ]
    answers = [e for e in seen if isinstance(e, ModelStreamAnswerEvent)]
    start = seen[0]
    assert {(e.stream_id, e.source, e.step) for e in answers} == {
        (start.stream_id, StreamSource.PLANNER, 3)  # pyright: ignore[reportAttributeAccessIssue]
    }
    assert stream_filter.fed == ["a", "bc", "d"]
    assert stream_filter.finished == 1


def test_without_a_filter_no_answer_text_is_published() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)

    result = _consume(_model(["a", "bc"]), None, bus=bus)

    assert result.text == "abc"
    assert not [e for e in seen if isinstance(e, ModelStreamAnswerEvent)]


def test_with_no_bus_the_filter_is_not_fed() -> None:
    stream_filter = _OneLate()

    result = _consume(_model(["a", "bc"]), stream_filter)

    assert result.text == "abc"
    assert (stream_filter.fed, stream_filter.finished) == ([], 0)


def test_a_stream_that_does_not_complete_never_finishes_its_filter() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    stream_filter = _OneLate()

    with pytest.raises(DegradedResponse):
        _consume(_model(["a", "bc"], end="raise"), stream_filter, bus=bus)

    assert _shape(seen)[-2:] == [
        ("ModelStreamAnswerEvent", "ab"),
        ("end", StreamFinishReason.DEGRADED),
    ]
    assert stream_filter.finished == 0


def test_a_cancelled_stream_never_finishes_its_filter() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    stream_filter = _OneLate()

    async def scenario() -> None:
        answered = asyncio.Event()
        bus.subscribe(ModelStreamAnswerEvent, lambda event: answered.set())
        task = asyncio.ensure_future(
            consume_model_stream(
                _model(["a", "bc"], end="stall"),
                _MESSAGES,
                events=bus,
                source=StreamSource.PLANNER,
                stream_filter=stream_filter,
            )
        )
        await asyncio.wait_for(answered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())

    assert _shape(seen)[-2:] == [
        ("ModelStreamAnswerEvent", "ab"),
        ("end", StreamFinishReason.CANCELLED),
    ]
    assert stream_filter.finished == 0


@pytest.mark.parametrize("member", ["feed", "finish"])
def test_a_filter_that_raises_untyped_is_refused_typed(member: str) -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    cause = ValueError("the filter broke")

    with pytest.raises(ConfigurationError) as caught:
        _consume(_model(["a", "bc"]), _Broken(member, cause), bus=bus)

    message = str(caught.value)
    assert f"_Broken.{member}" in message
    assert "ValueError" in message and "the filter broke" in message
    assert caught.value.__cause__ is cause
    assert _shape(seen)[-1] == ("end", StreamFinishReason.ERROR)


@pytest.mark.parametrize("member", ["feed", "finish"])
def test_a_filter_that_returns_no_text_is_refused_typed(member: str) -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)

    with pytest.raises(ConfigurationError, match=f"_Broken.{member} returned int"):
        _consume(_model(["a"]), _Broken(member, 3), bus=bus)

    assert _shape(seen)[-1] == ("end", StreamFinishReason.ERROR)


def test_a_typed_refusal_from_a_filter_reaches_the_caller_as_raised() -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    refusal = ConfigurationError("this filter has finished")

    with pytest.raises(ConfigurationError) as caught:
        _consume(_model(["a"]), _Broken("feed", refusal), bus=bus)

    assert caught.value is refusal
    assert _shape(seen)[-1] == ("end", StreamFinishReason.ERROR)


@pytest.mark.parametrize("member", ["feed", "finish"])
def test_a_degraded_response_from_a_filter_ends_the_stream_error(member: str) -> None:
    bus = AgentEventBus()
    seen = _recorded(bus)
    cause = DegradedResponse.for_kind(
        DegradedResponse.Kind.CONNECTION, "the filter says so", provider="filter"
    )

    with pytest.raises(ConfigurationError) as caught:
        _consume(_model(["a", "bc"]), _Broken(member, cause), bus=bus)

    assert f"_Broken.{member} raised DegradedResponse" in str(caught.value)
    assert caught.value.__cause__ is cause
    assert _shape(seen)[-1] == ("end", StreamFinishReason.ERROR)


@pytest.mark.parametrize("with_bus", [True, False])
def test_a_stream_filter_that_is_not_a_filter_is_refused_before_the_call(
    with_bus: bool,
) -> None:
    calls: List[ModelRequest] = []

    async def stream(request: ModelRequest) -> AsyncIterator[ModelEvent]:
        calls.append(request)
        yield ModelFinished(Message.assistant("x"), None)

    llm = ChatModel(FakeAdapter(stream), timeout=None)
    with pytest.raises(ConfigurationError, match="AbstractStreamFilter.*ReplyFormat"):
        _consume(
            llm,
            ReplyFormat.KEY_VALUE,  # pyright: ignore[reportArgumentType]
            bus=AgentEventBus() if with_bus else None,
        )
    assert calls == []


def test_the_answer_event_is_a_root_name_and_stays_out_of_the_trace() -> None:
    assert [f.name for f in dataclasses.fields(ModelStreamAnswerEvent)] == [
        "stream_id",
        "source",
        "text",
        "step",
    ]
    assert "ModelStreamAnswerEvent" in events_mod.__all__
    assert "ModelStreamAnswerEvent" in fairlib.__all__
    assert fairlib.ModelStreamAnswerEvent is ModelStreamAnswerEvent
    assert ModelStreamAnswerEvent not in _TRACE_EVENT_TYPES
    assert ModelStreamChunkEvent not in _TRACE_EVENT_TYPES
