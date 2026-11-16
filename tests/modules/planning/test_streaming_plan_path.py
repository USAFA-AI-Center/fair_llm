# tests/modules/planning/test_streaming_plan_path.py
"""Contract tests for the planner's streaming consumption path.

The streaming path is opt-in: aplan consumes the model via astream,
emits ModelStream events on the bound bus, and hands the accumulated
text to the identical guard and parse path the ainvoke branch uses.
These tests lock the event contract (one start, contiguous chunks,
one end after that start on every outcome driven here) and every
terminal outcome.
"""

import asyncio
from typing import Any, AsyncGenerator, List, Optional, Sequence, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, DegradedResponse, PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.message import FinalAnswer, Message
from fairlib.core.model_events import (
    ModelFinished,
    ModelRequest,
    TextDelta,
    ThinkingDelta,
)
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelDescription
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.fake_adapter import FakeAdapter

KV_COMPLETION = (
    "Thought: I know the answer.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    'tool_input: {"text": "The answer is 42."}\n'
)


def stream_stub(
    *,
    scripts: Optional[Sequence[Sequence[Union[str, Exception]]]] = None,
    astream_error: Optional[Exception] = None,
    response_text: str = KV_COMPLETION,
    hang_after_first: bool = False,
) -> FakeAdapter:
    """An adapter whose each stream plays one delta script.

    A script entry that is a string becomes a TextDelta; an entry that is an
    exception instance is raised at that point in the stream. astream_error, when
    set, is raised before the first delta of every stream. A call that does not
    stream answers response_text.
    """
    played = scripts if scripts is not None else [[KV_COMPLETION]]

    async def answer(request: ModelRequest) -> AsyncGenerator[object, None]:
        if not adapter.streamed[-1]:
            yield ModelFinished(Message.assistant(response_text))
            return
        if astream_error is not None:
            raise astream_error
        streams = adapter.streamed.count(True)
        first = True
        for entry in played[min(streams - 1, len(played) - 1)]:
            if isinstance(entry, Exception):
                raise entry
            yield TextDelta(entry)
            if first and hang_after_first:
                first = False
                await asyncio.Event().wait()
        yield ModelFinished(Message.assistant(""))

    adapter = FakeAdapter(
        answer, description=ModelDescription("stream_stub_model", "stub", "mal", {})
    )
    return adapter


def stream_stub_model(**script: Any) -> ChatModel:
    """A ChatModel over stream_stub, for a test that reads nothing it recorded."""
    return ChatModel(stream_stub(**script))


def make_planner(
    llm: ChatModel,
    *,
    stream: Optional[bool] = True,
    bus: Optional[AgentEventBus] = None,
) -> ReActPlanner:
    planner = ReActPlanner(
        llm, ToolRegistry(), reply_format=ReplyFormat.KEY_VALUE, stream=stream
    )
    if bus is not None:
        planner.bind_event_bus(bus)
    return planner


def collect_stream_events(bus) -> List[object]:
    events: List[object] = []
    for event_type in (
        ModelStreamStartEvent,
        ModelStreamChunkEvent,
        ModelStreamEndEvent,
    ):
        bus.subscribe(event_type, events.append)
    return events


def split(events, event_type):
    return [e for e in events if isinstance(e, event_type)]


def assert_degraded_before_a_chunk(events) -> None:
    """The stream's events for a DegradedResponse out of its first pull."""
    start, end = events
    assert isinstance(start, ModelStreamStartEvent)
    assert isinstance(end, ModelStreamEndEvent)
    assert end.stream_id == start.stream_id
    assert end.finish_reason is StreamFinishReason.DEGRADED
    assert end.chunk_count == 0


@pytest.mark.asyncio
async def test_stream_off_by_default_uses_ainvoke_and_emits_no_stream_events():
    adapter = stream_stub()
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, stream=None, bus=bus)

    result = await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert isinstance(result, FinalAnswer)
    assert adapter.streamed.count(False) == 1
    assert adapter.streamed.count(True) == 0
    assert events == []


@pytest.mark.asyncio
async def test_explicit_stream_beats_settings_default(monkeypatch):
    from fairlib.core.config import settings

    monkeypatch.setattr(settings.streaming, "enabled", True)
    adapter = stream_stub()
    llm = ChatModel(adapter)
    planner = make_planner(llm, stream=False)

    await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert adapter.streamed.count(True) == 0
    assert adapter.streamed.count(False) == 1


@pytest.mark.asyncio
async def test_stream_accumulates_and_parses_identically():
    deltas = [KV_COMPLETION[i : i + 7] for i in range(0, len(KV_COMPLETION), 7)]
    adapter = stream_stub(scripts=[deltas])
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    streamed = await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )
    baseline = await make_planner(stream_stub_model(), stream=False).aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert isinstance(streamed, FinalAnswer)
    assert isinstance(baseline, FinalAnswer)
    assert streamed.text == baseline.text
    assert adapter.streamed.count(True) == 1
    assert adapter.streamed.count(False) == 0


@pytest.mark.asyncio
async def test_stream_event_shapes():
    deltas = [
        "Thought: done\n",
        "Action:\ntool_name: final_answer\n",
        'tool_input: {"text": "ok"}\n',
    ]
    llm = stream_stub_model(scripts=[deltas])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=7, generation_options={}
    )

    starts = split(events, ModelStreamStartEvent)
    chunks = split(events, ModelStreamChunkEvent)
    ends = split(events, ModelStreamEndEvent)
    assert len(starts) == 1 and len(ends) == 1
    assert starts[0].source is StreamSource.PLANNER
    assert starts[0].step == 7
    assert [c.text for c in chunks] == deltas
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert {c.stream_id for c in chunks} == {starts[0].stream_id}
    assert all(c.step == 7 for c in chunks)
    assert ends[0].stream_id == starts[0].stream_id
    assert ends[0].finish_reason is StreamFinishReason.COMPLETED
    assert ends[0].chunk_count == 3
    assert ends[0].total_chars == len("".join(deltas))
    assert ends[0].step == 7
    # Ordering: start before every chunk, end last.
    assert events[0] is starts[0] and events[-1] is ends[0]


@pytest.mark.asyncio
async def test_notimplemented_before_the_first_chunk_is_an_ordinary_failure():
    # A model with no native stream yields one chunk, so nothing reads this as
    # a request to call the model some other way.
    adapter = stream_stub(astream_error=NotImplementedError("no streaming"))
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    assert_degraded_before_a_chunk(events)
    assert adapter.streamed.count(False) == 0


@pytest.mark.asyncio
async def test_notimplemented_out_of_an_adapter_is_typed_by_chat_model():
    # One step in the script, so a second call of the adapter would read as the
    # script running out.
    llm = ChatModel(ScriptedAdapter([NotImplementedError("no streaming")]))
    bus = AgentEventBus()
    events = collect_stream_events(bus)

    with pytest.raises(DegradedResponse) as caught:
        await consume_model_stream(
            llm, [Message.user("hi")], events=bus, source=StreamSource.PLANNER
        )

    assert type(caught.value.__cause__) is NotImplementedError
    assert_degraded_before_a_chunk(events)


@pytest.mark.asyncio
async def test_pre_first_chunk_failure_emits_a_start_and_a_degraded_end_and_propagates():
    # A DegradedResponse before any chunk (auth failure, connection refused)
    # was a call that went out and failed, so it has its start and its end, and
    # the typed error propagates.
    adapter = stream_stub(astream_error=DegradedResponse("auth failed"))
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    assert_degraded_before_a_chunk(events)
    assert adapter.streamed.count(False) == 0


@pytest.mark.asyncio
async def test_notimplemented_after_first_chunk_is_typed_and_ends_the_stream():
    adapter = stream_stub(scripts=[["partial ", NotImplementedError("late")]])
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    assert adapter.streamed.count(False) == 0
    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.DEGRADED
    assert ends[0].chunk_count == 1


@pytest.mark.asyncio
async def test_midstream_degraded_discards_partial_and_raises():
    llm = stream_stub_model(scripts=[["partial ", DegradedResponse("boom")]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.DEGRADED
    assert ends[0].chunk_count == 1
    assert ends[0].total_chars == 0


@pytest.mark.asyncio
async def test_empty_stream_emits_end_then_parse_error():
    llm = stream_stub_model(scripts=[[]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(PlannerParseError) as excinfo:
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    assert excinfo.value.raw_output == ""
    starts = split(events, ModelStreamStartEvent)
    ends = split(events, ModelStreamEndEvent)
    assert len(starts) == 1 and len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.COMPLETED
    assert ends[0].chunk_count == 0
    assert ends[0].total_chars == 0


@pytest.mark.asyncio
async def test_empty_deltas_are_skipped_without_index_gaps():
    deltas = [
        "",
        "Thought: done\n",
        "",
        'Action:\ntool_name: final_answer\ntool_input: {"text": "ok"}\n',
    ]
    llm = stream_stub_model(scripts=[deltas])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    result = await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert isinstance(result, FinalAnswer)
    chunks = split(events, ModelStreamChunkEvent)
    assert [c.text for c in chunks] == [deltas[1], deltas[3]]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert split(events, ModelStreamEndEvent)[0].chunk_count == 2


@pytest.mark.asyncio
async def test_cancellation_mid_stream_emits_end_and_propagates():
    llm = stream_stub_model(scripts=[["partial ", "never seen"]], hang_after_first=True)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    task = asyncio.create_task(
        planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.CANCELLED
    assert ends[0].chunk_count == 1


@pytest.mark.asyncio
async def test_no_bus_bound_still_streams_and_parses():
    adapter = stream_stub()
    llm = ChatModel(adapter)
    planner = make_planner(llm, bus=None)

    result = await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert isinstance(result, FinalAnswer)
    assert adapter.streamed.count(True) == 1


def _closing_adapter(entries: List[object]) -> tuple[FakeAdapter, List[bool]]:
    """An adapter that yields entries as they are, and the list its close appends to."""
    closed: List[bool] = []

    async def answer(request: ModelRequest) -> AsyncGenerator[object, None]:
        try:
            for entry in entries:
                yield entry
            yield ModelFinished(Message.assistant(""))
        finally:
            closed.append(True)

    return FakeAdapter(answer), closed


@pytest.mark.asyncio
async def test_none_chunk_fails_loudly_and_closes_the_generator():
    # A yielded None must not silently truncate the response as an
    # end-of-stream: it closes the stream with end(ERROR), propagates as
    # a typed AdapterError (a malformed provider chunk is an adapter
    # failure a caller routes by type), and the abandoned generator is
    # finalized (aclose), so adapter cleanup runs.
    adapter, closed = _closing_adapter([TextDelta("a"), None, TextDelta("b")])
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(AdapterError, match="NoneType"):
        await planner.aplan(
            [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
        )

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.ERROR
    assert ends[0].chunk_count == 1
    assert closed == [True]


@pytest.mark.asyncio
async def test_non_text_content_chunk_is_skipped_mid_stream():
    # A chunk whose content is not text, the model's reasoning here, is skipped
    # without an index gap.
    adapter, _closed = _closing_adapter(
        [
            TextDelta("Thought: done\n"),
            ThinkingDelta("reasoning"),
            TextDelta('Action:\ntool_name: final_answer\ntool_input: {"text": "ok"}\n'),
        ]
    )
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    result = await planner.aplan(
        [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
    )

    assert isinstance(result, FinalAnswer)
    chunks = split(events, ModelStreamChunkEvent)
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert split(events, ModelStreamEndEvent)[0].chunk_count == 2


@pytest.mark.asyncio
async def test_concurrent_streams_get_unique_ids():
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planners = [
        make_planner(
            stream_stub_model(scripts=[[KV_COMPLETION[:i], KV_COMPLETION[i:]]]), bus=bus
        )
        for i in (5, 9, 13)
    ]

    await asyncio.gather(
        *(
            p.aplan(
                [Message.user("hi")], Message.user("hi"), step=0, generation_options={}
            )
            for p in planners
        )
    )

    starts = split(events, ModelStreamStartEvent)
    assert len(starts) == 3
    assert len({s.stream_id for s in starts}) == 3
    # Per-stream chunk indices stay contiguous under interleaving.
    for start in starts:
        indices = [
            c.chunk_index
            for c in split(events, ModelStreamChunkEvent)
            if c.stream_id == start.stream_id
        ]
        assert indices == list(range(len(indices)))
