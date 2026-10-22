# <NOT_REVIEWED>
"""Contract tests for the planner's streaming consumption path.

The streaming path is opt-in: aplan consumes the model via astream,
emits ModelStream events on the bound bus, and hands the accumulated
text to the identical guard and parse path the ainvoke branch uses.
These tests lock the event contract (one start, contiguous chunks,
exactly one end per start) and every terminal outcome.
"""

import asyncio
from types import SimpleNamespace
from typing import AsyncGenerator, Generator, List, Optional

import pytest

from fairlib.core.errors import AdapterError, DegradedResponse, PlannerParseError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.planner import ReplyFormat
from fairlib.core.message import FinalAnswer, Message
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner

KV_COMPLETION = (
    "Thought: I know the answer.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    'tool_input: {"text": "The answer is 42."}\n'
)


class StreamStubModel(AbstractChatModel):
    """Scripted chat model: each astream call plays one delta script.

    A script entry that is a string becomes a delta Message; an entry
    that is an exception instance is raised at that point in the stream.
    astream_error, when set, is raised before the first chunk of every
    stream. ainvoke returns response_text and counts its calls.
    """

    def __init__(
        self,
        *,
        scripts: Optional[List[List[object]]] = None,
        astream_error: Optional[BaseException] = None,
        ainvoke_error: Optional[BaseException] = None,
        response_text: str = KV_COMPLETION,
        hang_after_first: bool = False,
        non_text_response: bool = False,
    ):
        self.scripts = scripts if scripts is not None else [[KV_COMPLETION]]
        self.astream_error = astream_error
        self.ainvoke_error = ainvoke_error
        self.response_text = response_text
        self.hang_after_first = hang_after_first
        self.non_text_response = non_text_response
        self.astream_calls = 0
        self.ainvoke_calls = 0

    def invoke(self, messages, **kwargs):
        return Message(role="assistant", content=self.response_text)

    async def ainvoke(self, messages, **kwargs):
        self.ainvoke_calls += 1
        if self.ainvoke_error is not None:
            raise self.ainvoke_error
        if self.non_text_response:
            # A non-conforming adapter shape: content is not text. The
            # stream helper must accumulate "" rather than crash.
            return SimpleNamespace(content=None)
        return Message(role="assistant", content=self.response_text)

    def stream(self, messages, **kwargs) -> Generator[Message, None, None]:
        yield Message(role="assistant", content=self.response_text)

    async def astream(self, messages, **kwargs) -> AsyncGenerator[Message, None]:
        self.astream_calls += 1
        if self.astream_error is not None:
            raise self.astream_error
        script = self.scripts[min(self.astream_calls - 1, len(self.scripts) - 1)]
        first = True
        for entry in script:
            if isinstance(entry, BaseException):
                raise entry
            yield Message(role="assistant", content=entry)
            if first and self.hang_after_first:
                first = False
                await asyncio.Event().wait()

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
            adapter="StreamStubModel",
            model_name="stub",
            provider="mal",
            adapter_kwargs={},
        )


def make_planner(llm, *, stream=True, bus=None):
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


@pytest.mark.asyncio
async def test_stream_off_by_default_uses_ainvoke_and_emits_no_stream_events():
    llm = StreamStubModel()
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, stream=None, bus=bus)

    result = await planner.aplan([], "hi")

    assert isinstance(result, FinalAnswer)
    assert llm.ainvoke_calls == 1
    assert llm.astream_calls == 0
    assert events == []


@pytest.mark.asyncio
async def test_explicit_stream_beats_settings_default(monkeypatch):
    from fairlib.core.config import settings

    monkeypatch.setattr(settings.streaming, "enabled", True)
    llm = StreamStubModel()
    planner = make_planner(llm, stream=False)

    await planner.aplan([], "hi")

    assert llm.astream_calls == 0
    assert llm.ainvoke_calls == 1


@pytest.mark.asyncio
async def test_stream_accumulates_and_parses_identically():
    deltas = [KV_COMPLETION[i : i + 7] for i in range(0, len(KV_COMPLETION), 7)]
    llm = StreamStubModel(scripts=[deltas])
    bus = AgentEventBus()
    collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    streamed = await planner.aplan([], "hi")
    baseline = await make_planner(StreamStubModel(), stream=False).aplan([], "hi")

    assert isinstance(streamed, FinalAnswer)
    assert streamed.text == baseline.text
    assert llm.astream_calls == 1
    assert llm.ainvoke_calls == 0


@pytest.mark.asyncio
async def test_stream_event_shapes():
    deltas = [
        "Thought: done\n",
        "Action:\ntool_name: final_answer\n",
        'tool_input: {"text": "ok"}\n',
    ]
    llm = StreamStubModel(scripts=[deltas])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    await planner.aplan([], "hi", step=7)

    starts = split(events, ModelStreamStartEvent)
    chunks = split(events, ModelStreamChunkEvent)
    ends = split(events, ModelStreamEndEvent)
    assert len(starts) == 1 and len(ends) == 1
    assert starts[0].source is StreamSource.PLANNER
    assert starts[0].step == 7
    assert starts[0].simulated is False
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
async def test_step_is_none_when_kwarg_omitted():
    llm = StreamStubModel()
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    await planner.aplan([], "hi")

    assert all(e.step is None for e in events)


@pytest.mark.asyncio
async def test_notimplemented_before_first_chunk_falls_back_simulated():
    llm = StreamStubModel(astream_error=NotImplementedError("no streaming"))
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    result = await planner.aplan([], "hi")

    assert isinstance(result, FinalAnswer)
    assert llm.ainvoke_calls == 1
    starts = split(events, ModelStreamStartEvent)
    chunks = split(events, ModelStreamChunkEvent)
    ends = split(events, ModelStreamEndEvent)
    assert starts[0].simulated is True and ends[0].simulated is True
    assert len(chunks) == 1
    assert chunks[0].text == KV_COMPLETION
    assert ends[0].finish_reason is StreamFinishReason.COMPLETED
    assert ends[0].chunk_count == 1


@pytest.mark.asyncio
async def test_pre_first_chunk_failure_emits_nothing_and_propagates():
    # A DegradedResponse before any chunk (auth failure, connection
    # refused) means the stream never opened: zero events, typed error
    # propagates - unlike NotImplementedError, which commits to replay.
    llm = StreamStubModel(astream_error=DegradedResponse("auth failed"))
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan([], "hi")

    assert events == []
    assert llm.ainvoke_calls == 0


@pytest.mark.asyncio
async def test_non_text_simulated_replay_accumulates_empty():
    llm = StreamStubModel(
        astream_error=NotImplementedError("no streaming"),
        non_text_response=True,
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(PlannerParseError) as excinfo:
        await planner.aplan([], "hi")

    assert excinfo.value.raw_output == ""
    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.COMPLETED
    assert ends[0].chunk_count == 0
    assert ends[0].total_chars == 0
    assert split(events, ModelStreamChunkEvent) == []


@pytest.mark.asyncio
async def test_simulated_replay_failure_still_closes_the_stream():
    llm = StreamStubModel(
        astream_error=NotImplementedError("no streaming"),
        ainvoke_error=DegradedResponse("provider down"),
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan([], "hi")

    # NotImplementedError committed the call to the simulated mode, so the
    # replay failure still produces a matched start/end pair.
    starts = split(events, ModelStreamStartEvent)
    ends = split(events, ModelStreamEndEvent)
    assert len(starts) == 1 and len(ends) == 1
    assert starts[0].simulated is True and ends[0].simulated is True
    assert ends[0].finish_reason is StreamFinishReason.DEGRADED
    assert ends[0].chunk_count == 0
    assert split(events, ModelStreamChunkEvent) == []


@pytest.mark.asyncio
async def test_simulated_replay_unexpected_error_closes_with_error_reason():
    llm = StreamStubModel(
        astream_error=NotImplementedError("no streaming"),
        ainvoke_error=ValueError("adapter bug"),
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(ValueError):
        await planner.aplan([], "hi")

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.ERROR
    assert ends[0].simulated is True


@pytest.mark.asyncio
async def test_notimplemented_after_first_chunk_propagates():
    llm = StreamStubModel(scripts=[["partial ", NotImplementedError("late")]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(NotImplementedError):
        await planner.aplan([], "hi")

    # No second model invocation: falling back after a chunk would run
    # the model twice.
    assert llm.ainvoke_calls == 0
    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.ERROR
    assert ends[0].chunk_count == 1


@pytest.mark.asyncio
async def test_midstream_degraded_discards_partial_and_raises():
    llm = StreamStubModel(scripts=[["partial ", DegradedResponse("boom")]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(DegradedResponse):
        await planner.aplan([], "hi")

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.DEGRADED
    assert ends[0].chunk_count == 1
    assert ends[0].total_chars == 0


@pytest.mark.asyncio
async def test_empty_stream_emits_end_then_parse_error():
    llm = StreamStubModel(scripts=[[]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(PlannerParseError) as excinfo:
        await planner.aplan([], "hi")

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
    llm = StreamStubModel(scripts=[deltas])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    result = await planner.aplan([], "hi")

    assert isinstance(result, FinalAnswer)
    chunks = split(events, ModelStreamChunkEvent)
    assert [c.text for c in chunks] == [deltas[1], deltas[3]]
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert split(events, ModelStreamEndEvent)[0].chunk_count == 2


@pytest.mark.asyncio
async def test_cancellation_mid_stream_emits_end_and_propagates():
    llm = StreamStubModel(scripts=[["partial ", "never seen"]], hang_after_first=True)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    task = asyncio.create_task(planner.aplan([], "hi"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.CANCELLED
    assert ends[0].chunk_count == 1


@pytest.mark.asyncio
async def test_no_bus_bound_still_streams_and_parses():
    llm = StreamStubModel()
    planner = make_planner(llm, bus=None)

    result = await planner.aplan([], "hi")

    assert isinstance(result, FinalAnswer)
    assert llm.astream_calls == 1


class _NoneChunkModel(StreamStubModel):
    """Yields a malformed None chunk mid-stream; records finalization."""

    def __init__(self, entries):
        super().__init__()
        self.entries = entries
        self.finalized = False

    async def astream(self, messages, **kwargs):
        self.astream_calls += 1
        try:
            for entry in self.entries:
                yield entry
        finally:
            self.finalized = True


@pytest.mark.asyncio
async def test_none_chunk_fails_loudly_and_closes_the_generator():
    # A yielded None must not silently truncate the response as an
    # end-of-stream: it closes the stream with end(ERROR), propagates as
    # a typed AdapterError (a malformed provider chunk is an adapter
    # failure a caller routes by type), and the abandoned generator is
    # finalized (aclose), so adapter cleanup runs.
    llm = _NoneChunkModel(
        [
            Message(role="assistant", content="a"),
            None,
            Message(role="assistant", content="b"),
        ]
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    with pytest.raises(AdapterError) as excinfo:
        await planner.aplan([], "hi")
    assert "None" in (excinfo.value.raw_output or "")

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.ERROR
    assert ends[0].chunk_count == 1
    assert llm.finalized is True


@pytest.mark.asyncio
async def test_non_text_content_chunk_is_skipped_mid_stream():
    # A conforming chunk OBJECT whose content is not text is skipped
    # without an index gap - only a None chunk object fails loudly.
    llm = _NoneChunkModel(
        [
            Message(role="assistant", content="Thought: done\n"),
            SimpleNamespace(content=None),
            Message(
                role="assistant",
                content='Action:\ntool_name: final_answer\ntool_input: {"text": "ok"}\n',
            ),
        ]
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    result = await planner.aplan([], "hi")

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
            StreamStubModel(scripts=[[KV_COMPLETION[:i], KV_COMPLETION[i:]]]), bus=bus
        )
        for i in (5, 9, 13)
    ]

    await asyncio.gather(*(p.aplan([], "hi") for p in planners))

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


class _HangingReplayModel(StreamStubModel):
    """No astream support; ainvoke hangs so cancellation can hit the replay."""

    def __init__(self):
        super().__init__(astream_error=NotImplementedError("no streaming"))

    async def ainvoke(self, messages, **kwargs):
        self.ainvoke_calls += 1
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_simulated_replay_cancellation_closes_with_cancelled():
    llm = _HangingReplayModel()
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    planner = make_planner(llm, bus=bus)

    task = asyncio.create_task(planner.aplan([], "hi"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    ends = split(events, ModelStreamEndEvent)
    assert len(ends) == 1
    assert ends[0].finish_reason is StreamFinishReason.CANCELLED
    assert ends[0].simulated is True
