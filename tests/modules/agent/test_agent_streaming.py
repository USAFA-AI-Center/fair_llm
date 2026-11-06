# <NOT_REVIEWED>
"""Agent-level streaming contract: retry streams and the rewrite path.

Locks the two behaviors the planner-level tests cannot see: a parse
retry produces a second, distinct stream within the same loop step, and
the validator-rewrite call streams with its own source and no step.
Also locks trace membership: stream start/end are traced, chunks are not.
"""

from typing import Any, List, Optional

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelInvocationEvent,
    ModelInvocationOutcome,
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
    Verdict,
)
from fairlib.core.message import Message, ThinkingBlock, Usage
from fairlib.core.model_events import ModelFinished, ModelRequest, TextDelta
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.trace import TraceRecorder
from fairlib.core.types import ModelDescription
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.fake_adapter import FakeAdapter

KV_COMPLETION = (
    "Thought: I know the answer.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    'tool_input: {"text": "The answer is 42."}\n'
)


def scripted_stream_adapter(
    *,
    astream_scripts: Optional[List[List[str]]] = None,
    ainvoke_responses: Optional[List[Any]] = None,
    usage: Optional[Usage] = None,
) -> FakeAdapter:
    """An adapter whose streams play per-call scripts and whose other calls play responses.

    usage, when set, is what each stream's finish reports.
    """
    scripts = astream_scripts or [[KV_COMPLETION]]
    responses = ainvoke_responses or [KV_COMPLETION]

    def answer(request: ModelRequest) -> Any:
        if adapter.streamed[-1]:
            played = scripts[min(adapter.streamed.count(True), len(scripts)) - 1]
            return (
                *(TextDelta(delta) for delta in played),
                ModelFinished(Message.assistant(""), usage),
            )
        return responses[min(adapter.streamed.count(False), len(responses)) - 1]

    adapter = FakeAdapter(
        answer,
        description=ModelDescription("scripted_stream_model", "scripted", "mal", {}),
    )
    return adapter


def scripted_stream_model(**script: Any) -> ChatModel:
    """A ChatModel over scripted_stream_adapter, for a test that reads nothing it recorded."""
    return ChatModel(scripted_stream_adapter(**script))


def make_agent(llm, *, planner_stream=False, agent_stream=None, bus=None):
    registry = ToolRegistry()
    planner = ReActPlanner(
        llm, registry, reply_format=ReplyFormat.KEY_VALUE, stream=planner_stream
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        events=bus,
        stream=agent_stream,
    )


def collect_stream_events(bus) -> List[object]:
    events: List[object] = []
    for event_type in (
        ModelStreamStartEvent,
        ModelStreamChunkEvent,
        ModelStreamEndEvent,
    ):
        bus.subscribe(event_type, events.append)
    return events


@pytest.mark.asyncio
async def test_parse_retry_emits_two_distinct_streams():
    llm = scripted_stream_model(
        astream_scripts=[["complete nonsense with no action"], [KV_COMPLETION]]
    )
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    agent = make_agent(llm, planner_stream=True, bus=bus)

    answer = await agent.arun("hi")

    assert answer == "The answer is 42."
    starts = [e for e in events if isinstance(e, ModelStreamStartEvent)]
    ends = [e for e in events if isinstance(e, ModelStreamEndEvent)]
    assert len(starts) == 2 and len(ends) == 2
    # A retry is a NEW stream: distinct id, stamped with the loop step it
    # ran on (the corrective re-prompt advances the step).
    assert starts[0].stream_id != starts[1].stream_id
    assert [s.step for s in starts] == [0, 1]
    assert all(s.source is StreamSource.PLANNER for s in starts)
    # Both streams COMPLETED: the parse failure happens after the stream.
    assert all(e.finish_reason is StreamFinishReason.COMPLETED for e in ends)


@pytest.mark.asyncio
async def test_validator_rewrite_streams_with_own_source_and_no_step():
    adapter = scripted_stream_adapter(astream_scripts=[["Better ", "answer."]])
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    agent = make_agent(llm, planner_stream=False, agent_stream=True, bus=bus)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    answer = await agent.arun("hi", validator=validator)

    assert answer == "Better answer."
    # Planner ran non-streaming; the only stream is the rewrite.
    starts = [e for e in events if isinstance(e, ModelStreamStartEvent)]
    chunks = [e for e in events if isinstance(e, ModelStreamChunkEvent)]
    assert len(starts) == 1
    assert starts[0].source is StreamSource.VALIDATOR_REWRITE
    assert starts[0].step is None
    assert [c.text for c in chunks] == ["Better ", "answer."]
    assert adapter.streamed.count(True) == 1


@pytest.mark.asyncio
async def test_agent_config_fallback_enables_rewrite_streaming(monkeypatch):
    from fairlib.core.config import settings

    monkeypatch.setattr(settings.streaming, "enabled", True)
    llm = scripted_stream_model(astream_scripts=[["Better ", "answer."]])
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    # stream=None on the agent falls back to the (patched) config True;
    # the planner is constructed with an explicit False so the only
    # streaming path is the agent-owned rewrite.
    agent = make_agent(llm, planner_stream=False, agent_stream=None, bus=bus)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    answer = await agent.arun("hi", validator=validator)

    assert answer == "Better answer."
    starts = [e for e in events if isinstance(e, ModelStreamStartEvent)]
    assert len(starts) == 1
    assert starts[0].source is StreamSource.VALIDATOR_REWRITE


@pytest.mark.asyncio
async def test_agent_explicit_false_beats_settings_true(monkeypatch):
    from fairlib.core.config import settings

    monkeypatch.setattr(settings.streaming, "enabled", True)
    adapter = scripted_stream_adapter()
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    agent = make_agent(llm, planner_stream=False, agent_stream=False, bus=bus)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    await agent.arun("hi", validator=validator)

    assert events == []
    assert adapter.streamed.count(True) == 0


@pytest.mark.asyncio
async def test_trace_records_stream_start_end_but_not_chunks():
    llm = scripted_stream_model()
    bus = AgentEventBus()
    agent = make_agent(llm, planner_stream=True, bus=bus)

    with TraceRecorder(bus) as recorder:
        await agent.arun("hi")
    trace = recorder.finish(input_text="hi", output="done")

    event_types = {e.event_type for e in trace.events}
    assert "ModelStreamStartEvent" in event_types
    assert "ModelStreamEndEvent" in event_types
    assert "ModelStreamChunkEvent" not in event_types
    # Stream events bucket under the loop step they were stamped with.
    stream_records = [
        e for e in trace.events if e.event_type == "ModelStreamStartEvent"
    ]
    assert all(e.payload["step"] is not None for e in stream_records)


@pytest.mark.asyncio
async def test_a_rewrite_reply_holding_no_text_is_the_empty_string():
    # The streaming branch accumulates non-text rewrite content as "";
    # the ainvoke branch must return the same empty string, so the str-typed
    # validator loop holds on both paths.
    llm = scripted_stream_model(
        ainvoke_responses=[
            KV_COMPLETION,
            Message(role="assistant", content=(ThinkingBlock("reasoning"),)),
        ]
    )
    agent = make_agent(llm, planner_stream=False, agent_stream=False)

    seen: List[object] = []
    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        seen.append(text)
        return next(verdicts)

    answer = await agent.arun("hi", validator=validator)

    assert answer == ""
    assert seen == ["The answer is 42.", ""]


class TestStreamEventIdentity:
    """Stream start, end and the call's record name the model and join its request by digest."""

    @pytest.mark.asyncio
    async def test_start_and_end_carry_the_model_identity_and_the_request_digest(self):
        from fairlib.core.events import ModelInvocationEvent, ModelRequestEvent
        from fairlib.core.streaming import consume_model_stream

        model = ChatModel(ScriptedAdapter(["ready."]))
        bus = AgentEventBus()
        starts, ends, requests, records = [], [], [], []
        bus.subscribe(ModelStreamStartEvent, starts.append)
        bus.subscribe(ModelStreamEndEvent, ends.append)
        bus.subscribe(ModelRequestEvent, requests.append)
        bus.subscribe(ModelInvocationEvent, records.append)
        model.bind_event_bus(bus)
        messages = [Message.user("hi")]
        result = await consume_model_stream(
            model, messages, events=bus, source=StreamSource.PLANNER, step=0
        )
        assert result.text == "ready."
        (start,), (end,), (request,), (record,) = starts, ends, requests, records
        for event in (start, end, record):
            assert (event.model_name, event.provider) == ("scripted", "scripted")
            assert event.request_digest == request.request_digest
        assert record.usage is not None and record.usage.done_reason is not None

    @pytest.mark.asyncio
    async def test_without_a_bus_nothing_is_resolved(self):
        from fairlib.core.streaming import consume_model_stream

        adapter = scripted_stream_adapter(astream_scripts=[["a", "b"]])
        model = ChatModel(adapter)
        adapter.describe_config = lambda: (_ for _ in ()).throw(RuntimeError("no"))
        result = await consume_model_stream(
            model,
            [Message.user("hi")],
            events=None,
            source=StreamSource.PLANNER,
        )
        assert result.text == "ab"

    @pytest.mark.asyncio
    async def test_an_observed_stream_refuses_a_description_without_identity(self):
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.streaming import consume_model_stream

        adapter = scripted_stream_adapter(astream_scripts=[["a"]])
        model = ChatModel(adapter)
        adapter.describe_config = lambda: ModelDescription(
            adapter="x", model_name="", provider="", adapter_kwargs={}
        )
        with pytest.raises(ConfigurationError):
            await consume_model_stream(
                model,
                [Message.user("hi")],
                events=AgentEventBus(),
                source=StreamSource.PLANNER,
            )
        assert adapter.requests == []


@pytest.mark.asyncio
async def test_a_streamed_approved_rewrite_is_stored_with_its_usage():
    from fairlib.core.message import Usage

    usage = Usage(prompt_tokens=13, completion_tokens=5, model="scripted")
    llm = scripted_stream_model(usage=usage, astream_scripts=[["Better ", "answer."]])
    agent = make_agent(llm, planner_stream=False, agent_stream=True)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    answer = await agent.arun("hi", validator=validator)

    assert answer == "Better answer."
    stored = agent.memory.get_history()[-1]
    assert stored.role == "assistant"
    assert "Better answer." in stored.text
    assert stored.usage == usage


@pytest.mark.asyncio
async def test_each_streamed_planner_step_publishes_one_invocation():
    usage = Usage(prompt_tokens=11, completion_tokens=4, model="scripted")
    llm = scripted_stream_model(
        usage=usage,
        astream_scripts=[["complete nonsense with no action"], [KV_COMPLETION]],
    )
    bus = AgentEventBus()
    starts: List[ModelStreamStartEvent] = []
    invocations: List[ModelInvocationEvent] = []
    bus.subscribe(ModelStreamStartEvent, starts.append)
    bus.subscribe(ModelInvocationEvent, invocations.append)
    agent = make_agent(llm, planner_stream=True, bus=bus)

    answer = await agent.arun("hi")

    assert answer == "The answer is 42."
    assert [start.step for start in starts] == [0, 1]
    assert [event.request_digest for event in invocations] == [
        start.request_digest for start in starts
    ]
    assert [event.outcome for event in invocations] == [
        ModelInvocationOutcome.COMPLETED,
        ModelInvocationOutcome.COMPLETED,
    ]
    assert [event.usage for event in invocations] == [usage, usage]
