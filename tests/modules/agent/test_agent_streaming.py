# <NOT_REVIEWED>
"""Agent-level streaming contract: retry streams and the rewrite path.

Locks the two behaviors the planner-level tests cannot see: a parse
retry produces a second, distinct stream within the same loop step, and
the validator-rewrite call streams with its own source and no step.
Also locks trace membership: stream start/end are traced, chunks are not.
"""

from types import SimpleNamespace
from typing import AsyncGenerator, Generator, List, Optional

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ModelStreamChunkEvent,
    ModelStreamEndEvent,
    ModelStreamStartEvent,
    StreamFinishReason,
    StreamSource,
    Verdict,
)
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.interfaces.planner import ReplyFormat
from fairlib.core.message import Message
from fairlib.core.trace import TraceRecorder
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner

KV_COMPLETION = (
    "Thought: I know the answer.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    'tool_input: {"text": "The answer is 42."}\n'
)


class ScriptedStreamModel(AbstractChatModel):
    """astream plays per-call scripts; ainvoke plays per-call responses."""

    def __init__(
        self,
        *,
        astream_scripts: Optional[List[List[str]]] = None,
        ainvoke_responses: Optional[List[str]] = None,
    ):
        self.astream_scripts = astream_scripts or [[KV_COMPLETION]]
        self.ainvoke_responses = ainvoke_responses or [KV_COMPLETION]
        self.astream_calls = 0
        self.ainvoke_calls = 0

    def invoke(self, messages, **kwargs):
        return Message(role="assistant", content=self.ainvoke_responses[0])

    async def ainvoke(self, messages, **kwargs):
        index = min(self.ainvoke_calls, len(self.ainvoke_responses) - 1)
        self.ainvoke_calls += 1
        return Message(role="assistant", content=self.ainvoke_responses[index])

    def stream(self, messages, **kwargs) -> Generator[Message, None, None]:
        yield Message(role="assistant", content=self.ainvoke_responses[0])

    async def astream(self, messages, **kwargs) -> AsyncGenerator[Message, None]:
        index = min(self.astream_calls, len(self.astream_scripts) - 1)
        self.astream_calls += 1
        for delta in self.astream_scripts[index]:
            yield Message(role="assistant", content=delta)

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
            adapter="ScriptedStreamModel",
            model_name="scripted",
            provider="mal",
            adapter_kwargs={},
        )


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
    llm = ScriptedStreamModel(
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
    llm = ScriptedStreamModel(astream_scripts=[["Better ", "answer."]])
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
    assert llm.astream_calls == 1


@pytest.mark.asyncio
async def test_agent_config_fallback_enables_rewrite_streaming(monkeypatch):
    from fairlib.core.config import settings

    monkeypatch.setattr(settings.streaming, "enabled", True)
    llm = ScriptedStreamModel(astream_scripts=[["Better ", "answer."]])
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
    llm = ScriptedStreamModel()
    bus = AgentEventBus()
    events = collect_stream_events(bus)
    agent = make_agent(llm, planner_stream=False, agent_stream=False, bus=bus)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    await agent.arun("hi", validator=validator)

    assert events == []
    assert llm.astream_calls == 0


@pytest.mark.asyncio
async def test_trace_records_stream_start_end_but_not_chunks():
    llm = ScriptedStreamModel()
    bus = AgentEventBus()
    agent = make_agent(llm, planner_stream=True, bus=bus)

    recorder = TraceRecorder(bus)
    recorder.start()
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


class NonTextRewriteModel(ScriptedStreamModel):
    """First ainvoke plays the planner turn; the rewrite call returns a
    response whose content is not text."""

    async def ainvoke(self, messages, **kwargs):
        self.ainvoke_calls += 1
        if self.ainvoke_calls == 1:
            return Message(role="assistant", content=KV_COMPLETION)
        return SimpleNamespace(content=None)


@pytest.mark.asyncio
async def test_rewrite_non_text_ainvoke_content_coerced_to_empty_text():
    # The streaming branch accumulates non-text rewrite content as "";
    # the ainvoke branch must return the same empty string, never a
    # non-string object, so the str-typed validator loop holds on both
    # paths.
    llm = NonTextRewriteModel()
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
    """Stream start and end name the model and join its request by digest."""

    @pytest.mark.asyncio
    async def test_start_and_end_carry_the_model_identity_and_the_request_digest(self):
        from fairlib.core.events import ModelRequestEvent
        from fairlib.core.streaming import consume_model_stream
        from tests.conformance.test_chat_model_conformance import ConformingFakeModel

        model = ConformingFakeModel()
        bus = AgentEventBus()
        starts, ends, requests = [], [], []
        bus.subscribe(ModelStreamStartEvent, starts.append)
        bus.subscribe(ModelStreamEndEvent, ends.append)
        bus.subscribe(ModelRequestEvent, requests.append)
        model.bind_event_bus(bus)
        messages = [Message(role="user", content="hi")]
        result = await consume_model_stream(
            model, messages, events=bus, source=StreamSource.PLANNER, step=0
        )
        assert result.text == "ready."
        (start,), (end,), (request,) = starts, ends, requests
        for event in (start, end):
            assert (event.model_name, event.provider) == ("fake-conforming-1", "fake")
            assert event.request_digest == request.request_digest
        assert end.usage is not None and end.usage.done_reason is not None

    @pytest.mark.asyncio
    async def test_without_a_bus_nothing_is_resolved(self):
        from fairlib.core.streaming import consume_model_stream

        model = ScriptedStreamModel(astream_scripts=[["a", "b"]])
        model.describe_config = lambda: (_ for _ in ()).throw(RuntimeError("no"))
        result = await consume_model_stream(
            model,
            [Message(role="user", content="hi")],
            events=None,
            source=StreamSource.PLANNER,
        )
        assert result.text == "ab"

    @pytest.mark.asyncio
    async def test_an_observed_stream_refuses_a_description_without_identity(self):
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.streaming import consume_model_stream

        model = ScriptedStreamModel(astream_scripts=[["a"]])
        model.describe_config = lambda: ModelDescription(
            adapter="x", model_name="", provider="", adapter_kwargs={}
        )
        with pytest.raises(ConfigurationError):
            await consume_model_stream(
                model,
                [Message(role="user", content="hi")],
                events=AgentEventBus(),
                source=StreamSource.PLANNER,
            )
        assert model.astream_calls == 0


class _UsageOnFinalChunkModel(ScriptedStreamModel):
    """A streaming model whose last chunk carries the call's usage record."""

    def __init__(self, usage, **kwargs):
        super().__init__(**kwargs)
        self.usage = usage

    async def astream(self, messages, **kwargs) -> AsyncGenerator[Message, None]:
        async for chunk in super().astream(messages, **kwargs):
            yield chunk
        yield Message(role="assistant", content="", usage=self.usage)


@pytest.mark.asyncio
async def test_a_streamed_approved_rewrite_is_stored_with_its_usage():
    from fairlib.core.message import Usage

    usage = Usage(prompt_tokens=13, completion_tokens=5, model="scripted")
    llm = _UsageOnFinalChunkModel(usage, astream_scripts=[["Better ", "answer."]])
    agent = make_agent(llm, planner_stream=False, agent_stream=True)

    verdicts = iter([Verdict.reject("be nicer"), Verdict.approve()])

    async def validator(text: str) -> Verdict:
        return next(verdicts)

    answer = await agent.arun("hi", validator=validator)

    assert answer == "Better answer."
    stored = agent.memory.get_history()[-1]
    assert stored.role == "assistant"
    assert "Better answer." in stored.content
    assert stored.usage == usage
