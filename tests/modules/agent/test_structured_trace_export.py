# <NOT_REVIEWED>
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from fairlib.core.base_agent import BaseAgent
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import (
    OBSERVATION_MARKER_KEY,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent


def _fixed_output_tool(tool_name, schema, output):
    class _Tool(AbstractTool):
        name = tool_name
        description = "A read-only tool with a fixed output."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input) -> ToolOutput:
            return TextResult(result=output)

    return _Tool()


def _real_executor(*tools):
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry)


class _QueryInput(BaseModel):
    q: str


class _ListMemory(AbstractMemory):
    def __init__(self):
        self.history = []

    def add_message(self, message):
        self.history.append(message)

    async def aget_history(self):
        return list(self.history)

    def get_history(self):
        return list(self.history)

    def clear(self):
        self.history = []


@pytest.mark.asyncio
async def test_arun_with_trace_returns_append_only_event_trace():
    planner = MagicMock(
        spec=AbstractPlanner, tool_registry=None, llm=None, max_actions_per_turn=None
    )
    # A real executor wired only to the agent: the executor owns tool-event
    # emission, so the trace observes ToolCallPre/PostEvent from a genuine
    # dispatch rather than a mock that emits nothing.
    tool_executor = _real_executor(
        _fixed_output_tool("lookup", _QueryInput, "observation")
    )
    llm = MagicMock(spec=AbstractChatModel)
    memory = _ListMemory()

    calls = iter(
        [
            ToolCallBatch(
                thought=Thought(text="need tool"),
                actions=(Action(tool_name="lookup", tool_input={"q": "x"}),),
            ),
            FinalAnswer(text="done"),
        ]
    )

    async def _aplan(history, request, **kwargs):
        return next(calls)

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(
            role="assistant", content=getattr(item, "text", repr(item))
        )
    )
    planner.format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation_text(tool_name, observation),
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )

    agent = SimpleAgent(llm, planner, memory, tool_executor=tool_executor, max_steps=3)
    trace = await agent.arun_with_trace("explain it", trace_metadata={"demo": True})

    assert trace.status == "ok"
    assert trace.output == "done"
    assert trace.input == "explain it"
    assert trace.metadata == {"demo": True}
    assert [event.sequence for event in trace.events] == list(range(len(trace.events)))
    assert {event.event_type for event in trace.events} >= {
        "AgentStepEvent",
        "ToolCallPreEvent",
        "ToolCallPostEvent",
    }
    assert trace.steps[0].step == 0
    assert any(
        event.event_type == "ToolCallPostEvent" and event.payload["succeeded"] is True
        for event in trace.events
    )
    as_dict = trace.to_dict()
    assert as_dict["events"][0]["sequence"] == 0


@pytest.mark.asyncio
async def test_batch_turn_tool_events_bucket_under_the_agent_step():
    """A batch turn's tool events carry the agent loop step, so
    TraceRecorder buckets them under that step instead of scattering them
    across step-index buckets, and call_index addresses the position."""
    from fairlib.core.interfaces.tools import StringInput
    from fairlib.core.message import ToolCallBatch

    planner = MagicMock(
        spec=AbstractPlanner, tool_registry=None, llm=None, max_actions_per_turn=None
    )
    tool_executor = _real_executor(
        _fixed_output_tool("a", StringInput, "obs-a"),
        _fixed_output_tool("b", StringInput, "obs-b"),
    )
    llm = MagicMock(spec=AbstractChatModel)
    memory = _ListMemory()

    calls = iter(
        [
            ToolCallBatch(
                thought=Thought(text="two reads"),
                actions=(Action("a", "x"), Action("b", "y")),
            ),
            FinalAnswer(text="done"),
        ]
    )

    async def _aplan(history, request, **kwargs):
        return next(calls)

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(
            role="assistant", content=getattr(item, "text", repr(item))
        )
    )
    planner.format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="user",
            content=observation_text(tool_name, observation),
            metadata={OBSERVATION_MARKER_KEY: True},
        )
    )

    agent = SimpleAgent(llm, planner, memory, tool_executor=tool_executor, max_steps=3)
    trace = await agent.arun_with_trace("go")

    tool_events = [
        e
        for e in trace.events
        if e.event_type in ("ToolCallPreEvent", "ToolCallPostEvent")
    ]
    assert len(tool_events) == 4
    # Every tool event of the batch turn belongs to agent step 0.
    assert {e.payload["step"] for e in tool_events} == {0}
    assert sorted(
        e.payload["call_index"]
        for e in tool_events
        if e.event_type == "ToolCallPostEvent"
    ) == [0, 1]
    # The step buckets therefore contain the batch's tool events under the
    # dispatching step, not scattered across index-shaped buckets.
    step_zero = next(s for s in trace.steps if s.step == 0)
    assert (
        sum(
            1
            for e in step_zero.events
            if e.event_type in ("ToolCallPreEvent", "ToolCallPostEvent")
        )
        == 4
    )
    # The scheduling decision is part of the traced event set and buckets
    # under the same step.
    scheduled = [e for e in trace.events if e.event_type == "ToolBatchScheduledEvent"]
    assert len(scheduled) == 1
    assert scheduled[0].payload["batch_size"] == 2
    assert scheduled[0].payload["step"] == 0
    assert any(e.event_type == "ToolBatchScheduledEvent" for e in step_zero.events)
    from fairlib.core.events import (
        PlannerParseErrorEvent,
        ToolBatchScheduledEvent,
    )
    from fairlib.core.trace import _TRACE_EVENT_TYPES

    assert ToolBatchScheduledEvent in _TRACE_EVENT_TYPES
    # Parse errors bucket under their causal step too.
    assert "step" in PlannerParseErrorEvent.__dataclass_fields__


class _TraceableAgent(BaseAgent):
    async def arun(self, user_input):
        return "custom-agent-output"


@pytest.mark.asyncio
async def test_base_agent_subclass_can_arun_with_trace():
    agent = _TraceableAgent()
    agent.events = AgentEventBus()
    trace = await agent.arun_with_trace("hello", trace_metadata={"source": "base"})
    assert trace.status == "ok"
    assert trace.output == "custom-agent-output"
    assert trace.metadata == {"source": "base"}
    assert agent.last_trace is trace


class _StuckAgent(BaseAgent):
    async def arun(self, user_input):
        from fairlib.core.events import AgentStepEvent

        self.events.emit(AgentStepEvent(step=0, max_steps=3, history_length=0))
        await asyncio.sleep(60)
        return "never"


@pytest.mark.asyncio
async def test_a_cancelled_run_stores_its_trace_before_the_cancellation_propagates():
    agent = _StuckAgent()
    agent.events = AgentEventBus()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(agent.arun_with_trace("go"), timeout=0.1)
    trace = agent.last_trace
    assert trace is not None
    assert trace.status == "error"
    assert trace.error_type == "CancelledError"
    assert [record.event_type for record in trace.events] == ["AgentStepEvent"]
