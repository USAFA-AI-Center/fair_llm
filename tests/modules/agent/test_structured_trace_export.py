from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.agent.simple_agent import SimpleAgent


class _ListMemory:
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
    planner = MagicMock(spec=AbstractPlanner)
    tool_executor = MagicMock(spec=AbstractToolExecutor)
    llm = MagicMock(spec=AbstractChatModel)
    memory = _ListMemory()

    calls = iter([
        ToolCallBatch(
            thought=Thought(text="need tool"),
            actions=(Action(tool_name="lookup", tool_input={"q": "x"}),),
        ),
        FinalAnswer(text="done"),
    ])

    async def _aplan(history, request):
        return next(calls)

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(role="assistant", content=getattr(item, "text", repr(item)))
    )
    from fairlib.core.interfaces.executor import ToolCallResult
    from fairlib.core.interfaces.tools import SideEffect

    tool_executor.aexecute_batch = AsyncMock(
        return_value=[
            ToolCallResult(
                tool_name="lookup",
                observation="observation",
                succeeded=True,
                side_effect=SideEffect.READ_ONLY,
            )
        ]
    )

    agent = SimpleAgent(llm, planner, tool_executor, memory, max_steps=3)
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
    assert any(event.event_type == "ToolCallPostEvent" and event.payload["succeeded"] is True for event in trace.events)
    as_dict = trace.to_dict()
    assert as_dict["events"][0]["sequence"] == 0


@pytest.mark.asyncio
async def test_batch_turn_tool_events_bucket_under_the_agent_step():
    """Task 9.9: a batch turn's tool events carry the agent loop step, so
    TraceRecorder buckets them under that step instead of scattering them
    across step-index buckets, and call_index addresses the position."""
    from fairlib.core.interfaces.executor import ToolCallResult
    from fairlib.core.interfaces.tools import SideEffect
    from fairlib.core.message import ToolCallBatch

    planner = MagicMock(spec=AbstractPlanner)
    tool_executor = MagicMock(spec=AbstractToolExecutor)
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

    async def _aplan(history, request):
        return next(calls)

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(
            role="assistant", content=getattr(item, "text", repr(item))
        )
    )
    planner.format_observation_for_memory = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message(
            role="system", content=f"Observation: [{tool_name}] {observation}"
        )
    )

    def _result(name):
        return ToolCallResult(
            tool_name=name,
            observation=f"obs-{name}",
            succeeded=True,
            side_effect=SideEffect.READ_ONLY,
        )

    tool_executor.aexecute_batch = AsyncMock(
        return_value=[_result("a"), _result("b")]
    )

    agent = SimpleAgent(llm, planner, tool_executor, memory, max_steps=3)
    trace = await agent.arun_with_trace("go")

    tool_events = [
        e for e in trace.events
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
    assert sum(
        1
        for e in step_zero.events
        if e.event_type in ("ToolCallPreEvent", "ToolCallPostEvent")
    ) == 4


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
