from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import AgentStepEvent, ToolCallPostEvent, ToolCallPreEvent
from fairlib.core.base_agent import BaseAgent
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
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
        (Thought(text="need tool"), Action(tool_name="lookup", tool_input={"q": "x"})),
        FinalAnswer(text="done"),
    ])

    async def _aplan(history, request):
        return next(calls)

    planner.aplan = AsyncMock(side_effect=_aplan)
    planner.format_turn_for_memory = MagicMock(
        side_effect=lambda item: Message(role="assistant", content=getattr(item, "text", repr(item)))
    )
    tool_executor.aexecute = AsyncMock(return_value="observation")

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
