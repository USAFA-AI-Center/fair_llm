# <NOT_REVIEWED>
"""AbstractAgent.events: the bus a run publishes on, declared on the agent contract."""

from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.trace import TraceRecorder
from fairlib.core.types import ModelNeeds
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class _NoBusAgent(AbstractAgent):
    def __init__(self):
        self.ran = False

    async def arun(self, user_input, **kwargs):
        self.ran = True
        return "ran"


class _BusAgent(AbstractAgent):
    def __init__(self):
        self.events = AgentEventBus()

    async def arun(self, user_input, **kwargs):
        self.events.emit(AgentStepEvent(step=0, max_steps=1, history_length=0))
        return "traced"


def _planner():
    return MagicMock(
        spec=AbstractPlanner,
        tool_registry=None,
        llm=None,
        max_actions_per_turn=None,
        model_needs=ModelNeeds(),
    )


def test_an_agent_that_sets_no_bus_reads_none():
    agent = _NoBusAgent()
    assert agent.events is None
    assert getattr(agent, "events", "unset") is None


@pytest.mark.asyncio
async def test_a_recorder_for_an_agent_with_no_bus_refuses_before_arun_runs():
    agent = _NoBusAgent()
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        TraceRecorder(agent.events)
    assert agent.ran is False


class _ShadowedEventsAgent(_NoBusAgent):
    events = "not a bus"


@pytest.mark.asyncio
async def test_a_recorder_refuses_an_events_shadowed_by_a_non_bus():
    agent = _ShadowedEventsAgent()
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        TraceRecorder(agent.events)
    assert agent.ran is False
    recorder = TraceRecorder(AgentEventBus())
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        await recorder.arun(agent, "go")
    assert agent.ran is False
    assert recorder.trace is None


@pytest.mark.parametrize(
    "value",
    [None, "bus", object(), MagicMock(spec=AgentEventBus)],
    ids=["none", "str", "object", "spec-mock"],
)
def test_setting_events_to_anything_but_a_bus_refuses(value):
    bus = AgentEventBus()
    agent = SimpleAgent(
        ChatModel(ScriptedAdapter([])), _planner(), WorkingMemory(), events=bus
    )
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        agent.events = value
    assert agent.events is bus


def test_events_is_set_once_and_the_same_bus_again_is_a_no_op():
    bus = AgentEventBus()
    agent = SimpleAgent(
        ChatModel(ScriptedAdapter([])), _planner(), WorkingMemory(), events=bus
    )
    agent.events = bus
    assert agent.events is bus
    with pytest.raises(ConfigurationError, match="already"):
        agent.events = AgentEventBus()
    assert agent.events is bus
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        agent.events = None
    assert agent.events is bus


@pytest.mark.asyncio
async def test_a_subclass_that_sets_a_bus_traces_the_events_its_run_emits():
    agent = _BusAgent()
    recorder = TraceRecorder(agent.events)
    answer = await recorder.arun(agent, "go", metadata={"source": "subclass"})
    trace = recorder.trace
    assert answer == "traced"
    assert trace.status == "ok"
    assert trace.output == "traced"
    assert trace.metadata == {"source": "subclass"}
    assert [record.event_type for record in trace.events] == ["AgentStepEvent"]


def test_simple_agent_exposes_the_bus_it_was_given():
    bus = AgentEventBus()
    agent = SimpleAgent(
        ChatModel(ScriptedAdapter([])), _planner(), WorkingMemory(), events=bus
    )
    assert agent.events is bus


def test_simple_agent_without_a_bus_creates_a_fresh_one():
    agent = SimpleAgent(ChatModel(ScriptedAdapter([])), _planner(), WorkingMemory())
    assert type(agent.events) is AgentEventBus


def test_simple_agent_refuses_a_second_bus_after_construction():
    bus = AgentEventBus()
    agent = SimpleAgent(
        ChatModel(ScriptedAdapter([])), _planner(), WorkingMemory(), events=bus
    )
    with pytest.raises(ConfigurationError, match="already"):
        agent.events = AgentEventBus()
    assert agent.events is bus


def test_simple_agent_refuses_a_non_bus_before_anything_binds():
    llm = ChatModel(ScriptedAdapter([]))
    planner = _planner()
    with pytest.raises(ConfigurationError, match="AgentEventBus"):
        SimpleAgent(llm, planner, WorkingMemory(), events="bus")  # type: ignore[arg-type]
    planner.bind_event_bus.assert_not_called()
