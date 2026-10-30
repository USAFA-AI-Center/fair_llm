# <NOT_REVIEWED>
"""BaseAgent.events: the bus a run publishes on, declared on the agent contract."""

from unittest.mock import MagicMock

import pytest

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AgentStepEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory


class _NoBusAgent(BaseAgent):
    def __init__(self):
        self.ran = False

    async def arun(self, user_input, **kwargs):
        self.ran = True
        return "ran"


class _BusAgent(BaseAgent):
    def __init__(self):
        self.events = AgentEventBus()

    async def arun(self, user_input, **kwargs):
        self.events.emit(AgentStepEvent(step=0, max_steps=1, history_length=0))
        return "traced"


def _planner():
    return MagicMock(
        spec=AbstractPlanner, tool_registry=None, llm=None, max_actions_per_turn=None
    )


def test_reading_events_on_an_agent_without_a_bus_refuses():
    agent = _NoBusAgent()
    with pytest.raises(ConfigurationError, match="no event bus"):
        agent.events
    with pytest.raises(ConfigurationError):
        getattr(agent, "events", None)
    with pytest.raises(ConfigurationError):
        hasattr(agent, "events")


@pytest.mark.asyncio
async def test_arun_with_trace_without_a_bus_refuses_before_arun_runs():
    agent = _NoBusAgent()
    with pytest.raises(ConfigurationError, match="no event bus"):
        await agent.arun_with_trace("go")
    assert agent.ran is False
    assert agent.last_trace is None


class _ShadowedEventsAgent(_NoBusAgent):
    events = None


@pytest.mark.asyncio
async def test_arun_with_trace_refuses_an_events_shadowed_by_a_non_bus():
    agent = _ShadowedEventsAgent()
    with pytest.raises(ConfigurationError, match="not an AbstractEventBus"):
        await agent.arun_with_trace("go")
    assert agent.ran is False
    assert agent.last_trace is None


@pytest.mark.parametrize(
    "value",
    [None, "bus", object(), MagicMock(spec=AbstractEventBus)],
    ids=["none", "str", "object", "spec-mock"],
)
def test_setting_events_to_anything_but_a_bus_refuses(value):
    agent = _NoBusAgent()
    with pytest.raises(ConfigurationError, match="AbstractEventBus"):
        agent.events = value
    with pytest.raises(ConfigurationError, match="no event bus"):
        agent.events


def test_events_is_set_once_and_the_same_bus_again_is_a_no_op():
    agent = _NoBusAgent()
    bus = AgentEventBus()
    agent.events = bus
    agent.events = bus
    assert agent.events is bus
    with pytest.raises(ConfigurationError, match="already"):
        agent.events = AgentEventBus()
    assert agent.events is bus
    with pytest.raises(ConfigurationError, match="AbstractEventBus"):
        agent.events = None
    assert agent.events is bus


@pytest.mark.asyncio
async def test_a_subclass_that_sets_a_bus_traces_the_events_its_run_emits():
    agent = _BusAgent()
    trace = await agent.arun_with_trace("go", trace_metadata={"source": "subclass"})
    assert trace.status == "ok"
    assert trace.output == "traced"
    assert trace.metadata == {"source": "subclass"}
    assert [record.event_type for record in trace.events] == ["AgentStepEvent"]
    assert agent.last_trace is trace


def test_simple_agent_exposes_the_bus_it_was_given():
    bus = AgentEventBus()
    agent = SimpleAgent(
        MagicMock(spec=AbstractChatModel), _planner(), WorkingMemory(), events=bus
    )
    assert agent.events is bus


def test_simple_agent_without_a_bus_creates_a_fresh_one():
    agent = SimpleAgent(MagicMock(spec=AbstractChatModel), _planner(), WorkingMemory())
    assert type(agent.events) is AgentEventBus


def test_simple_agent_refuses_a_second_bus_after_construction():
    bus = AgentEventBus()
    agent = SimpleAgent(
        MagicMock(spec=AbstractChatModel), _planner(), WorkingMemory(), events=bus
    )
    with pytest.raises(ConfigurationError, match="already"):
        agent.events = AgentEventBus()
    assert agent.events is bus


def test_simple_agent_refuses_a_non_bus_before_anything_binds():
    llm = MagicMock(spec=AbstractChatModel)
    planner = _planner()
    with pytest.raises(ConfigurationError, match="AbstractEventBus"):
        SimpleAgent(llm, planner, WorkingMemory(), events="bus")  # type: ignore[arg-type]
    planner.bind_event_bus.assert_not_called()
