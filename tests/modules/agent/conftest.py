# tests/modules/agent/conftest.py
"""Shared agent-test fixtures.

agent_components holds the parts a test agent is built from: a scripted
planner, a real ToolExecutor over a real ToolRegistry, a model over a
FakeAdapter, and an in-memory SessionLog. A test scripts the planner, which
is an interface, and registers real tools for the executor to run. The
executor is a concrete fairlib class, so a test never stubs its members.
The plain functions below script the planner, record events and read the
committed observations.
"""

from typing import Any, List, Sequence, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Provenance,
    Thought,
    ToolCallBatch,
    observation_text,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.core.settable_planner import SettablePlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _make_components():
    adapter = FakeAdapter(capabilities=fake_capabilities(streaming=False))
    registry = ToolRegistry()
    components = {
        "planner": SettablePlanner(),
        "tool_registry": registry,
        "tool_executor": ToolExecutor(registry),
        "session_log": SessionLog(),
        "llm_adapter": adapter,
        "llm": ChatModel(adapter),
    }
    # The planner's llm, tool_registry and max_actions_per_turn read None, so
    # construction guards stay quiet unless a test sets them. Its renderers
    # give the real shape: the framework observation block names each tool.
    components["planner"].render_observation = MagicMock(
        side_effect=lambda tool_name, observation, call_id=None: Message.user(
            observation_text(tool_name, observation),
            provenance=Provenance.OBSERVATION,
        )
    )
    components["planner"].render_step = MagicMock(
        return_value=Message.assistant("turn")
    )
    return components


@pytest.fixture
def agent_components():
    """The parts a test agent is built from, with a real ToolExecutor."""
    return _make_components()


@pytest.fixture
def build_agent():
    """Factory building a SimpleAgent from agent_components, its tools and overrides."""

    def _build(components, tools: Sequence[AbstractTool] = (), **overrides):
        for tool in tools:
            components["tool_registry"].register_tool(tool)
        return SimpleAgent(
            llm=components["llm"],
            planner=components["planner"],
            tool_executor=components["tool_executor"],
            session_log=components["session_log"],
            **overrides,
        )

    return _build


def turn(*actions: Action) -> ToolCallBatch:
    """One planner turn that makes the given calls."""
    return ToolCallBatch(thought=Thought(text="t"), actions=actions)


def plan(components, *turns: object) -> None:
    """Script the planner to return each turn in order, then the final answer done."""
    components["planner"].aplan = AsyncMock(
        side_effect=[*turns, FinalAnswer(text="done")]
    )


def recording_bus(*kinds: type) -> Tuple[AgentEventBus, List[Any]]:
    """A bus and the list that collects every event of the given types, in order."""
    bus = AgentEventBus()
    seen: List[Any] = []
    for kind in kinds:
        bus.subscribe(kind, seen.append)
    return bus, seen


def observations(components) -> List[str]:
    """The texts of the observation messages the session log holds, in order."""
    view = TranscriptView(components["session_log"], components["planner"])
    return [m.text for m in view.messages if m.provenance is Provenance.OBSERVATION]
