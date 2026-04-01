# test_simple_agent_retry.py
"""Tests for SimpleAgent retry-on-PlannerParseError behavior."""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import FinalAnswer
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import PlannerParseError


@pytest.fixture
def mock_components():
    return {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": MagicMock(spec=AbstractMemory),
        "llm": MagicMock(spec=AbstractChatModel),
    }


def test_retry_once_then_succeed(mock_components):
    """First call raises PlannerParseError, second succeeds."""
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            PlannerParseError("empty"),
            FinalAnswer(text="Recovered response."),
        ]
    )
    mock_components["memory"].aget_history = AsyncMock(return_value=[])

    result = asyncio.run(agent.arun("test input"))

    assert result == "Recovered response."
    assert mock_components["planner"].aplan.await_count == 2
    # Should have added a retry system message to memory
    assert mock_components["memory"].add_message.call_count >= 1


def test_two_consecutive_failures_returns_degraded(mock_components):
    """Two consecutive PlannerParseErrors returns a degraded fallback."""
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    mock_components["planner"].aplan = AsyncMock(
        side_effect=PlannerParseError("always empty")
    )
    mock_components["memory"].aget_history = AsyncMock(return_value=[])

    result = asyncio.run(agent.arun("test input"))

    assert "difficulty processing" in result
    assert hasattr(agent, "_degraded") and agent._degraded is True


def test_parse_error_counter_resets_on_success(mock_components):
    """After a successful plan, the failure counter resets."""
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    # Fail once, succeed, fail once, succeed (should NOT hit degraded)
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            PlannerParseError("empty"),
            FinalAnswer(text="Ok."),
        ]
    )
    mock_components["memory"].aget_history = AsyncMock(return_value=[])

    result = asyncio.run(agent.arun("test input"))
    assert result == "Ok."
    assert not getattr(agent, "_degraded", False)
