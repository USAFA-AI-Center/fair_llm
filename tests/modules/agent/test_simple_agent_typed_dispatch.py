"""Tests for SimpleAgent typed-error dispatch.

Covers the four recovery paths in arun():
  - AdapterError raised by the planner (provider outage)
  - ToolInvocationError raised by the executor (typed tool failure)
  - bare Exception raised by the executor (wrapped to ToolInvocationError)
  - max_steps reached without a FinalAnswer (MaxStepsExceeded stashed)

PlannerParseError dispatch is covered separately in test_simple_agent_retry.

Each test asserts on the (return string, agent._last_error) pair — arun's
public contract preserves a string return for backward compatibility, and
typed cause is exposed via _last_error.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import (
    AdapterError,
    MaxStepsExceeded,
    ToolInvocationError,
)
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.agent.simple_agent import SimpleAgent


@pytest.fixture
def mock_components():
    components = {
        "planner": MagicMock(spec=AbstractPlanner),
        "tool_executor": MagicMock(spec=AbstractToolExecutor),
        "memory": MagicMock(spec=AbstractMemory),
        "llm": MagicMock(spec=AbstractChatModel),
    }
    components["memory"].aget_history = AsyncMock(return_value=[])
    return components


def _build_agent(components, **overrides):
    return SimpleAgent(
        llm=components["llm"],
        planner=components["planner"],
        tool_executor=components["tool_executor"],
        memory=components["memory"],
        **overrides,
    )


# AdapterError dispatch

def test_adapter_error_returns_degraded_fallback_and_stores_typed_cause(mock_components):
    """When the planner raises AdapterError, arun returns the degraded
    fallback string and exposes the typed cause via _last_error."""
    agent = _build_agent(mock_components)

    raised = AdapterError(
        "provider down",
        provider="openai",
        raw_output="HTTP 503",
    )
    mock_components["planner"].aplan = AsyncMock(side_effect=raised)

    result = asyncio.run(agent.arun("anything"))

    assert "unable to reach" in result.lower()
    assert agent._degraded is True
    assert isinstance(agent._last_error, AdapterError)
    assert agent._last_error.provider == "openai"
    assert agent._last_error.raw_output == "HTTP 503"
    # No retry — adapter outage is not a re-prompt-able condition.
    assert mock_components["planner"].aplan.await_count == 1


# ToolInvocationError dispatch

def test_tool_invocation_error_surfaces_tool_name_in_observation(mock_components):
    """When the executor raises ToolInvocationError, the observation
    written to memory carries the tool_name verbatim and the agent
    continues to the next step."""
    agent = _build_agent(mock_components)

    thought = Thought(text="I'll use the calculator.")
    action = Action(tool_name="calculator", tool_input="2+2")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            (thought, action),
            FinalAnswer(text="Done despite tool failure."),
        ]
    )
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    # SimpleAgent prefers aexecute when present; spec-based MagicMock
    # exposes it, so we configure that path.
    mock_components["tool_executor"].aexecute = AsyncMock(
        side_effect=ToolInvocationError(
            "tool blew up",
            tool_name="calculator",
            raw_output="ZeroDivisionError",
        )
    )

    result = asyncio.run(agent.arun("compute"))

    assert result == "Done despite tool failure."
    # _last_error stays None: tool failures aren't terminal in arun's contract.
    assert agent._last_error is None

    # Inspect every Message added to memory for the typed observation
    # carrying the tool_name. We do not assume position because the
    # exact memory-write sequence is owned by the planner contract.
    added_contents = [
        call.args[0].content
        for call in mock_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert any(
        "calculator" in c and "Error" in c for c in added_contents
    ), f"Expected typed observation referencing 'calculator'; got {added_contents}"


def test_bare_executor_exception_is_wrapped_as_tool_invocation_error(mock_components):
    """When the executor raises a bare Exception, the agent must wrap
    it as ToolInvocationError so the failure channel is uniform."""
    agent = _build_agent(mock_components)

    thought = Thought(text="Try the search tool.")
    action = Action(tool_name="web_search", tool_input="quantum")

    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            (thought, action),
            FinalAnswer(text="Recovered."),
        ]
    )
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    mock_components["tool_executor"].aexecute = AsyncMock(
        side_effect=ValueError("network is down")
    )

    result = asyncio.run(agent.arun("research"))

    assert result == "Recovered."
    # The observation must reference the tool_name (the wrapping carries
    # action.tool_name through), proving the bare Exception was wrapped.
    added_contents = [
        call.args[0].content
        for call in mock_components["memory"].add_message.call_args_list
        if isinstance(call.args[0], Message)
    ]
    assert any(
        "web_search" in c and "network is down" in c for c in added_contents
    ), f"Expected wrapped observation referencing 'web_search'; got {added_contents}"


# MaxStepsExceeded dispatch

def test_max_steps_exhausted_returns_fallback_and_stashes_typed_cause(mock_components):
    """When the loop runs out of steps without a FinalAnswer, arun
    returns the max-steps fallback string and stashes a fully-populated
    MaxStepsExceeded on _last_error."""
    agent = _build_agent(mock_components, max_steps=3)

    thought = Thought(text="step")
    action = Action(tool_name="noop", tool_input="x")

    # Planner never produces a FinalAnswer — every step returns a (thought, action).
    mock_components["planner"].aplan = AsyncMock(return_value=(thought, action))
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    mock_components["tool_executor"].aexecute = AsyncMock(return_value="ok")

    result = asyncio.run(agent.arun("loop forever"))

    assert "max steps" in result.lower()
    assert agent._degraded is True
    assert isinstance(agent._last_error, MaxStepsExceeded)
    assert agent._last_error.max_steps == 3
    assert agent._last_error.partial_history is not None
    # Loop ran exactly max_steps times before exhaustion.
    assert mock_components["planner"].aplan.await_count == 3


# State reset between runs

def test_last_error_resets_between_runs(mock_components):
    """A previous run's _last_error must not bleed into a clean run."""
    agent = _build_agent(mock_components)

    # First run: adapter outage stashes AdapterError.
    mock_components["planner"].aplan = AsyncMock(
        side_effect=AdapterError("down", provider="openai")
    )
    asyncio.run(agent.arun("first"))
    assert isinstance(agent._last_error, AdapterError)

    # Second run: clean FinalAnswer should clear the stale cause.
    mock_components["planner"].aplan = AsyncMock(
        return_value=FinalAnswer(text="ok now")
    )
    mock_components["planner"].format_turn_for_memory = MagicMock(
        return_value=Message(role="assistant", content="turn")
    )
    result = asyncio.run(agent.arun("second"))

    assert result == "ok now"
    assert agent._last_error is None
    assert agent._degraded is False
