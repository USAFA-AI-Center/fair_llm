# test_simple_agent.py
import asyncio
from unittest.mock import AsyncMock

from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_agent_reaches_final_answer_pytest(mock_components):
    """
    A test for a successful agent run.
    """
    # Arrange
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    # Configure the mock planner's async method to call 'search' tool and return finalanswer of weather. note: this loads two calls to aplan
    mock_components["planner"].aplan = AsyncMock(
        side_effect=[
            ToolCallBatch(
                thought=Thought(
                    text="The user wants to know the current weather, I must use the search tool to find it"
                ),
                actions=(Action(tool_name="search", tool_input="weather"),),
            ),
            FinalAnswer(text="It is sunny."),
        ]
    )
    # Observation message is returned by tool executor
    # SimpleAgent uses aexecute when available (for MCP tool support)
    mock_components["tool_executor"].aexecute = AsyncMock(
        return_value="Observation: sunny"
    )
    mock_components["memory"].aget_history = AsyncMock(return_value=[])

    # Act
    result = asyncio.run(agent.arun("What's the weather?"))

    # Assert
    assert result == "It is sunny."
    mock_components["planner"].aplan.assert_awaited()
    mock_components["tool_executor"].aexecute.assert_awaited_once_with(
        "search", "weather"
    )


def test_agent_calls_aget_history_not_get_history(mock_components):
    """SimpleAgent.arun() must call aget_history (async) not get_history (sync)."""
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )

    mock_components["planner"].aplan = AsyncMock(return_value=FinalAnswer(text="Done."))
    mock_components["memory"].aget_history = AsyncMock(return_value=[])

    asyncio.run(agent.arun("test"))

    mock_components["memory"].aget_history.assert_awaited_once()
    mock_components["memory"].get_history.assert_not_called()


def test_role_description_constructor_parameter_is_honored(mock_components):
    # role_description is the system message of the validator rewrite and
    # the description a manager sees for this agent as a worker.
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
        role_description="A Mars rover operator.",
    )
    assert agent.role_description == "A Mars rover operator."


def test_role_description_defaults_when_not_given(mock_components):
    agent = SimpleAgent(
        llm=mock_components["llm"],
        planner=mock_components["planner"],
        tool_executor=mock_components["tool_executor"],
        memory=mock_components["memory"],
    )
    assert agent.role_description == "A helpful AI assistant."
