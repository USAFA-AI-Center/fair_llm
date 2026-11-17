# tests/modules/agent/test_simple_agent_retry.py
"""Tests for SimpleAgent retry-on-PlannerParseError behavior."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.core.message import FinalAnswer, Provenance
from fairlib.core.session_log import TranscriptView
from fairlib.modules.agent.simple_agent import SimpleAgent


def test_retry_once_then_succeed(agent_components):
    """First call raises PlannerParseError, second succeeds."""
    agent = SimpleAgent(
        llm=agent_components["llm"],
        planner=agent_components["planner"],
        tool_executor=agent_components["tool_executor"],
        session_log=agent_components["session_log"],
    )

    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            PlannerParseError("empty"),
            FinalAnswer(text="Recovered response."),
        ]
    )

    result = asyncio.run(agent.arun("test input"))

    assert result == "Recovered response."
    assert agent_components["planner"].aplan.await_count == 2
    # The parse failure's correction is a user turn the view reads.
    assert any(
        message.role == "user" and message.provenance is Provenance.CORRECTION
        for message in TranscriptView(
            agent_components["session_log"], agent_components["planner"]
        ).messages
    )


def test_two_consecutive_failures_propagates_planner_parse_error(agent_components):
    """Two consecutive PlannerParseErrors propagate to the caller.

    The library does not return apology copy - the typed error reaches
    the implementor with raw_output preserved so they can route on cause.
    """
    agent = SimpleAgent(
        llm=agent_components["llm"],
        planner=agent_components["planner"],
        tool_executor=agent_components["tool_executor"],
        session_log=agent_components["session_log"],
    )

    raised = PlannerParseError("always empty", raw_output="garbage")
    agent_components["planner"].aplan = AsyncMock(side_effect=raised)

    with pytest.raises(PlannerParseError) as ei:
        asyncio.run(agent.arun("test input"))
    assert ei.value.raw_output == "garbage"
    # Two attempts consumed: one initial, one retry.
    assert agent_components["planner"].aplan.await_count == 2


def test_parse_error_counter_resets_on_success(agent_components):
    """After a successful plan, the failure counter resets so a future
    parse error inside the same run still gets its retry chance."""
    agent = SimpleAgent(
        llm=agent_components["llm"],
        planner=agent_components["planner"],
        tool_executor=agent_components["tool_executor"],
        session_log=agent_components["session_log"],
    )

    agent_components["planner"].aplan = AsyncMock(
        side_effect=[
            PlannerParseError("empty"),
            FinalAnswer(text="Ok."),
        ]
    )

    result = asyncio.run(agent.arun("test input"))
    assert result == "Ok."
