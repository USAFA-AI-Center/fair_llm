# test_multi_action_planner.py
"""Tests for MultiActionReActPlanner - the JSON multi-action producer.

Covers the parse contract (one action -> tuple, several -> ToolCallBatch,
final_answer -> FinalAnswer, malformed -> PlannerParseError), the memory
round-trip, and the full aplan path over a mock LLM.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner


def _parser(max_actions_per_turn: int = 16, *, sanitizer_enabled: bool = False):
    # Bypass __init__: _parse_response needs no llm or registry, only the
    # per-turn ceiling normally resolved from config.
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = max_actions_per_turn
    planner._sanitizer_enabled = sanitizer_enabled
    planner._provider = "mal"
    planner._event_bus = None
    return planner


def test_single_action_returns_tuple():
    result = _parser()._parse_response(
        '{"thought": "compute", "actions": [{"tool_name": "calc", "tool_input": "1+1"}]}'
    )
    assert not isinstance(result, (ToolCallBatch, FinalAnswer))
    thought, action = result
    assert thought.text == "compute"
    assert action.tool_name == "calc"
    assert action.tool_input == "1+1"


def test_multiple_actions_return_tool_call_batch():
    result = _parser()._parse_response(
        '{"thought": "two reads", "actions": ['
        '{"tool_name": "a", "tool_input": "x"},'
        '{"tool_name": "b", "tool_input": "y"}]}'
    )
    assert isinstance(result, ToolCallBatch)
    assert result.thought.text == "two reads"
    assert [a.tool_name for a in result.actions] == ["a", "b"]


def test_final_answer_action_returns_final_answer():
    result = _parser()._parse_response(
        '{"thought": "done", "actions": [{"tool_name": "final_answer", "tool_input": "42"}]}'
    )
    assert isinstance(result, FinalAnswer)
    assert result.text == "42"


def test_final_answer_mixed_with_tools_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response(
            '{"thought": "t", "actions": ['
            '{"tool_name": "calc", "tool_input": "1+1"},'
            '{"tool_name": "final_answer", "tool_input": "nope"}]}'
        )


def test_empty_actions_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response('{"thought": "t", "actions": []}')


def test_missing_thought_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response('{"actions": [{"tool_name": "a", "tool_input": "x"}]}')


def test_invalid_json_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response("not json at all")


def test_action_missing_tool_input_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response('{"thought": "t", "actions": [{"tool_name": "a"}]}')


@pytest.mark.parametrize(
    "step",
    [
        (Thought(text="one"), Action("calc", "1+1")),
        ToolCallBatch(thought=Thought(text="two"), actions=(Action("a", "x"), Action("b", "y"))),
        FinalAnswer(text="the answer"),
    ],
)
def test_format_turn_for_memory_round_trips(step):
    planner = _parser()
    message = planner.format_turn_for_memory(step)
    assert message.role == "assistant"
    again = planner._parse_response(message.content)
    # Each arm parses back to the same kind it serialized from.
    assert type(again) is type(step) if not isinstance(step, tuple) else isinstance(again, tuple)
    if isinstance(step, ToolCallBatch):
        assert [a.tool_name for a in again.actions] == [a.tool_name for a in step.actions]
    elif isinstance(step, FinalAnswer):
        assert again.text == step.text
    else:
        assert again[1].tool_name == step[1].tool_name


def test_aplan_over_mock_llm_returns_batch():
    llm = MagicMock(spec=AbstractChatModel)
    llm.ainvoke = AsyncMock(
        return_value=Message(
            role="assistant",
            content='{"thought": "independent reads", "actions": ['
            '{"tool_name": "get_weather", "tool_input": "Paris"},'
            '{"tool_name": "get_weather", "tool_input": "Tokyo"}]}',
        )
    )
    planner = MultiActionReActPlanner(llm=llm, tool_registry=ToolRegistry())

    result = asyncio.run(planner.aplan([], "weather in Paris and Tokyo"))

    assert isinstance(result, ToolCallBatch)
    assert [a.tool_input for a in result.actions] == ["Paris", "Tokyo"]
    llm.ainvoke.assert_awaited_once()


# Parser hardening (PR #109 review findings)
# A None/non-string completion is rejected by the base parse preamble on the
# plan path; that policy is covered for every planner in
# tests/modules/planning/test_base_text_planner.py.

def test_actions_exceeding_cap_raises_planner_parse_error():
    actions = ", ".join(
        '{"tool_name": "calc", "tool_input": "1"}' for _ in range(3)
    )
    payload = '{"thought": "t", "actions": [' + actions + "]}"
    with pytest.raises(PlannerParseError) as excinfo:
        _parser(max_actions_per_turn=2)._parse_response(payload)
    assert "max_actions_per_turn" in str(excinfo.value)


def test_empty_thought_is_accepted():
    result = _parser()._parse_response(
        '{"thought": "", "actions": [{"tool_name": "calc", "tool_input": "1+1"}]}'
    )
    thought, action = result
    assert thought.text == ""
    assert action.tool_name == "calc"


def test_non_string_tool_name_raises_planner_parse_error():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response(
            '{"thought": "t", "actions": [{"tool_name": 123, "tool_input": "x"}]}'
        )


def test_format_observation_prefix_matches_sanitation_marker():
    from fairlib.modules.memory.summarization import _OBSERVATION_PREFIX

    msg = _parser().format_observation_for_memory("calc", "42")
    assert msg.role == "system"
    assert msg.content.startswith(_OBSERVATION_PREFIX)
    assert "[calc]" in msg.content


def test_batch_capability_is_declared_not_inferred():
    """Only batch-capable planners flip the AbstractPlanner capability flag;
    single-action planners keep the interface default so consumers can route
    on the declaration instead of isinstance-checking plan results."""
    from fairlib.core.interfaces.planner import AbstractPlanner
    from fairlib.modules.planning.manager_planner import ManagerPlanner
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )
    from fairlib.modules.planning.react_planner import ReActPlanner
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    assert AbstractPlanner.emits_tool_call_batches is False
    assert MultiActionReActPlanner.emits_tool_call_batches is True
    assert ReActPlanner.emits_tool_call_batches is False
    assert SimpleReActPlanner.emits_tool_call_batches is False
    assert ManagerPlanner.emits_tool_call_batches is False
