# <NOT_REVIEWED>
# test_multi_action_planner.py
"""Tests for MultiActionReActPlanner - the JSON multi-action producer.

Covers the parse contract (one action -> tuple, several -> ToolCallBatch,
final_answer -> FinalAnswer, malformed -> PlannerParseError), the memory
round-trip, and the full aplan path over a mock LLM.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Action, FinalAnswer, Message, Thought, ToolCallBatch
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner


def _parser(max_actions_per_turn: int = 16):
    # Bypass __init__: _parse_response needs no llm or registry, only the
    # per-turn ceiling normally resolved from config.
    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = max_actions_per_turn
    planner._provider = "mal"
    planner._event_bus = None
    return planner


def test_single_action_returns_batch_of_one():
    result = _parser()._parse_response(
        '{"thought": "compute", "actions": [{"tool_name": "calc", "tool_input": {"q": "1+1"}}]}'
    )
    assert isinstance(result, ToolCallBatch)
    assert result.thought.text == "compute"
    assert len(result.actions) == 1
    assert result.actions[0].tool_name == "calc"
    assert result.actions[0].tool_input == {"q": "1+1"}


def test_multiple_actions_return_tool_call_batch():
    result = _parser()._parse_response(
        '{"thought": "two reads", "actions": ['
        '{"tool_name": "a", "tool_input": {"q": "x"}},'
        '{"tool_name": "b", "tool_input": {"q": "y"}}]}'
    )
    assert isinstance(result, ToolCallBatch)
    assert result.thought.text == "two reads"
    assert [a.tool_name for a in result.actions] == ["a", "b"]


def test_final_answer_action_returns_final_answer():
    result = _parser()._parse_response(
        '{"thought": "done", "actions": [{"tool_name": "final_answer", "tool_input": {"text": "42"}}]}'
    )
    assert isinstance(result, FinalAnswer)
    assert result.text == "42"


def test_final_answer_mixed_with_tools_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response(
            '{"thought": "t", "actions": ['
            '{"tool_name": "calc", "tool_input": {"q": "1+1"}},'
            '{"tool_name": "final_answer", "tool_input": {"text": "nope"}}]}'
        )


def test_empty_actions_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response('{"thought": "t", "actions": []}')


def test_missing_thought_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response(
            '{"actions": [{"tool_name": "a", "tool_input": {"q": "x"}}]}'
        )


def test_invalid_json_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response("not json at all")


def test_action_missing_tool_input_raises():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response('{"thought": "t", "actions": [{"tool_name": "a"}]}')


@pytest.mark.parametrize(
    "step",
    [
        ToolCallBatch(
            thought=Thought(text="one"), actions=(Action("calc", {"q": "1+1"}),)
        ),
        ToolCallBatch(
            thought=Thought(text="two"),
            actions=(Action("a", {"q": "x"}), Action("b", {"q": "y"})),
        ),
        FinalAnswer(text="the answer"),
    ],
)
def test_format_turn_for_memory_round_trips(step):
    planner = _parser()
    message = planner.format_turn_for_memory(step)
    assert message.role == "assistant"
    again = planner._parse_response(message.content)
    # Each arm parses back to the same kind it serialized from.
    assert type(again) is type(step)
    if isinstance(step, ToolCallBatch):
        assert [a.tool_name for a in again.actions] == [
            a.tool_name for a in step.actions
        ]
    else:
        assert again.text == step.text


def test_aplan_over_mock_llm_returns_batch():
    llm = MagicMock(spec=AbstractChatModel)
    llm.describe_config.return_value = ModelDescription(
        adapter="Mock", model_name="m", provider="mal", adapter_kwargs={}
    )
    llm.ainvoke = AsyncMock(
        return_value=Message(
            role="assistant",
            content='{"thought": "independent reads", "actions": ['
            '{"tool_name": "get_weather", "tool_input": {"q": "Paris"}},'
            '{"tool_name": "get_weather", "tool_input": {"q": "Tokyo"}}]}',
        )
    )
    planner = MultiActionReActPlanner(llm=llm, tool_registry=ToolRegistry())

    result = asyncio.run(planner.aplan([], "weather in Paris and Tokyo"))

    assert isinstance(result, ToolCallBatch)
    assert [a.tool_input for a in result.actions] == [{"q": "Paris"}, {"q": "Tokyo"}]
    llm.ainvoke.assert_awaited_once()


# Parser hardening.
# A None/non-string completion is rejected by the base parse preamble on the
# plan path; that policy is covered for every planner in
# tests/modules/planning/test_base_text_planner.py.


def test_actions_exceeding_cap_raises_planner_parse_error():
    actions = ", ".join(
        '{"tool_name": "calc", "tool_input": {"q": "1"}}' for _ in range(3)
    )
    payload = '{"thought": "t", "actions": [' + actions + "]}"
    with pytest.raises(PlannerParseError) as excinfo:
        _parser(max_actions_per_turn=2)._parse_response(payload)
    assert "1 to 2 actions" in str(excinfo.value)


def test_empty_thought_is_accepted():
    result = _parser()._parse_response(
        '{"thought": "", "actions": [{"tool_name": "calc", "tool_input": {"q": "1+1"}}]}'
    )
    assert result.thought.text == ""
    assert result.actions[0].tool_name == "calc"


def test_non_string_tool_name_raises_planner_parse_error():
    with pytest.raises(PlannerParseError):
        _parser()._parse_response(
            '{"thought": "t", "actions": [{"tool_name": 123, "tool_input": {"q": "x"}}]}'
        )


def test_format_observation_prefix_matches_sanitation_marker():
    from fairlib import OBSERVATION_PREFIX

    msg = _parser().format_observation_for_memory("calc", "42")
    assert msg.role == "user"
    assert msg.content.startswith(OBSERVATION_PREFIX)
    assert "[calc]" in msg.content


def test_a_multi_action_observation_is_a_marked_user_turn_without_a_tool_call_id():
    from fairlib.core.message import OBSERVATION_MARKER_KEY, has_marker

    msg = _parser().format_observation_for_memory("calc", "42", call_id="c1")
    assert msg.role == "user"
    assert has_marker(msg, OBSERVATION_MARKER_KEY)
    assert msg.tool_call_id is None
    assert msg.content.endswith("[calc] 42")


def test_an_unresolved_tool_name_is_tagged_bounded_in_memory():
    from fairlib import OBSERVATION_PREFIX
    from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS

    msg = _parser().format_observation_for_memory("n" * 5000, "refused")
    assert msg.content.startswith(OBSERVATION_PREFIX + "[")
    tag = msg.content[len(OBSERVATION_PREFIX) + 1 :].split("] ", 1)[0]
    assert len(tag) <= MAX_QUOTED_KEY_CHARS
    assert "n" * (MAX_QUOTED_KEY_CHARS + 1) not in msg.content
    assert msg.content.endswith("] refused")


def test_a_registered_tool_name_is_tagged_unchanged_in_memory():
    from fairlib import OBSERVATION_PREFIX

    name = "t" * 64
    msg = _parser().format_observation_for_memory(name, "42")
    assert msg.content == f"{OBSERVATION_PREFIX}[{name}] 42"
