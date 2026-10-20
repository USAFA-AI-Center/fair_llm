# <NOT_REVIEWED>
"""A final answer's text, a thought and a tool name are strings UTF-8 can encode; a lone surrogate is refused typed."""

from __future__ import annotations

import asyncio

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import ReplyModel, SchemaReplyModel

# The JSON escape of a lone high surrogate, as a model can write it.
_LONE = '{"text": "a \\ud800 b"}'

_REPLIES = {
    "simple_react": "Thought: t\nAction:\ntool_name: final_answer\ntool_input: "
    + _LONE,
    "react": '{"thought": "t", "action": {"tool_name": "final_answer", "tool_input": '
    + _LONE
    + "}}",
    "multi_action": '{"thought": "t", "actions": [{"tool_name": "final_answer", '
    '"tool_input": ' + _LONE + "}]}",
}


def _planner(kind: str, llm: object) -> object:
    if kind == "simple_react":
        return SimpleReActPlanner(llm=llm, tool_registry=ToolRegistry(), stream=False)
    if kind == "react":
        return ReActPlanner(llm=llm, tool_registry=ToolRegistry(), stream=False)
    return MultiActionReActPlanner(
        llm=llm, tool_registry=ToolRegistry(), max_actions_per_turn=4, stream=False
    )


def _assert_names_the_surrogate(exc: PlannerParseError) -> None:
    # The refusal names the cause and quotes nothing the reply wrote.
    message = exc.args[0]
    assert "unpaired surrogate escape" in message
    assert "UTF-8 cannot encode" in message
    assert "ud800" not in message.lower()
    assert "\ud800" not in message


@pytest.mark.parametrize("kind", sorted(_REPLIES))
def test_a_lone_surrogate_final_answer_is_refused_on_the_text_path(kind):
    planner = _planner(kind, ReplyModel(_REPLIES[kind]))
    with pytest.raises(PlannerParseError) as caught:
        asyncio.run(planner.aplan([], "go"))
    _assert_names_the_surrogate(caught.value)


@pytest.mark.parametrize("kind", ["react", "multi_action"])
def test_a_lone_surrogate_final_answer_is_refused_on_the_constrained_path(kind):
    model = SchemaReplyModel(_REPLIES[kind])
    planner = _planner(kind, model)
    with pytest.raises(PlannerParseError) as caught:
        asyncio.run(planner.aplan([], "go"))
    assert "response_schema" in model.calls[0]
    _assert_names_the_surrogate(caught.value)


@pytest.mark.parametrize(
    "tool_input",
    ['{"text": "a", "extra": "b"}', '{"text": 3}', '{"answer": "a"}'],
    ids=["extra_key", "non_string_text", "other_key"],
)
def test_a_final_answer_of_another_shape_is_refused_without_the_surrogate_cause(
    tool_input,
):
    reply = (
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        f'"tool_input": {tool_input}}}}}'
    )
    planner = _planner("react", ReplyModel(reply))
    with pytest.raises(PlannerParseError) as caught:
        asyncio.run(planner.aplan([], "go"))
    message = caught.value.args[0]
    assert "holding only the answer's text" in message
    assert "surrogate" not in message


# A lone high surrogate, as the decoded completion or a JSON escape carries it.
_RAW_LONE = "a \ud800 b"


def _assert_names_the_field_and_the_surrogate(
    exc: PlannerParseError, field: str
) -> None:
    # The refusal names the field and the cause, and quotes nothing the reply wrote.
    message = exc.args[0]
    assert field in message.lower()
    assert "unpaired surrogate escape" in message
    assert "UTF-8 cannot encode" in message
    assert "ud800" not in message.lower()
    assert "\ud800" not in message


def test_a_lone_surrogate_in_a_simple_react_thought_or_tool_name_is_refused():
    thought = (
        f"Thought: {_RAW_LONE}\nAction:\ntool_name: lookup\n"
        'tool_input: {"query": "x"}'
    )
    name = 'Thought: t\nAction:\ntool_name: look\ud800up\ntool_input: {"query": "x"}'
    for reply, field in ((thought, "thought"), (name, "tool_name")):
        planner = _planner("simple_react", ReplyModel(reply))
        with pytest.raises(PlannerParseError) as caught:
            asyncio.run(planner.aplan([], "go"))
        _assert_names_the_field_and_the_surrogate(caught.value, field)


def test_a_lone_surrogate_in_a_react_thought_or_tool_name_is_refused():
    thought = (
        '{"thought": "a \\ud800 b", "action": {"tool_name": "lookup", '
        '"tool_input": {"query": "x"}}}'
    )
    name = (
        '{"thought": "t", "action": {"tool_name": "look\\ud800up", '
        '"tool_input": {"query": "x"}}}'
    )
    for reply, field in ((thought, "thought"), (name, "tool_name")):
        planner = _planner("react", ReplyModel(reply))
        with pytest.raises(PlannerParseError) as caught:
            asyncio.run(planner.aplan([], "go"))
        _assert_names_the_field_and_the_surrogate(caught.value, field)


def test_a_lone_surrogate_in_a_multi_action_thought_or_tool_name_is_refused():
    thought = (
        '{"thought": "a \\ud800 b", "actions": [{"tool_name": "lookup", '
        '"tool_input": {"query": "x"}}]}'
    )
    name = (
        '{"thought": "t", "actions": [{"tool_name": "lookup", "tool_input": '
        '{"query": "x"}}, {"tool_name": "look\\ud800up", "tool_input": {}}]}'
    )
    for reply, field in ((thought, "thought"), (name, "tool_name")):
        planner = _planner("multi_action", ReplyModel(reply))
        with pytest.raises(PlannerParseError) as caught:
            asyncio.run(planner.aplan([], "go"))
        _assert_names_the_field_and_the_surrogate(caught.value, field)
