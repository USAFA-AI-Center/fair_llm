"""A final_answer tool_input that is not a string keeps its JSON text in every planner."""

import json

import pytest

from fairlib.core.message import FinalAnswer
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.base_text_planner import final_answer_text
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

_ANSWER = {"name": "Jane Doe", "age": 28, "interests": ["painting"]}


def test_a_string_is_the_answer_as_written() -> None:
    assert final_answer_text("Paris is the capital.") == "Paris is the capital."


@pytest.mark.parametrize("value", [_ANSWER, ["a", "b"], 42, None])
def test_any_other_value_is_its_json_text(value: object) -> None:
    assert json.loads(final_answer_text(value)) == value


def _react_json() -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": _ANSWER},
        }
    )


def _multi_json() -> str:
    return json.dumps(
        {
            "thought": "done",
            "actions": [{"tool_name": "final_answer", "tool_input": _ANSWER}],
        }
    )


@pytest.mark.parametrize(
    ("planner", "response"),
    [
        (SimpleReActPlanner(llm=None, tool_registry=ToolRegistry()), _react_json()),
        (ReActPlanner(llm=None, tool_registry=ToolRegistry()), _react_json()),
        (
            MultiActionReActPlanner(
                llm=None, tool_registry=ToolRegistry(), max_actions_per_turn=4
            ),
            _multi_json(),
        ),
    ],
    ids=["simple_react", "react", "multi_action"],
)
def test_a_json_object_final_answer_is_json_text_not_a_repr(
    planner, response: str
) -> None:
    step = planner._parse_response(response)
    assert isinstance(step, FinalAnswer)
    assert json.loads(step.text) == _ANSWER


def _multi_paragraph(planner_kind: str) -> str:
    answer = "First paragraph.\nSecond paragraph."
    action = {"tool_name": "final_answer", "tool_input": answer}
    if planner_kind == "multi_action":
        body = {"thought": "done", "actions": [action]}
    else:
        body = {"thought": "done", "action": action}
    # json.dumps escapes the newline; put the model's literal newline back.
    return json.dumps(body).replace("\\n", "\n")


@pytest.mark.parametrize(
    ("planner", "kind"),
    [
        (SimpleReActPlanner(llm=None, tool_registry=ToolRegistry()), "simple_react"),
        (ReActPlanner(llm=None, tool_registry=ToolRegistry()), "react"),
        (
            MultiActionReActPlanner(
                llm=None, tool_registry=ToolRegistry(), max_actions_per_turn=4
            ),
            "multi_action",
        ),
    ],
    ids=["simple_react", "react", "multi_action"],
)
def test_a_literal_newline_inside_the_json_answer_parses(planner, kind: str) -> None:
    step = planner._parse_response(_multi_paragraph(kind))
    assert isinstance(step, FinalAnswer)
    assert step.text == "First paragraph.\nSecond paragraph."
