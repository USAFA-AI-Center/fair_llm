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


# A final_answer tool_input that is exactly one complete JSON string literal
# is the JSON rendering of text, so the answer is its decoded text value.
_LITERALS = [
    ('"Paris is the capital."', "Paris is the capital."),
    ('  "Paris is the capital."  ', "Paris is the capital."),
    ('"Say \\"hi\\" to Ann.\\nBye."', 'Say "hi" to Ann.\nBye.'),
    ('"Line one\nLine two"', "Line one\nLine two"),
    ('""', ""),
    ('"caf\\u00e9"', "caf\u00e9"),
    ('"bad escape \\q here"', "bad escape \\q here"),
]

# Text that merely contains quotes, or opens with a quote without being
# exactly one literal, is the answer as written.
_NOT_LITERALS = [
    'The word "Paris" is quoted.',
    '"Paris" is the capital.',
    '"Yes" and "no" both work.',
    '"Paris is the capital.',
    'Paris is the capital."',
    '"a" "b"',
    '"mixed \\q and \\n escapes"',
    '"',
    '"42"x',
    '"\\ud800"',
]


@pytest.mark.parametrize(("text", "answer"), _LITERALS)
def test_one_json_string_literal_is_its_text(text: str, answer: str) -> None:
    assert final_answer_text(text) == answer


@pytest.mark.parametrize("text", _NOT_LITERALS)
def test_text_that_is_not_exactly_one_literal_is_kept(text: str) -> None:
    assert final_answer_text(text) == text


def test_a_literal_is_decoded_once() -> None:
    """A literal whose text is itself a quoted string keeps its inner quotes."""
    assert final_answer_text('"\\"Paris\\""') == '"Paris"'


def _json_turn(planner_kind: str, tool_input: str) -> str:
    action = {"tool_name": "final_answer", "tool_input": tool_input}
    if planner_kind == "multi_action":
        return json.dumps({"thought": "done", "actions": [action]})
    return json.dumps({"thought": "done", "action": action})


def _planners():
    return [
        (SimpleReActPlanner(llm=None, tool_registry=ToolRegistry()), "simple_react"),
        (ReActPlanner(llm=None, tool_registry=ToolRegistry()), "react"),
        (
            MultiActionReActPlanner(
                llm=None, tool_registry=ToolRegistry(), max_actions_per_turn=4
            ),
            "multi_action",
        ),
    ]


@pytest.mark.parametrize(
    ("planner", "kind"), _planners(), ids=["simple_react", "react", "multi_action"]
)
def test_a_json_turn_whose_answer_is_a_quoted_literal_is_decoded(planner, kind) -> None:
    """The JSON path: tool_input is a string whose content is one JSON literal."""
    step = planner._parse_response(_json_turn(kind, '"Sprint Review is booked."'))
    assert isinstance(step, FinalAnswer)
    assert step.text == "Sprint Review is booked."


@pytest.mark.parametrize(
    ("planner", "kind"), _planners(), ids=["simple_react", "react", "multi_action"]
)
def test_a_json_turn_whose_answer_quotes_a_word_is_kept(planner, kind) -> None:
    step = planner._parse_response(_json_turn(kind, '"Paris" is the capital.'))
    assert isinstance(step, FinalAnswer)
    assert step.text == '"Paris" is the capital.'


_KV_HEAD = "Thought: done\nAction:\ntool_name: final_answer\n"


@pytest.mark.parametrize(
    ("planner", "kind"),
    _planners()[:2],
    ids=["simple_react", "react_kv_fallback"],
)
@pytest.mark.parametrize(
    ("body", "answer"),
    [
        ('"Sprint Review is booked."', "Sprint Review is booked."),
        ('"Paris" is the capital.', '"Paris" is the capital.'),
    ],
    ids=["literal", "quoted_word"],
)
def test_a_kv_turn_decodes_only_an_exact_literal(planner, kind, body, answer) -> None:
    step = planner._parse_response(_KV_HEAD + f"tool_input: {body}\n")
    assert isinstance(step, FinalAnswer)
    assert step.text == answer


def test_a_string_that_is_one_text_object_is_its_text() -> None:
    assert final_answer_text('  {"text": "42\\n72"}  ') == "42\n72"


def test_a_string_text_object_followed_by_more_text_is_refused() -> None:
    from fairlib.core.errors import PlannerParseError

    with pytest.raises(PlannerParseError) as caught:
        final_answer_text('{"text": "42"} more', "the reply")
    assert "followed by more text" in str(caught.value)
    assert caught.value.raw_output == "the reply"


@pytest.mark.parametrize(
    "text", ['{"text": "42", "b": 1}', '{"text": ["42"]}', '{"a": "42"}', "{not json"]
)
def test_a_string_holding_another_object_is_kept(text: str) -> None:
    assert final_answer_text(text) == text
