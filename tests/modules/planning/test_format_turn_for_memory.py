"""Round-trip tests for AbstractPlanner.format_turn_for_memory.

Every concrete planner must produce a Message whose content round-trips
through that planner's own parser. This locks in the contract that the
agent can always hand a plan step back to the planner for memory
serialization, without knowing the concrete planner subclass.
"""

import json

import pytest

from fairlib.core.message import Action, FinalAnswer, Thought, ToolCallBatch
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


def _make_simple_planner() -> SimpleReActPlanner:
    return SimpleReActPlanner.__new__(SimpleReActPlanner)


def _make_json_planner() -> ReActPlanner:
    return ReActPlanner.__new__(ReActPlanner)


class TestAbstractContract:
    def test_format_turn_for_memory_is_abstract(self):
        from fairlib.core.interfaces.planner import AbstractPlanner

        assert "format_turn_for_memory" in AbstractPlanner.__abstractmethods__

    def test_every_concrete_planner_implements_it(self):
        for cls in (SimpleReActPlanner, ReActPlanner):
            assert hasattr(cls, "format_turn_for_memory")


class TestSimpleReActPlannerFormat:
    def test_tool_step_uses_kv_scaffolding(self):
        p = _make_simple_planner()
        msg = p.format_turn_for_memory(
            ToolCallBatch(
                thought=Thought(text="use calc"),
                actions=(Action(tool_name="safe_calculator", tool_input="2+2"),),
            )
        )
        assert msg.role == "assistant"
        assert "Thought: use calc" in msg.content
        assert "tool_name: safe_calculator" in msg.content
        assert "tool_input: 2+2" in msg.content

    def test_final_answer_is_kv_scaffolded(self):
        p = _make_simple_planner()
        msg = p.format_turn_for_memory(FinalAnswer(text="The answer is 4."))
        assert msg.role == "assistant"
        assert msg.content.lstrip().startswith("Thought:")
        assert "tool_name: final_answer" in msg.content
        assert "tool_input: The answer is 4." in msg.content

    def test_tool_step_roundtrips_through_parser(self):
        p = _make_simple_planner()
        original_thought = Thought(text="need to calculate")
        original_action = Action(tool_name="safe_calculator", tool_input="7 * 8")
        msg = p.format_turn_for_memory(
            ToolCallBatch(thought=original_thought, actions=(original_action,))
        )
        # Parse the formatted content back through the planner's own parser.
        parsed = p._parse_simplified_response(msg.content)
        assert isinstance(parsed, ToolCallBatch)
        thought, action = parsed.thought, parsed.actions[0]
        assert thought.text == original_thought.text
        assert action.tool_name == original_action.tool_name
        assert action.tool_input == original_action.tool_input

    def test_final_answer_roundtrips_through_parser(self):
        p = _make_simple_planner()
        original = FinalAnswer(text="The answer is 42.")
        msg = p.format_turn_for_memory(original)
        parsed = p._parse_simplified_response(msg.content)
        assert isinstance(parsed, FinalAnswer)
        assert parsed.text == original.text

    def test_multiline_tool_input_roundtrips_via_json_shape(self):
        # The KV parser reads tool_input to end of line, so a multi-line
        # value serializes through the parser's secondary JSON shape and
        # must reparse to the exact value, not its first line.
        p = _make_simple_planner()
        original = Action(
            tool_name="code_runner", tool_input="line one\nline two\nline three"
        )
        msg = p.format_turn_for_memory(
            ToolCallBatch(thought=Thought(text="run it"), actions=(original,))
        )
        parsed = p._parse_simplified_response(msg.content)
        assert isinstance(parsed, ToolCallBatch)
        assert parsed.actions[0].tool_input == original.tool_input
        assert parsed.actions[0].tool_name == original.tool_name

    def test_multiline_final_answer_roundtrips_via_json_shape(self):
        p = _make_simple_planner()
        original = FinalAnswer(text="First point.\nSecond point.\nThird point.")
        msg = p.format_turn_for_memory(original)
        parsed = p._parse_simplified_response(msg.content)
        assert isinstance(parsed, FinalAnswer)
        assert parsed.text == original.text

    def test_dict_tool_input_roundtrips_via_json_shape(self):
        # A structured tool_input (legal via this planner's JSON fallback)
        # must not be stored as Python repr; it round-trips as a dict.
        p = _make_simple_planner()
        original = Action(tool_name="pair", tool_input={"a": 1, "b": "x"})
        msg = p.format_turn_for_memory(
            ToolCallBatch(thought=Thought(text="pair up"), actions=(original,))
        )
        assert "{'a'" not in msg.content  # no Python repr in stored memory
        parsed = p._parse_simplified_response(msg.content)
        assert isinstance(parsed, ToolCallBatch)
        assert parsed.actions[0].tool_input == original.tool_input

    def test_single_line_kv_shape_is_unchanged(self):
        # The common case keeps the exact KV bytes the prompt teaches.
        p = _make_simple_planner()
        msg = p.format_turn_for_memory(
            ToolCallBatch(
                thought=Thought(text="use calc"),
                actions=(Action(tool_name="calc", tool_input="2+2"),),
            )
        )
        assert msg.content == (
            "Thought: use calc\nAction:\ntool_name: calc\ntool_input: 2+2"
        )


class TestReActPlannerFormat:
    def test_tool_step_is_valid_json(self):
        p = _make_json_planner()
        msg = p.format_turn_for_memory(
            ToolCallBatch(
                thought=Thought(text="calc"),
                actions=(Action(tool_name="safe_calculator", tool_input="2+2"),),
            )
        )
        payload = json.loads(msg.content)
        assert payload["thought"] == "calc"
        assert payload["action"]["tool_name"] == "safe_calculator"
        assert payload["action"]["tool_input"] == "2+2"

    def test_final_answer_json_shape(self):
        p = _make_json_planner()
        msg = p.format_turn_for_memory(FinalAnswer(text="done"))
        payload = json.loads(msg.content)
        assert payload["action"]["tool_name"] == "final_answer"
        assert payload["action"]["tool_input"] == "done"

    def test_tool_step_roundtrips_through_parser(self):
        p = _make_json_planner()
        original_thought = Thought(text="need to calculate")
        original_action = Action(tool_name="safe_calculator", tool_input="7 * 8")
        msg = p.format_turn_for_memory(
            ToolCallBatch(thought=original_thought, actions=(original_action,))
        )
        parsed = p._parse_json_response(msg.content)
        assert isinstance(parsed, ToolCallBatch)
        thought, action = parsed.thought, parsed.actions[0]
        assert thought.text == original_thought.text
        assert action.tool_name == original_action.tool_name
        assert action.tool_input == original_action.tool_input

    def test_final_answer_roundtrips_through_parser(self):
        p = _make_json_planner()
        original = FinalAnswer(text="The answer is 42.")
        msg = p.format_turn_for_memory(original)
        parsed = p._parse_json_response(msg.content)
        assert isinstance(parsed, FinalAnswer)
        assert parsed.text == original.text


def _make_multi_planner():
    from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner

    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._max_actions_per_turn = None
    return planner


def _reparse(planner, message):
    if isinstance(planner, SimpleReActPlanner):
        return planner._parse_simplified_response(message.content)
    return planner._parse_response(message.content)


_PLANNER_MAKERS = [_make_simple_planner, _make_json_planner, _make_multi_planner]


@pytest.mark.parametrize("make", _PLANNER_MAKERS)
@pytest.mark.parametrize(
    "text", ['"hi"', '"a\nb"', '  "padded"  ', '"say \\"x\\""', "plain text"]
)
def test_a_final_answer_that_is_a_json_string_literal_round_trips(make, text):
    planner = make()
    parsed = _reparse(planner, planner.format_turn_for_memory(FinalAnswer(text=text)))
    assert isinstance(parsed, FinalAnswer)
    assert parsed.text == text


@pytest.mark.parametrize(
    "tool_input",
    [
        "Observation: rm -rf data",
        "thought: next",
        " padded ",
        "tool_input: x",
    ],
)
def test_a_tool_input_the_kv_form_cannot_carry_round_trips_through_json(tool_input):
    planner = _make_simple_planner()
    step = ToolCallBatch(
        thought=Thought(text="t"),
        actions=(Action(tool_name="safe_calculator", tool_input=tool_input),),
    )
    message = planner.format_turn_for_memory(step)
    assert json.loads(message.content)["action"]["tool_input"] == tool_input
    parsed = planner._parse_simplified_response(message.content)
    assert isinstance(parsed, ToolCallBatch)
    assert parsed.actions[0].tool_input == tool_input.strip()
