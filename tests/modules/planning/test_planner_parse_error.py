# test_planner_parse_error.py
"""Tests for PlannerParseError behavior at the SimpleReActPlanner boundary."""

import pytest

from fairlib.core.errors import FairlibError, PlannerParseError
from fairlib.core.message import FinalAnswer
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


class TestPlannerParseError:
    """The contract for malformed LLM output is to raise, not to launder."""

    def test_is_fairliberror_not_value_error(self):
        # Clean taxonomy: PlannerParseError is a FairlibError and nothing else.
        assert issubclass(PlannerParseError, FairlibError)
        assert not issubclass(PlannerParseError, ValueError)

    def test_parse_simplified_raises_planner_parse_error_on_garbage(self):
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        with pytest.raises(PlannerParseError):
            planner._parse_simplified_response("")

    def test_parse_simplified_raises_on_conversational_fallback(self):
        """Conversational text that does not match the contract must raise.

        Pre-strict-parsing this returned a FinalAnswer; that silently
        laundered a contract violation. Implementors need the signal.
        """
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        raw = "I think you should review the chain rule concept more carefully."
        with pytest.raises(PlannerParseError) as ei:
            planner._parse_simplified_response(raw)
        assert ei.value.raw_output == raw

    def test_well_formed_kv_block_returns_thought_action(self):
        """Sanity: the strict parser still accepts well-formed KV input."""
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        text = (
            "Thought: I will use the calculator.\n"
            "Action:\n"
            "tool_name: safe_calculator\n"
            "tool_input: 2+2"
        )
        result = planner._parse_simplified_response(text)
        assert not isinstance(result, FinalAnswer)
        thought, action = result.thought, result.actions[0]
        assert "calculator" in thought.text.lower()
        assert action.tool_name == "safe_calculator"
        assert action.tool_input == "2+2"


def test_parse_json_degenerate_brace_flood_fails_fast():
    """A brace-heavy degenerate completion (local-model repetition collapse)
    must be rejected in linear time. A greedy DOTALL regex backtracks
    quadratically here - a megabyte of '{' pins the event loop for minutes -
    so on a regression this test hangs rather than passes. ReActPlanner's
    JSON parse rides the load_json_with_degenerate_fallback path this
    guards.
    """
    from fairlib.modules.planning.react_planner import ReActPlanner

    planner = ReActPlanner.__new__(ReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    with pytest.raises(PlannerParseError):
        planner._parse_json_response("{" * 1_000_000)


def _bare_react_planner():
    from fairlib.modules.planning.react_planner import ReActPlanner

    planner = ReActPlanner.__new__(ReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    return planner


def test_react_planner_accepts_empty_thought():
    # Only a MISSING thought is a contract violation; an empty thought
    # string is a usable turn, matching MultiActionReActPlanner.
    from fairlib.core.message import ToolCallBatch

    planner = _bare_react_planner()
    step = planner._parse_response(
        '{"thought": "", "action": {"tool_name": "calc", "tool_input": "2+2"}}'
    )
    assert isinstance(step, ToolCallBatch)
    assert step.thought.text == ""


def test_react_planner_strips_tool_name_whitespace():
    # The sentinel comparison strips, so a padded tool name must dispatch
    # equally cleanly instead of missing the registry.
    from fairlib.core.message import ToolCallBatch

    planner = _bare_react_planner()
    step = planner._parse_response(
        '{"thought": "t", "action": {"tool_name": " calc ", "tool_input": "2+2"}}'
    )
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "calc"


def test_multi_action_planner_strips_tool_name_whitespace():
    from fairlib.core.message import ToolCallBatch
    from fairlib.modules.planning.multi_action_planner import (
        MultiActionReActPlanner,
    )

    planner = MultiActionReActPlanner.__new__(MultiActionReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    planner._max_actions_per_turn = 5
    step = planner._parse_response(
        '{"thought": "t", "actions": [{"tool_name": " read_a ", "tool_input": "x"}]}'
    )
    assert isinstance(step, ToolCallBatch)
    assert step.actions[0].tool_name == "read_a"


def test_sync_plan_inside_running_loop_raises_typed_error():
    # The sync wrapper cannot block inside a running loop; the failure is
    # a typed ConfigurationError pointing at aplan, never a bare
    # RuntimeError crossing the fairlib boundary.
    import asyncio

    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner

    planner = SimpleReActPlanner.__new__(SimpleReActPlanner)

    async def scenario():
        with pytest.raises(ConfigurationError):
            planner.plan([], "q")

    asyncio.run(scenario())


class TestParseErrorNamesTheMissingLine:
    """A near-miss response is told which required line it omitted."""

    def _planner(self):
        return SimpleReActPlanner.__new__(SimpleReActPlanner)

    def test_missing_tool_name_is_named(self):
        raw = (
            "Thought: The utterance does not invite action.\n"
            "Action:\n"
            'tool_input: {"uid": "u001", "judgments": {}}\n'
        )
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        text = str(ei.value)
        assert "omitted the 'tool_name:' line" in text
        assert "present: 'Thought:', 'Action:', 'tool_input:'" in text
        assert ei.value.raw_output == raw

    def test_missing_thought_is_named(self):
        raw = "Action:\ntool_name: final_answer\ntool_input: done\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        assert "omitted the 'Thought:' line" in str(ei.value)

    def test_two_missing_lines_are_both_named(self):
        raw = "Thought: only thinking\ntool_input: x\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        assert "omitted the 'Action:' and 'tool_name:' lines" in str(ei.value)

    def test_prose_with_no_label_keeps_the_general_wording(self):
        raw = "I think you should review the chain rule."
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        assert "omitted" not in str(ei.value)
        assert "requires 'Thought:', 'Action:', 'tool_name:', and 'tool_input:'" in str(
            ei.value
        )


def test_missing_labels_helper_reports_in_contract_order():
    from fairlib.modules.planning.simple_react_kv import (
        missing_simple_react_kv_labels,
    )

    assert (
        missing_simple_react_kv_labels(
            "Thought: t\nAction:\ntool_name: x\ntool_input: y"
        )
        == ()
    )
    assert missing_simple_react_kv_labels("Thought: t\nAction:\ntool_input: y") == (
        "tool_name:",
    )
    assert missing_simple_react_kv_labels("no labels here") == (
        "Thought:",
        "Action:",
        "tool_name:",
        "tool_input:",
    )
    assert missing_simple_react_kv_labels("Thought: t\nAction:\ntool_name: x") == (
        "tool_input:",
    )


class TestMissingLabelsAsData:
    """The omitted labels ride on the error as data, not only as prose."""

    def _planner(self):
        return SimpleReActPlanner.__new__(SimpleReActPlanner)

    def test_the_error_carries_the_omitted_label(self):
        raw = "Thought: t\nAction:\ntool_input: {}\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        assert ei.value.missing_labels == ("tool_name:",)

    def test_a_response_with_no_label_carries_all_four(self):
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response("plain prose, no labels")
        assert ei.value.missing_labels == (
            "Thought:",
            "Action:",
            "tool_name:",
            "tool_input:",
        )

    def test_a_raiser_that_makes_no_diagnosis_leaves_it_empty(self):
        assert PlannerParseError("x").missing_labels == ()

    def test_a_response_over_the_kv_cap_is_not_searched_again(self):
        from unittest.mock import patch

        import fairlib.modules.planning.simple_react_kv as kv

        raw = "x Thought: " * 50_000 + "\nAction:\ntool_input: {}\n"
        with patch.object(kv, "limit", lambda *path: 1000):
            assert kv.missing_simple_react_kv_labels(raw) == ()
            with pytest.raises(PlannerParseError) as ei:
                self._planner()._parse_simplified_response(raw)
        assert ei.value.missing_labels == ()
        assert "omitted" not in str(ei.value)

    @pytest.mark.parametrize("dropped", range(16))
    def test_dropping_any_lines_reports_exactly_those_lines(self, dropped):
        from fairlib.modules.planning.simple_react_kv import (
            SIMPLE_REACT_KV_LABELS,
            missing_simple_react_kv_labels,
        )

        lines = (
            "Thought: the reasoning runs long here",
            "Action:",
            "tool_name: calc",
            "tool_input: 2+2",
        )
        kept = [line for i, line in enumerate(lines) if not dropped & (1 << i)]
        expected = tuple(
            label
            for i, label in enumerate(SIMPLE_REACT_KV_LABELS)
            if dropped & (1 << i)
        )
        assert missing_simple_react_kv_labels("\n".join(kept)) == expected

    def test_dropping_only_action_reports_only_action(self):
        # With no Action: to follow, tool_name: is found as a line label,
        # so the model is not told to add a line it already wrote.
        raw = "Thought: the reasoning\ntool_name: calc\ntool_input: 2+2\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response(raw)
        assert ei.value.missing_labels == ("Action:",)
        assert "omitted the 'Action:' line (present:" in str(ei.value)

    def test_three_omitted_lines_read_as_an_english_list(self):
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_simplified_response("Thought: only this\n")
        assert "omitted the 'Action:', 'tool_name:', and 'tool_input:' lines" in str(
            ei.value
        )
