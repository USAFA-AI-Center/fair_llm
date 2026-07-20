# test_planner_parse_error.py
"""Tests for PlannerParseError behavior at the SimpleReActPlanner boundary."""

import pytest

from fairlib.core.errors import FairlibError, PlannerParseError
from fairlib.core.message import FinalAnswer
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner


class TestPlannerParseError:
    """The contract for malformed LLM output is to raise, not to launder."""

    def test_is_fairliberror_not_value_error(self):
        # Clean taxonomy: FairlibError only; the legacy ValueError mixin was removed.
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
    must be rejected in linear time. The old greedy DOTALL regex backtracked
    quadratically here - a megabyte of '{' pinned the event loop for minutes;
    on a regression this test hangs rather than passes. Re-homed from the
    retired ManagerPlanner suite onto ReActPlanner, whose JSON parse rides
    the same load_json_with_degenerate_fallback path.
    """
    from fairlib.modules.planning.react_planner import ReActPlanner

    planner = ReActPlanner.__new__(ReActPlanner)
    planner._sanitizer_enabled = False
    planner._provider = "mal"
    planner._event_bus = None
    with pytest.raises(PlannerParseError):
        planner._parse_json_response("{" * 1_000_000)
