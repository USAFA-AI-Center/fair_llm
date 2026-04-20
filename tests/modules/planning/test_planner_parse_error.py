# test_planner_parse_error.py
"""Tests for PlannerParseError and _sanitize_fallback behavior."""

import pytest

from fairlib.core.interfaces.planner import PlannerParseError
from fairlib.modules.planning.react_planner import SimpleReActPlanner


class TestPlannerParseError:
    """Verify PlannerParseError is raised on empty/garbage input."""

    def test_is_value_error_subclass(self):
        assert issubclass(PlannerParseError, ValueError)

    def test_sanitize_fallback_raises_on_empty(self):
        with pytest.raises(PlannerParseError):
            SimpleReActPlanner._sanitize_fallback("")

    def test_sanitize_fallback_raises_on_none_like(self):
        with pytest.raises(PlannerParseError):
            SimpleReActPlanner._sanitize_fallback("   ")

    def test_sanitize_fallback_raises_on_short_text(self):
        with pytest.raises(PlannerParseError):
            SimpleReActPlanner._sanitize_fallback("ok")

    def test_sanitize_fallback_returns_text_when_sufficient(self):
        result = SimpleReActPlanner._sanitize_fallback(
            "This is a perfectly fine response that should be kept."
        )
        assert "perfectly fine" in result

    def test_sanitize_fallback_strips_action_blocks(self):
        text = (
            "Good response here that is long enough.\n"
            "Action:\ntool_name: search\ntool_input: test"
        )
        result = SimpleReActPlanner._sanitize_fallback(text)
        assert "Action" not in result
        assert "Good response" in result

    def test_parse_simplified_raises_planner_parse_error_on_garbage(self):
        """_parse_simplified_response should propagate PlannerParseError
        when _sanitize_fallback raises it (empty content after cleanup)."""
        from unittest.mock import MagicMock

        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        # Garbage that won't match the regex and will leave nothing after sanitize
        with pytest.raises(PlannerParseError):
            planner._parse_simplified_response("")

    def test_parse_simplified_returns_final_answer_on_parseable_fallback(self):
        """When the text has no ReAct structure but has usable content,
        it should return a FinalAnswer (not raise)."""
        from fairlib.core.message import FinalAnswer

        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        result = planner._parse_simplified_response(
            "I think you should review the chain rule concept more carefully."
        )
        assert isinstance(result, FinalAnswer)
        assert "chain rule" in result.text
