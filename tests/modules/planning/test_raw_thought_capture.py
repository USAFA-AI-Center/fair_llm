# test_raw_thought_capture.py
"""Tests for raw Thought: recovery on ReAct parse-failure paths.

When the planner fails to extract a valid Action block, the raw Thought
text is captured in ``last_parse_error["raw_thought"]`` so the trace can
still surface the agent's reasoning.
"""

from unittest.mock import MagicMock

import pytest

from fairlib.core.message import FinalAnswer
from fairlib.modules.planning.react_planner import (
    PlannerParseError,
    ReActPlanner,
    SimpleReActPlanner,
    _extract_thought_text,
)


class TestExtractThoughtText:
    """Unit tests for the free-form Thought recovery helper."""

    def test_returns_none_for_empty(self):
        assert _extract_thought_text("") is None
        assert _extract_thought_text("   ") is None

    def test_returns_none_when_no_thought_header(self):
        assert _extract_thought_text("Just some prose with no header.") is None

    def test_extracts_thought_before_action(self):
        raw = (
            "Thought: I should check the student history first.\n"
            "Action:\ntool_name: garbage\ntool_input: oops"
        )
        result = _extract_thought_text(raw)
        assert result == "I should check the student history first."

    def test_extracts_thought_before_final_answer(self):
        raw = (
            "Thought: The answer seems obvious.\n"
            "Final Answer: 42"
        )
        assert _extract_thought_text(raw) == "The answer seems obvious."

    def test_extracts_thought_with_markdown_emphasis(self):
        raw = "**Thought**: Using bold markers here.\nAction: something"
        assert _extract_thought_text(raw) == "Using bold markers here."

    def test_extracts_thought_case_insensitive(self):
        raw = "thought: lowercase header\naction: foo"
        assert _extract_thought_text(raw) == "lowercase header"

    def test_extracts_thought_without_terminator(self):
        raw = "Thought: reasoning that runs to end of stream"
        assert _extract_thought_text(raw) == "reasoning that runs to end of stream"

    def test_caps_at_max_length(self):
        long_body = "x" * 5000
        raw = f"Thought: {long_body}"
        result = _extract_thought_text(raw)
        assert result is not None
        assert len(result) <= 4001  # 4000 chars + ellipsis
        assert result.endswith("…")


class TestSimpleReActPlannerCapturesThought:
    """Verify SimpleReActPlanner populates raw_thought on parse failure."""

    def _make_planner(self) -> SimpleReActPlanner:
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        planner.last_parse_error = None
        return planner

    def test_value_error_path_captures_thought(self):
        planner = self._make_planner()
        raw = (
            "Thought: The student seems confused about derivatives.\n"
            "Action: garbled\nstill no tool_name here"
        )
        result = planner._parse_simplified_response(raw)
        assert isinstance(result, FinalAnswer)
        assert planner.last_parse_error is not None
        assert planner.last_parse_error["type"] == "ValueError"
        assert (
            planner.last_parse_error["raw_thought"]
            == "The student seems confused about derivatives."
        )

    def test_planner_parse_error_path_captures_thought(self):
        planner = self._make_planner()
        # Empty + stripped content raises PlannerParseError, but we still
        # want any recoverable Thought to be attached to the error dict.
        raw = "Thought: broken\nAction:"
        with pytest.raises(PlannerParseError):
            planner._parse_simplified_response(raw)
        assert planner.last_parse_error is not None
        assert planner.last_parse_error["type"] == "PlannerParseError"
        assert planner.last_parse_error["raw_thought"] == "broken"

    def test_no_thought_header_yields_none(self):
        planner = self._make_planner()
        raw = "I think you should review the chain rule more carefully."
        result = planner._parse_simplified_response(raw)
        assert isinstance(result, FinalAnswer)
        assert planner.last_parse_error is not None
        assert planner.last_parse_error["raw_thought"] is None


class TestReActPlannerCapturesThought:
    """Verify the JSON-based ReActPlanner populates raw_thought too."""

    def _make_planner(self) -> ReActPlanner:
        planner = ReActPlanner.__new__(ReActPlanner)
        planner.last_parse_error = None
        return planner

    def test_json_decode_error_regex_fallback(self):
        planner = self._make_planner()
        raw = (
            "Thought: I will call the retrieval tool next.\n"
            "Action: but the JSON is malformed here"
        )
        result = planner._parse_json_response(raw)
        assert isinstance(result, FinalAnswer)
        assert planner.last_parse_error["type"] == "JSONDecodeError"
        assert (
            planner.last_parse_error["raw_thought"]
            == "I will call the retrieval tool next."
        )

    def test_key_error_prefers_json_thought_field(self):
        planner = self._make_planner()
        # Valid JSON but missing the 'action' key — thought is still present.
        raw = '{"thought": "Structured but incomplete reasoning."}'
        result = planner._parse_json_response(raw)
        assert isinstance(result, FinalAnswer)
        assert planner.last_parse_error["type"] == "KeyError"
        assert (
            planner.last_parse_error["raw_thought"]
            == "Structured but incomplete reasoning."
        )
