"""Golden-file suite: malformed LLM outputs -> clean FinalAnswer.text.

Every item in MALFORMED_RESPONSES simulates a real scaffolding leak that
has been observed in production tutor runs. Both ReAct planners must
either:

  (a) return a FinalAnswer whose .text contains none of the banned
      scaffolding substrings, OR
  (b) raise PlannerParseError (which the agent retries) when the input
      has no usable content after sanitization.

The suite is the primary regression gate for P0.1 ReAct output hygiene.
"""

import pytest

from fairlib.core.interfaces.planner import PlannerParseError
from fairlib.core.message import FinalAnswer
from fairlib.modules.planning.react_planner import (
    ReActPlanner,
    SimpleReActPlanner,
    _sanitize_react_fallback,
)

BANNED_SUBSTRINGS = (
    "Thought:",
    "Action:",
    "tool_name",
    "tool_input",
    "Final Answer:",
    "final_answer",
)


MALFORMED_RESPONSES = [
    # Leading Thought: prefix followed by usable prose.
    "Thought: ruminations\nGood answer content for the user that is long enough.",
    # Action block trailing usable prose.
    (
        "Here is the detailed explanation the user asked for.\n"
        "Action:\ntool_name: search\ntool_input: ignore me"
    ),
    # Stray tool JSON embedded mid-response.
    'Clean prose here. {"tool_name": "bad", "tool_input": "leak"} continuing on.',
    # Markdown-y wrapped response with scaffolding.
    "**Thought**: thinking\nResponse with substantive content the user can read.",
    # Final Answer: prefix leaked.
    "Final Answer: The solution is straightforward once you see the pattern.",
    # Mixed - Thought, then prose, then rogue JSON, then more prose.
    (
        "Thought: starting\n"
        "This is a coherent explanation about derivatives of polynomials.\n"
        '{"tool_name": "x", "tool_input": "y"}\n'
        "Ending thought."
    ),
    # Response containing protocol terms.
    "You can solve this by calling the final_answer tool_input pattern... "
    "but the real approach is to factor first and then substitute.",
    # Capitalised Action banner.
    "ACTION: ignore\nActually the answer depends on continuity at the endpoint.",
]


GARBAGE_RESPONSES = [
    "",
    "   ",
    "Thought:",
    "Thought:\nAction:",
    "Action:\ntool_name: x\ntool_input: y",
]


def _assert_clean(text: str) -> None:
    assert text, "sanitized FinalAnswer.text should not be empty"
    for banned in BANNED_SUBSTRINGS:
        assert banned not in text, f"scaffolding {banned!r} leaked into {text!r}"


class TestSimpleReActPlannerHygiene:
    @pytest.mark.parametrize("raw", MALFORMED_RESPONSES)
    def test_sanitizes_malformed_response(self, raw):
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        result = planner._parse_simplified_response(raw)
        assert isinstance(result, FinalAnswer)
        _assert_clean(result.text)

    @pytest.mark.parametrize("raw", GARBAGE_RESPONSES)
    def test_raises_on_garbage(self, raw):
        planner = SimpleReActPlanner.__new__(SimpleReActPlanner)
        with pytest.raises(PlannerParseError) as ei:
            planner._parse_simplified_response(raw)
        # raw_output is preserved for debugging
        assert ei.value.raw_output == raw


class TestReActPlannerHygiene:
    @pytest.mark.parametrize("raw", MALFORMED_RESPONSES)
    def test_sanitizes_malformed_response(self, raw):
        planner = ReActPlanner.__new__(ReActPlanner)
        result = planner._parse_json_response(raw)
        assert isinstance(result, FinalAnswer)
        _assert_clean(result.text)

    @pytest.mark.parametrize("raw", GARBAGE_RESPONSES)
    def test_raises_on_garbage(self, raw):
        planner = ReActPlanner.__new__(ReActPlanner)
        with pytest.raises(PlannerParseError) as ei:
            planner._parse_json_response(raw)
        assert ei.value.raw_output == raw


class TestModuleSanitizer:
    def test_returns_cleaned_text_when_usable(self):
        out = _sanitize_react_fallback(
            "Thought: pre\nSubstantive body text that should survive."
        )
        _assert_clean(out)

    def test_strips_all_protocol_terms(self):
        out = _sanitize_react_fallback(
            "Substantive prose answer that mentions delegate once."
        )
        assert "delegate" not in out.lower()

    @pytest.mark.parametrize("raw", GARBAGE_RESPONSES)
    def test_raises_on_garbage_with_raw_output(self, raw):
        with pytest.raises(PlannerParseError) as ei:
            _sanitize_react_fallback(raw)
        assert ei.value.raw_output == raw
