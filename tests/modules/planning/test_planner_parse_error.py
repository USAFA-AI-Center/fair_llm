# <NOT_REVIEWED>
# test_planner_parse_error.py
"""Tests for PlannerParseError behavior at the key-value reply boundary."""

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import FairlibError, PlannerParseError
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ReplyFormat
from fairlib.modules.planning.react_planner import ReActPlanner


def _key_value_planner() -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=ToolRegistry(),
        reply_format=ReplyFormat.KEY_VALUE,
    )


class TestPlannerParseError:
    """The contract for malformed LLM output is to raise, not to launder."""

    def test_is_fairliberror_not_value_error(self):
        # Clean taxonomy: PlannerParseError is a FairlibError and nothing else.
        assert issubclass(PlannerParseError, FairlibError)
        assert not issubclass(PlannerParseError, ValueError)


def test_parse_json_degenerate_brace_flood_fails_fast():
    """A brace-heavy degenerate completion (local-model repetition collapse)
    must be rejected in linear time. A greedy DOTALL regex backtracks
    quadratically here - a megabyte of '{' pins the event loop for minutes -
    so on a regression this test hangs rather than passes. ReActPlanner
    reads the reply with read_json_strict, which this guards.
    """
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    with pytest.raises(PlannerParseError):
        planner._parse_response("{" * 1_000_000)


def test_react_planner_accepts_empty_thought():
    # Only a MISSING thought is a contract violation; an empty thought
    # string is a usable turn, at one action per turn as in a batch.
    from fairlib.core.message import ToolCallBatch

    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    step = planner._parse_response(
        '{"thought": "", "action": {"tool_name": "calc", "tool_input": {"e": "2+2"}}}'
    )
    assert isinstance(step, ToolCallBatch)
    assert step.thought.text == ""


def test_sync_plan_inside_running_loop_raises_typed_error():
    # The sync wrapper cannot block inside a running loop; the failure is
    # a typed ConfigurationError pointing at aplan, never a bare
    # RuntimeError crossing the fairlib boundary.
    import asyncio

    from fairlib.core.errors import ConfigurationError

    planner = _key_value_planner()

    async def scenario():
        with pytest.raises(ConfigurationError):
            planner.plan([], "q")

    asyncio.run(scenario())


class TestParseErrorNamesTheMissingLine:
    """A near-miss response is told which required line it omitted."""

    def _planner(self):
        return _key_value_planner()

    def test_missing_tool_name_is_named(self):
        raw = (
            "Thought: The utterance does not invite action.\n"
            "Action:\n"
            'tool_input: {"uid": "u001", "judgments": {}}\n'
        )
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        text = str(ei.value)
        assert "omitted the 'tool_name:' line" in text
        assert "present: 'Thought:', 'Action:', 'tool_input:'" in text
        assert ei.value.raw_output == raw

    def test_missing_thought_is_named(self):
        raw = "Action:\ntool_name: final_answer\ntool_input: done\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        assert "omitted the 'Thought:' line" in str(ei.value)

    def test_two_missing_lines_are_both_named(self):
        raw = "Thought: only thinking\ntool_input: x\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        assert "omitted the 'Action:' and 'tool_name:' lines" in str(ei.value)

    def test_prose_with_no_label_keeps_the_general_wording(self):
        raw = "I think you should review the chain rule."
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        assert "omitted" not in str(ei.value)
        assert "requires 'Thought:', 'Action:', 'tool_name:', and 'tool_input:'" in str(
            ei.value
        )


class TestMissingLabelsAsData:
    """The omitted labels ride on the error as data, not only as prose."""

    def _planner(self):
        return _key_value_planner()

    def test_the_error_carries_the_omitted_label(self):
        raw = "Thought: t\nAction:\ntool_input: {}\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        assert ei.value.missing_labels == ("tool_name:",)

    def test_a_response_with_no_label_carries_all_four(self):
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response("plain prose, no labels")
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

        import fairlib.modules.planning.key_value_reply as kv

        raw = "x Thought: " * 50_000 + "\nAction:\ntool_input: {}\n"
        with patch.object(kv, "limit", lambda *path: 1000):
            assert kv.missing_key_value_labels(raw) == ()
            with pytest.raises(PlannerParseError) as ei:
                self._planner()._parse_response(raw)
        assert ei.value.missing_labels == ()
        assert "omitted" not in str(ei.value)

    @pytest.mark.parametrize("dropped", range(16))
    def test_dropping_any_lines_reports_exactly_those_lines(self, dropped):
        from fairlib.core.types import KEY_VALUE_LABELS
        from fairlib.modules.planning.key_value_reply import missing_key_value_labels

        lines = (
            "Thought: the reasoning runs long here",
            "Action:",
            "tool_name: calc",
            "tool_input: 2+2",
        )
        kept = [line for i, line in enumerate(lines) if not dropped & (1 << i)]
        expected = tuple(
            label for i, label in enumerate(KEY_VALUE_LABELS) if dropped & (1 << i)
        )
        assert missing_key_value_labels("\n".join(kept)) == expected

    def test_dropping_only_action_reports_only_action(self):
        # With no Action: to follow, tool_name: is found as a line label,
        # so the model is not told to add a line it already wrote.
        raw = "Thought: the reasoning\ntool_name: calc\ntool_input: 2+2\n"
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response(raw)
        assert ei.value.missing_labels == ("Action:",)
        assert "omitted the 'Action:' line (present:" in str(ei.value)

    def test_three_omitted_lines_read_as_an_english_list(self):
        with pytest.raises(PlannerParseError) as ei:
            self._planner()._parse_response("Thought: only this\n")
        assert "omitted the 'Action:', 'tool_name:', and 'tool_input:' lines" in str(
            ei.value
        )
