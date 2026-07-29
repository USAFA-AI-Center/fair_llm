"""Contract tests for KVFinalAnswerStreamFilter.

The filter must produce exactly the final-answer text regardless of
where chunk boundaries fall - including boundaries inside the markers
themselves - and nothing at all for a tool-call turn.
"""

import pytest

from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

FINAL_TURN = (
    "Thought: I have everything I need.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    "tool_input: The answer is 42.\n"
)
ANSWER = "The answer is 42."

TOOL_TURN = (
    "Thought: I should calculate.\n"
    "Action:\n"
    "tool_name: calculator\n"
    "tool_input: 6 * 7\n"
)


def run_filter(chunks) -> str:
    stream_filter = KVFinalAnswerStreamFilter()
    parts = [stream_filter.feed(chunk) for chunk in chunks]
    parts.append(stream_filter.finish())
    return "".join(parts)


@pytest.mark.parametrize("split_at", range(len(FINAL_TURN) + 1))
def test_every_split_point_yields_exact_answer(split_at):
    chunks = [FINAL_TURN[:split_at], FINAL_TURN[split_at:]]
    assert run_filter(chunks) == ANSWER


def test_char_by_char_yields_exact_answer():
    assert run_filter(list(FINAL_TURN)) == ANSWER


def test_single_chunk_yields_exact_answer():
    assert run_filter([FINAL_TURN]) == ANSWER


def test_no_trailing_newline_flushes_via_finish():
    completion = FINAL_TURN.rstrip("\n")
    stream_filter = KVFinalAnswerStreamFilter()
    fed = stream_filter.feed(completion)
    flushed = stream_filter.finish()
    assert fed + flushed == ANSWER


def test_marker_split_mid_answer_line_streams_incrementally():
    stream_filter = KVFinalAnswerStreamFilter()
    head = "Thought: done\nAction:\ntool_name: final_answer\ntool_input: The answer"
    out = stream_filter.feed(head)
    out += stream_filter.feed(" is 42.")
    out += stream_filter.finish()
    assert out == ANSWER


def test_tool_call_turn_yields_nothing():
    assert run_filter([TOOL_TURN]) == ""


def test_text_after_answer_newline_is_ignored():
    hallucinated = FINAL_TURN + "Observation: I made this up.\nMore text.\n"
    assert run_filter([hallucinated]) == ANSWER


def test_case_insensitive_markers():
    completion = (
        "Thought: done\n"
        "Action:\n"
        "Tool_Name: Final_Answer\n"
        "Tool_Input: ok then\n"
    )
    assert run_filter([completion]) == "ok then"


def test_action_and_tool_name_on_one_line():
    completion = "Thought: done\nAction: tool_name: final_answer\ntool_input: compact\n"
    assert run_filter([completion]) == "compact"


def test_used_filter_is_inert():
    stream_filter = KVFinalAnswerStreamFilter()
    stream_filter.feed(FINAL_TURN)
    stream_filter.finish()
    assert stream_filter.feed("tool_input: again\n") == ""
