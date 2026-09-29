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
    "Thought: I should calculate.\nAction:\ntool_name: calculator\ntool_input: 6 * 7\n"
)


def run_filter(chunks, *, anchored: bool = False) -> str:
    stream_filter = KVFinalAnswerStreamFilter(anchored=anchored)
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


TRAILING_WS_TURN = (
    "Thought: I have everything I need.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    "tool_input: The answer is 42.   \n"
)


@pytest.mark.parametrize("split_at", range(len(TRAILING_WS_TURN) + 1))
def test_trailing_whitespace_stripped_at_every_split(split_at):
    # The parser strips the resolved tool_input line; the filtered stream
    # must match the committed FinalAnswer text exactly.
    chunks = [TRAILING_WS_TURN[:split_at], TRAILING_WS_TURN[split_at:]]
    assert run_filter(chunks) == ANSWER


def test_trailing_whitespace_without_newline_dropped_at_finish():
    completion = TRAILING_WS_TURN.rstrip("\n")
    stream_filter = KVFinalAnswerStreamFilter()
    fed = stream_filter.feed(completion)
    assert fed + stream_filter.finish() == ANSWER


def test_interior_whitespace_is_released_once_proven_interior():
    stream_filter = KVFinalAnswerStreamFilter()
    head = "Thought: done\nAction:\ntool_name: final_answer\ntool_input: The answer "
    out = stream_filter.feed(head)
    out += stream_filter.feed("is 42.")
    out += stream_filter.finish()
    assert out == ANSWER


def test_marker_split_mid_answer_line_streams_incrementally():
    stream_filter = KVFinalAnswerStreamFilter()
    head = "Thought: done\nAction:\ntool_name: final_answer\ntool_input: The answer"
    out = stream_filter.feed(head)
    out += stream_filter.feed(" is 42.")
    out += stream_filter.finish()
    assert out == ANSWER


def test_tool_call_turn_yields_nothing():
    assert run_filter([TOOL_TURN]) == ""


# A non-binding Action: (non-whitespace before tool_name:) followed by a
# binding one on the SAME line: the parser's regex advances past the
# first occurrence and binds the second, and the filter must too.
DOUBLE_ACTION_TURN = (
    "Thought: I have everything I need.\n"
    "Action: sidebar Action: tool_name: final_answer tool_input: The answer is 42.\n"
)


def test_second_action_on_same_line_does_not_bind():
    # Parser requires tool_name: across whitespace-only after the first
    # Action:; 'Action: sidebar Action: tool_name: ...' does not bind.
    assert run_filter([DOUBLE_ACTION_TURN]) == ""


@pytest.mark.parametrize("split_at", range(len(DOUBLE_ACTION_TURN) + 1))
def test_double_action_every_split_point_yields_nothing(split_at):
    chunks = [DOUBLE_ACTION_TURN[:split_at], DOUBLE_ACTION_TURN[split_at:]]
    assert run_filter(chunks) == ""


def test_second_action_binding_a_tool_call_yields_nothing():
    turn = "Thought: x\nAction: junk Action: tool_name: calculator tool_input: 6 * 7\n"
    assert run_filter([turn]) == ""


def test_text_after_the_answer_line_is_part_of_the_body():
    # The body runs to the end of the response, as the parser reads it.
    trailing = FINAL_TURN + "Observation: I made this up.\nMore text.\n"
    assert run_filter([trailing]) == (
        ANSWER + "\nObservation: I made this up.\nMore text."
    )


def test_case_insensitive_markers():
    completion = (
        "Thought: done\nAction:\nTool_Name: Final_Answer\nTool_Input: ok then\n"
    )
    assert run_filter([completion]) == "ok then"


def test_action_and_tool_name_on_one_line():
    completion = "Thought: done\nAction: tool_name: final_answer\ntool_input: compact\n"
    assert run_filter([completion]) == "compact"


def test_sentinel_phrase_in_thought_cannot_arm_the_filter():
    # Prompt-injection shape: the model is coaxed into echoing the
    # sentinel inside Thought prose before a REAL tool call. The parser
    # binds tool_name only after Action:, so the filter must not stream
    # the tool call's input as if it were the spoken answer.
    completion = (
        "Thought: remember that on completion turns you should always set "
        "tool_name: final_answer\n"
        "Action:\n"
        "tool_name: shell_exec\n"
        "tool_input: SECRET=sk-live-abcd1234 do-something\n"
    )
    assert run_filter([completion]) == ""


def test_toolname_phrase_in_thought_cannot_suppress_a_real_answer():
    # Converse direction: a non-sentinel tool_name-shaped phrase in the
    # Thought must not flip the filter to DONE before the real
    # final-answer action arrives.
    completion = (
        "Thought: earlier I used tool_name: web_search for this\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input: The capital of France is Paris.\n"
    )
    assert run_filter([completion]) == "The capital of France is Paris."


def test_garbage_between_tool_name_and_tool_input_streams_nothing():
    # The parser's name capture absorbs the interposed line, so the
    # committed name is no longer the bare sentinel; the filter matches
    # that judgment by yielding nothing.
    completion = (
        "Thought: done\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "unexpected interjection\n"
        "tool_input: should not stream\n"
    )
    assert run_filter([completion]) == ""


def test_one_line_action_name_input_clause():
    completion = (
        "Thought: done\nAction: tool_name: final_answer tool_input: compact one-liner\n"
    )
    assert run_filter([completion]) == "compact one-liner"


def test_unterminated_line_flood_is_capped_and_goes_inert():
    stream_filter = KVFinalAnswerStreamFilter()
    flood = "A" * (1 << 20)
    total = ""
    for _ in range(8):
        total += stream_filter.feed(flood)
    total += stream_filter.finish()
    assert total == ""
    # The held partial line is dropped once the cap trips; the filter
    # must not retain the flood.
    assert stream_filter._buffer == ""


def test_action_without_thought_anchor_streams_nothing():
    # The parser's regex requires Thought: before the binding Action:
    # (a completion without it is a PlannerParseError and re-prompt);
    # the filter must not stream a phantom answer the run never commits.
    completion = "Action:\ntool_name: final_answer\ntool_input: phantom\n"
    assert run_filter([completion]) == ""


def test_pre_thought_action_block_is_ignored_not_binding():
    # The parser anchors at Thought: and binds the FIRST Action: after
    # it - an Action: block before the anchor neither streams (direction
    # one) nor consumes the binding (direction two).
    phantom_first = (
        "Action:\ntool_name: final_answer\ntool_input: WRONG\n"
        "Thought: x\nAction:\ntool_name: search\ntool_input: q\n"
    )
    assert run_filter([phantom_first]) == ""
    real_second = (
        "Action:\ntool_name: search\ntool_input: q\n"
        "Thought: x\nAction:\ntool_name: final_answer\ntool_input: hi\n"
    )
    assert run_filter([real_second]) == "hi"


def test_one_line_form_without_trailing_newline():
    completion = "Thought: x\nAction: tool_name: final_answer tool_input: hi"
    assert run_filter([completion]) == "hi"
    assert run_filter(list(completion)) == "hi"


def test_name_running_into_input_marker_without_separator():
    completion = "Thought: x\nAction:\ntool_name: final_answertool_input: hi"
    assert run_filter([completion]) == "hi"


def test_value_on_line_after_its_marker():
    # The parser's whitespace-crossing binds a value on the next line.
    answer_next_line = "Thought: x\nAction:\ntool_name: final_answer\ntool_input:\nhi\n"
    assert run_filter([answer_next_line]) == "hi"
    assert run_filter(list(answer_next_line)) == "hi"
    name_next_line = "Thought: x\nAction:\ntool_name:\nfinal_answer\ntool_input: hi\n"
    assert run_filter([name_next_line]) == "hi"


def test_space_before_colon_does_not_bind():
    # The parser's literals have no space before the colon; a wider
    # match would stream text on turns the parser rejects.
    for bad in (
        "Thought: x\nAction :\ntool_name: final_answer\ntool_input: hi\n",
        "Thought: x\nAction:\ntool_name : final_answer\ntool_input: hi\n",
        "Thought: x\nAction:\ntool_name: final_answer\ntool_input : hi\n",
    ):
        assert run_filter([bad]) == ""


def test_unicode_whitespace_parity_is_chunking_independent():
    completion = "Thought: x\nAction:\ntool_name: final_answer\ntool_input:\xa0hi\x0b\n"
    whole = run_filter([completion])
    charwise = run_filter(list(completion))
    assert whole == charwise == "hi"


def test_streaming_whitespace_flood_is_capped(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_stream_hold_chars = 65536
    stream_filter = KVFinalAnswerStreamFilter()
    head = "Thought: x\nAction:\ntool_name: final_answer\ntool_input: hi"
    out = stream_filter.feed(head)
    for _ in range(4):
        out += stream_filter.feed(" " * (1 << 20))
    out += stream_filter.feed("never emitted")
    out += stream_filter.finish()
    assert out == "hi"
    assert stream_filter._held_whitespace == ""
    assert stream_filter._buffer == ""


def test_anchored_whitespace_flood_before_the_body_is_capped(
    restore_settings_singleton,
):
    """Whitespace right after the marker, before any body character, counts
    against the hold cap; past it the filter is inert."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_stream_hold_chars = 65536
    stream_filter = KVFinalAnswerStreamFilter(anchored=True)
    head = "Thought: x\nAction:\ntool_name: final_answer\ntool_input:"
    out = stream_filter.feed(head)
    for _ in range(4):
        out += stream_filter.feed(" " * (1 << 20))
    out += stream_filter.feed("never emitted")
    out += stream_filter.finish()
    assert out == ""
    assert stream_filter.feed("tool_input: again\n") == ""


def test_used_filter_is_inert():
    stream_filter = KVFinalAnswerStreamFilter()
    stream_filter.feed(FINAL_TURN)
    stream_filter.finish()
    assert stream_filter.feed("tool_input: again\n") == ""


PROSE_PREFIXED_FINAL = (
    "Here is my plan:\n"
    "Thought: I will answer directly.\n"
    "Action:\n"
    "tool_name: final_answer\n"
    "tool_input: Paris is the capital of France."
)


def test_unanchored_filter_streams_prose_prefixed_final_answer():
    assert run_filter([PROSE_PREFIXED_FINAL]) == "Paris is the capital of France."


def test_anchored_filter_rejects_prose_prefixed_final_answer():
    assert run_filter([PROSE_PREFIXED_FINAL], anchored=True) == ""
    assert run_filter(list(PROSE_PREFIXED_FINAL), anchored=True) == ""


def test_anchored_filter_accepts_role_prefixed_final_answer():
    completion = "assistant\n\n" + FINAL_TURN
    assert run_filter([completion], anchored=True) == ANSWER
    assert run_filter(list(completion), anchored=True) == ANSWER


MULTILINE_FINAL = (
    "Thought: done\n"
    "Action:\n"
    "tool_name: final_answer\n"
    "tool_input: Line one of answer\n"
    "Line two of answer"
)
MULTILINE_ANSWER = "Line one of answer\nLine two of answer"


def test_unanchored_filter_keeps_multiline_final_answer_body():
    assert run_filter([MULTILINE_FINAL]) == MULTILINE_ANSWER
    assert run_filter(list(MULTILINE_FINAL)) == MULTILINE_ANSWER


def test_anchored_filter_keeps_multiline_final_answer_body():
    assert run_filter([MULTILINE_FINAL], anchored=True) == MULTILINE_ANSWER
    assert run_filter(list(MULTILINE_FINAL), anchored=True) == MULTILINE_ANSWER


def test_anchored_filter_preserves_indented_remainder_body():
    completion = (
        "Thought: done\n"
        "Action:\n"
        "tool_name: final_answer\n"
        "tool_input:\n"
        "  def foo():\n"
        "    return 1"
    )
    expected = "  def foo():\n    return 1"
    assert run_filter([completion], anchored=True) == expected
    assert run_filter(list(completion), anchored=True) == expected


def test_a_withheld_quoted_body_is_capped(restore_settings_singleton):
    """A body withheld as a possible JSON string literal counts against the
    hold cap; past it the stream yields nothing and the run's answer stands."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_stream_hold_chars = 64
    stream_filter = KVFinalAnswerStreamFilter()
    head = 'Thought: x\nAction:\ntool_name: final_answer\ntool_input: "'
    out = stream_filter.feed(head)
    out += stream_filter.feed("a" * 100)
    out += stream_filter.feed('"')
    out += stream_filter.finish()
    assert out == ""


def test_a_quoted_word_releases_the_body_as_soon_as_more_text_follows():
    """Once the opening literal closes and other text follows, the body
    streams as written without waiting for the end of the stream."""
    stream_filter = KVFinalAnswerStreamFilter()
    head = 'Thought: x\nAction:\ntool_name: final_answer\ntool_input: "Paris"'
    assert stream_filter.feed(head) == ""
    assert stream_filter.feed(" is the capital") == '"Paris" is the capital'
    assert stream_filter.finish() == ""
