"""Contract tests for JsonFinalAnswerStreamFilter and the key-value filter's text object.

Each filter must produce exactly the text the planner's parser commits for a
final answer, wherever chunk boundaries fall, and nothing for a reply it
does not read.
"""

import json

import pytest

from fairlib.modules.planning.streaming import (
    JsonFinalAnswerStreamFilter,
    KVFinalAnswerStreamFilter,
)

ANSWER = 'Line "one".\nLine two \u00e9 \U0001f600 \\ end'


def _run(stream_filter, chunks) -> str:
    parts = [stream_filter.feed(chunk) for chunk in chunks]
    parts.append(stream_filter.finish())
    return "".join(parts)


def _react(tool_name: str, tool_input: object) -> str:
    return json.dumps(
        {"thought": "t", "action": {"tool_name": tool_name, "tool_input": tool_input}}
    )


def _multi(actions: list) -> str:
    return json.dumps({"thought": "t", "actions": actions})


REACT_FINAL = _react("final_answer", {"text": ANSWER})


@pytest.mark.parametrize("split_at", range(0, len(REACT_FINAL) + 1, 3))
def test_a_react_final_answer_streams_its_decoded_text_at_every_split(split_at):
    chunks = [REACT_FINAL[:split_at], REACT_FINAL[split_at:]]
    assert _run(JsonFinalAnswerStreamFilter(), chunks) == ANSWER


def test_a_react_final_answer_streams_char_by_char():
    assert _run(JsonFinalAnswerStreamFilter(), list(REACT_FINAL)) == ANSWER


def test_a_multi_action_final_answer_streams_its_text():
    reply = _multi([{"tool_name": "final_answer", "tool_input": {"text": ANSWER}}])
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == ANSWER


def test_a_text_read_before_the_name_is_held_until_the_name_arrives():
    reply = (
        '{"thought": "t", "actions": [{"tool_input": {"text": "held"}, '
        '"tool_name": "final_answer"}]}'
    )
    stream_filter = JsonFinalAnswerStreamFilter()
    head = reply.index('"tool_name"')
    assert stream_filter.feed(reply[:head]) == ""
    assert stream_filter.feed(reply[head:]) + stream_filter.finish() == "held"


@pytest.mark.parametrize(
    "reply",
    [
        _react("calc", {"text": "not an answer"}),
        _multi(
            [
                {"tool_name": "calc", "tool_input": {"expression": "1"}},
                {"tool_name": "final_answer", "tool_input": {"text": "x"}},
            ]
        ),
        "`" * 3 + "json\n" + REACT_FINAL + "\n" + "`" * 3,
        "Here it is: " + REACT_FINAL,
        "Thought: t\nAction:\ntool_name: final_answer\ntool_input: kv",
        _react("final_answer", "a string answer"),
        _react("final_answer", {"text": 5}),
        '{"thought": "t", "action": [',
    ],
    ids=[
        "another_tool",
        "final_answer_not_first",
        "fence",
        "preamble",
        "key_value",
        "string_input",
        "non_string_text",
        "malformed",
    ],
)
def test_any_other_reply_streams_nothing(reply):
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == ""


def test_a_text_held_past_the_cap_streams_nothing(restore_settings_singleton):
    import fairlib.core.config as config_mod

    config_mod.settings.limits.planner.max_stream_hold_chars = 8
    reply = (
        '{"thought": "t", "action": {"tool_input": {"text": "longer than eight"}, '
        '"tool_name": "final_answer"}}'
    )
    assert _run(JsonFinalAnswerStreamFilter(), [reply]) == ""


def test_text_after_the_answer_string_is_not_streamed():
    reply = REACT_FINAL[:-2] + ', "extra": "no"}}'
    assert _run(JsonFinalAnswerStreamFilter(), [reply]) == ANSWER


@pytest.mark.parametrize("anchored", [False, True])
@pytest.mark.parametrize("step", [1, 4, 1000])
def test_the_kv_filter_streams_the_decoded_text_of_a_text_object(anchored, step):
    body = json.dumps({"text": ANSWER})
    reply = f"Thought: done\nAction:\ntool_name: final_answer\ntool_input: {body}"
    chunks = [reply[i : i + step] for i in range(0, len(reply), step)]
    assert _run(KVFinalAnswerStreamFilter(anchored=anchored), chunks) == ANSWER


def test_the_kv_filter_streams_an_object_without_a_text_key_as_written():
    reply = 'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"a": 1} tail'
    assert _run(KVFinalAnswerStreamFilter(), list(reply)) == '{"a": 1} tail'


def test_the_kv_filter_stops_at_the_close_of_the_text_string():
    reply = (
        "Thought: t\nAction:\ntool_name: final_answer\n"
        'tool_input: {"text": "Paris."}\nMore prose.'
    )
    assert _run(KVFinalAnswerStreamFilter(), list(reply)) == "Paris."
