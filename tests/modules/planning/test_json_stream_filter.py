# tests/modules/planning/test_json_stream_filter.py
"""Contract tests for JsonFinalAnswerStreamFilter and the key-value filter's text object.

Each filter must produce exactly the text the planner's parser commits for a
final answer, wherever chunk boundaries fall, and nothing for a reply it
does not read.
"""

import json

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.modules.planning.streaming import (
    JsonFinalAnswerStreamFilter,
    KVFinalAnswerStreamFilter,
)
from tests.wall_clock import within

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


def test_a_batch_final_answer_streams_its_text():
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


@pytest.mark.parametrize("step", [1, 4, 1000])
def test_the_kv_filter_streams_the_decoded_text_of_a_text_object(step):
    body = json.dumps({"text": ANSWER})
    reply = f"Thought: done\nAction:\ntool_name: final_answer\ntool_input: {body}"
    chunks = [reply[i : i + step] for i in range(0, len(reply), step)]
    assert _run(KVFinalAnswerStreamFilter(), chunks) == ANSWER


def test_the_kv_filter_stops_at_the_close_of_the_text_string():
    reply = (
        "Thought: t\nAction:\ntool_name: final_answer\n"
        'tool_input: {"text": "Paris."}\nMore prose.'
    )
    assert _run(KVFinalAnswerStreamFilter(), list(reply)) == "Paris."


def _committed_answer(reply: str) -> str:
    """The final-answer text ReActPlanner commits for reply, or "" when it reads no answer."""
    from fairlib.core.errors import PlannerParseError
    from fairlib.core.message import FinalAnswer
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.planning.react_planner import ReActPlanner
    from tests.modules.planning.scripted_model import reply_model

    planner = ReActPlanner(
        llm=reply_model(""), tool_registry=ToolRegistry(), stream=False
    )
    try:
        step = planner._parse_json_action(reply)
    except PlannerParseError:
        return ""
    return step.text if isinstance(step, FinalAnswer) else ""


_SURROGATE_ANSWER = "smile \U0001f600 end"

# Replies the planner reads; the filter streams exactly the text it commits.
_READ_REPLIES = {
    "indented": json.dumps(
        {
            "thought": "t",
            "action": {"tool_name": "final_answer", "tool_input": {"text": ANSWER}},
        },
        indent=4,
    ),
    "spaces-around-colons": (
        '{ "thought" :  "t" , "action" : { "tool_name" : "final_answer" , '
        '"tool_input" : { "text" : "spaced" } } }'
    ),
    "surrogate-pair-escape": json.dumps(
        {
            "thought": "t",
            "action": {
                "tool_name": "final_answer",
                "tool_input": {"text": _SURROGATE_ANSWER},
            },
        }
    ),
    "bmp-and-tab-escapes": (
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "a\\u00e9\\tb"}}}'
    ),
    "markers-inside-the-thought": json.dumps(
        {
            "thought": '"tool_name": "final_answer", "tool_input": {"text": "no"}',
            "action": {"tool_name": "calc", "tool_input": {"expression": "1"}},
        }
    ),
}


@pytest.mark.parametrize("name", sorted(_READ_REPLIES))
def test_the_filter_streams_what_the_parser_commits_at_every_split(name):
    reply = _READ_REPLIES[name]
    committed = _committed_answer(reply)
    assert (committed == "") is (name == "markers-inside-the-thought")
    for split_at in range(len(reply) + 1):
        chunks = [reply[:split_at], reply[split_at:]]
        assert _run(JsonFinalAnswerStreamFilter(), chunks) == committed


def test_a_reply_cut_inside_the_answer_streams_the_text_read_so_far():
    cut = REACT_FINAL[: REACT_FINAL.index("two")]
    assert _committed_answer(cut) == ""
    assert _run(JsonFinalAnswerStreamFilter(), list(cut)) == 'Line "one".\nLine '


def test_a_repeated_text_key_streams_the_first_text_only():
    reply = (
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": {"text": "first", "text": "second"}}}'
    )
    assert _committed_answer(reply) == ""
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == "first"


def test_a_final_answer_first_in_a_batch_streams_its_text_before_the_refusal():
    reply = _multi(
        [
            {"tool_name": "final_answer", "tool_input": {"text": "early"}},
            {"tool_name": "calc", "tool_input": {"expression": "1"}},
        ]
    )
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == "early"


def test_a_text_key_nested_below_the_input_is_not_the_answer():
    reply = (
        '{"thought": "t", "action": {"tool_name": "final_answer", '
        '"tool_input": {"meta": {"text": "nested"}, "text": "real"}}}'
    )
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == "real"


def test_a_long_held_text_is_counted_not_rejoined_per_delta():
    head = '{"thought": "x", "actions": [{"tool_input": {"text": "'
    tail = '"}, "tool_name": "final_answer"}]}'
    deltas = [head] + ["a"] * 200_000 + [tail]
    out = within(10.0, lambda: _run(JsonFinalAnswerStreamFilter(), deltas))
    assert out == "a" * 200_000


def test_many_string_values_deep_in_the_reply_read_a_bounded_path_each(monkeypatch):
    from fairlib.modules.planning import streaming

    reads = {"keys": 0}

    class _CountingFrame(streaming._Frame):
        """A frame whose key reads are counted: the work a string value costs."""

        @property
        def key(self):
            reads["keys"] += 1
            return self.__dict__["key"]

        @key.setter
        def key(self, value):  # pyright: ignore[reportIncompatibleVariableOverride]
            self.__dict__["key"] = value

    monkeypatch.setattr(streaming, "_Frame", _CountingFrame)
    values = 2_000
    deltas = ['{"a": ' + "[" * 250] + ['"v", '] * values
    assert _run(JsonFinalAnswerStreamFilter(), deltas) == ""
    # Each value reads a fixed number of keys, whatever the depth it sits at.
    assert reads["keys"] <= 10 * values


def test_a_reply_nested_deeper_than_the_json_depth_cap_streams_nothing():
    from fairlib.core.json_utils import MAX_JSON_DEPTH

    def reply(depth):
        nest = "[" * depth + "]" * depth
        return (
            '{"thought": "t", "pad": ' + nest + ', "action": {"tool_name": '
            '"final_answer", "tool_input": {"text": "after"}}}'
        )

    assert _run(JsonFinalAnswerStreamFilter(), [reply(MAX_JSON_DEPTH - 1)]) == "after"
    stream_filter = JsonFinalAnswerStreamFilter()
    assert _run(stream_filter, [reply(MAX_JSON_DEPTH)]) == ""
    assert len(stream_filter._stack) <= MAX_JSON_DEPTH


# One stream per filter: once finished, a filter is spent.

_FINAL_REPLIES = {
    JsonFinalAnswerStreamFilter: '{"thought": "t", "action": {"tool_name": '
    '"final_answer", "tool_input": {"text": "ok"}}}',
    KVFinalAnswerStreamFilter: "Thought: t\nAction:\ntool_name: final_answer\n"
    'tool_input: {"text": "ok"}\n',
}


@pytest.mark.parametrize("filter_class", list(_FINAL_REPLIES))
def test_a_finished_filter_refuses_a_feed(filter_class):
    stream_filter = filter_class()
    assert _run(stream_filter, [_FINAL_REPLIES[filter_class]]) == "ok"
    with pytest.raises(ConfigurationError, match="finished"):
        stream_filter.feed("more")


@pytest.mark.parametrize("filter_class", list(_FINAL_REPLIES))
def test_a_finished_filter_refuses_a_second_finish(filter_class):
    stream_filter = filter_class()
    stream_filter.feed("Thought: ")
    assert stream_filter.finish() == ""
    with pytest.raises(ConfigurationError, match="finished"):
        stream_filter.finish()


@pytest.mark.parametrize("filter_class", list(_FINAL_REPLIES))
def test_a_finished_filter_refuses_an_empty_feed(filter_class):
    stream_filter = filter_class()
    stream_filter.finish()
    with pytest.raises(ConfigurationError, match="finished"):
        stream_filter.feed("")


def test_a_closed_json_answer_takes_later_feeds_as_nothing_until_finish():
    stream_filter = JsonFinalAnswerStreamFilter()
    assert stream_filter.feed(_FINAL_REPLIES[JsonFinalAnswerStreamFilter]) == "ok"
    assert stream_filter.feed(" trailing") == ""
    assert stream_filter.finish() == ""


@pytest.mark.parametrize(
    "name",
    ["final_answer", "Final_Answer", "FINAL_ANSWER", " final_answer", "final_answer "],
)
def test_the_json_filter_streams_a_name_exactly_when_the_parse_reads_a_final_answer(
    name,
):
    from fairlib.core.message import FinalAnswer
    from fairlib.core.tool_registry import ToolRegistry
    from fairlib.modules.planning.react_planner import ReActPlanner

    reply = _react(name, {"text": ANSWER})
    planner = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )
    parsed = isinstance(planner._parse_response(reply), FinalAnswer)
    expected = ANSWER if parsed else ""
    assert _run(JsonFinalAnswerStreamFilter(), [reply]) == expected
    assert _run(JsonFinalAnswerStreamFilter(), list(reply)) == expected
