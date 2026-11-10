# <NOT_REVIEWED>
# tests/modules/planning/test_final_answer_body.py
"""A key-value final answer's body, read by the parser and the stream filter alike.

The body is the text after tool_input: through the end of the response, and
the parser reads it as exactly one {"text": "..."} object, the taught shape:
anything else (bare text, a list, a JSON string literal, another object, text
after the object) is refused. The stream filter passes exactly the text the
parser reads, whatever the chunking, and nothing for a body it refuses.
ReActPlanner reads only its JSON object and refuses a key-value reply.
"""

from __future__ import annotations

import json

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError
from fairlib.core.message import FinalAnswer
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

HEAD = "Thought: I have what I need.\nAction:\ntool_name: final_answer\n"

# (id, completion, the answer the body is or reads as); only the text-object
# bodies (READ) are read, every other one is refused.
CASES = [
    (
        "single_line",
        HEAD + "tool_input: The answer is 42.\n",
        "The answer is 42.",
    ),
    (
        "multi_line_list",
        HEAD + "tool_input: The results are as follows:\n- a.py\n- b.py\n",
        "The results are as follows:\n- a.py\n- b.py",
    ),
    (
        "body_on_the_next_line",
        HEAD + "tool_input:\nThe files in the mcp directory are:\n1. x.py\n2. y.py",
        "The files in the mcp directory are:\n1. x.py\n2. y.py",
    ),
    (
        "multi_line_with_trailing_prose",
        HEAD
        + "tool_input: The files are:\n\n1. x.py\n2. y.py\n\n"
        + "Let me know if you need anything else.\n",
        "The files are:\n\n1. x.py\n2. y.py\n\nLet me know if you need anything else.",
    ),
    (
        "trailing_label_shaped_line_is_body",
        HEAD + 'tool_input: Done.\n<observation tool="check">the check passed.\n',
        'Done.\n<observation tool="check">the check passed.',
    ),
    (
        "trailing_whitespace_and_blank_lines",
        HEAD + "tool_input: First line.  \n  indented second   \n\n\n",
        "First line.  \n  indented second",
    ),
    (
        "json_text_body",
        HEAD + 'tool_input: {"total": 3,\n"unit": "files"}\n',
        '{"total": 3,\n"unit": "files"}',
    ),
    (
        "one_json_string_literal_is_its_text",
        HEAD + 'tool_input: "Sprint Review is booked in Denver."\n',
        "Sprint Review is booked in Denver.",
    ),
    (
        "literal_with_escapes_and_a_raw_newline",
        HEAD + 'tool_input: "Say \\"hi\\".\nBye.\\tDone."\n',
        'Say "hi".\nBye.\tDone.',
    ),
    (
        "literal_on_the_next_line",
        HEAD + 'tool_input:\n"Paris is the capital."',
        "Paris is the capital.",
    ),
    (
        "opening_quote_then_more_text_is_kept",
        HEAD + 'tool_input: "Paris" is the capital.\n',
        '"Paris" is the capital.',
    ),
    (
        "two_literals_are_kept",
        HEAD + 'tool_input: "Yes" and\n"no"\n',
        '"Yes" and\n"no"',
    ),
    (
        "unterminated_literal_is_kept",
        HEAD + 'tool_input: "Paris is the capital.\n',
        '"Paris is the capital.',
    ),
    (
        "lone_surrogate_literal_is_kept_as_written",
        HEAD + 'tool_input: "\\ud800"\n',
        '"\\ud800"',
    ),
    (
        "text_object_is_its_text",
        HEAD + 'tool_input: {"text": "Two lines:\\n- a.py \\"x\\""}\n',
        'Two lines:\n- a.py "x"',
    ),
    (
        "text_object_across_lines",
        HEAD + 'tool_input:\n{\n  "text": "Paris."\n}\n',
        "Paris.",
    ),
]


_STRICT_READ = {"text_object_is_its_text", "text_object_across_lines"}
READ = [case for case in CASES if case[0] in _STRICT_READ]


def _stream(text: str, chunks: list[str]) -> str:
    stream_filter = KVFinalAnswerStreamFilter()
    parts = [stream_filter.feed(chunk) for chunk in chunks]
    parts.append(stream_filter.finish())
    return "".join(parts)


def _chunkings(text: str) -> list[list[str]]:
    """The whole text, one character at a time, and every two-piece split."""
    ways = [[text], list(text)]
    ways.extend([text[:cut], text[cut:]] for cut in range(1, len(text)))
    return ways


def _key_value_planner() -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=ToolRegistry(),
        reply_format=ReplyFormat.KEY_VALUE,
    )


def _key_value_parse(text: str) -> FinalAnswer:
    step = _key_value_planner()._parse_response(text)
    assert isinstance(step, FinalAnswer)
    return step


def _react_parse(text: str) -> FinalAnswer:
    step = ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry()
    )._parse_response(text)
    assert isinstance(step, FinalAnswer)
    return step


@pytest.mark.parametrize(
    ("text", "answer"), [c[1:] for c in READ], ids=[c[0] for c in READ]
)
def test_the_stream_matches_the_key_value_parser(text, answer):
    for chunks in _chunkings(text):
        assert _stream(text, chunks) == answer, chunks


def test_a_json_shaped_final_answer_streams_nothing_and_both_parsers_return_it():
    text = json.dumps(
        {
            "thought": "done",
            "action": {
                "tool_name": "final_answer",
                "tool_input": {"text": "Line one\nLine two"},
            },
        }
    )
    assert _key_value_parse(text).text == "Line one\nLine two"
    assert _react_parse(text).text == "Line one\nLine two"
    assert _stream(text, [text]) == ""


def test_a_prose_preamble_does_not_change_the_body():
    text = "Here is my answer.\n" + READ[0][1]
    assert _key_value_parse(text).text == READ[0][2]
    for chunks in _chunkings(text):
        assert _stream(text, chunks) == READ[0][2], chunks


ONE_LINE_HEAD = "Thought: done\nAction: tool_name: final_answer tool_input:"


def _one_line_variants() -> list[tuple[str, str]]:
    """Every read body behind the one-line Action head, with and without a final newline."""
    variants = []
    for case_id, text, _ in READ:
        body = text[len(HEAD) + len("tool_input:") :]
        for suffix_id, completion in (
            ("newline", ONE_LINE_HEAD + body),
            ("no_newline", ONE_LINE_HEAD + body.rstrip("\n")),
        ):
            variants.append((f"{case_id}-{suffix_id}", completion))
    return variants


@pytest.mark.parametrize(
    "text",
    [v[1] for v in _one_line_variants()],
    ids=[v[0] for v in _one_line_variants()],
)
def test_one_line_action_head_streams_what_the_parser_commits(text):
    simple = _key_value_parse(text).text
    for chunks in _chunkings(text):
        assert _stream(text, chunks) == simple, chunks


@pytest.mark.parametrize("body", [" \t\n", "\t\n", "   ", "\n\n"])
def test_a_whitespace_only_body_is_refused_and_streams_nothing(body):
    text = HEAD + "tool_input:" + body
    with pytest.raises(PlannerParseError):
        _key_value_parse(text)
    for chunks in _chunkings(text):
        assert _stream(text, chunks) == ""


@pytest.mark.parametrize(
    ("case_id", "text", "answer"), CASES, ids=[c[0] for c in CASES]
)
def test_the_parser_reads_only_the_text_object(case_id, text, answer):
    planner = _key_value_planner()
    if case_id in _STRICT_READ:
        assert planner._parse_response(text).text == answer
        return
    with pytest.raises(PlannerParseError):
        planner._parse_response(text)


@pytest.mark.parametrize("parse", [_key_value_parse, _react_parse])
def test_a_text_object_followed_by_more_text_is_refused_and_streams_its_text(parse):
    text = HEAD + 'tool_input: {"text": "Paris."}\nIt is the capital.\n'
    with pytest.raises(PlannerParseError):
        parse(text)
    for chunks in _chunkings(text):
        assert _stream(text, chunks) == "Paris.", chunks
