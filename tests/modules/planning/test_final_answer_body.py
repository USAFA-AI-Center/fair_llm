"""A key-value final answer's body, read by the parser and the stream filter alike.

The taught body is one {"text": "..."} object, which is its text. Under the
lenient tool-input mode the key-value format has no terminator for any
other body than the end of the response, and the mandatory rules say the
response ends right after the Action block. So such a body is every line
after tool_input: through the end of the response: a lead-in line, a list
under it, blank lines, and any closing prose all belong to the answer. The
parser commits that text and the stream filter passes exactly the same text
through, whatever the chunking, for SimpleReActPlanner (unanchored) and for
ReActPlanner's key-value fallback (anchored). Under the strict mode only the
object is read, and anything after it is refused.
"""

from __future__ import annotations

import json

import pytest

from fairlib.core.errors import PlannerParseError
from fairlib.core.message import FinalAnswer
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from fairlib.modules.planning.streaming import KVFinalAnswerStreamFilter

HEAD = "Thought: I have what I need.\nAction:\ntool_name: final_answer\n"

# (id, completion, the answer SimpleReActPlanner commits)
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
        HEAD + "tool_input: Done.\nObservation: the check passed.\n",
        "Done.\nObservation: the check passed.",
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


def _stream(text: str, chunks: list[str], *, anchored: bool) -> str:
    stream_filter = KVFinalAnswerStreamFilter(anchored=anchored)
    parts = [stream_filter.feed(chunk) for chunk in chunks]
    parts.append(stream_filter.finish())
    return "".join(parts)


def _chunkings(text: str) -> list[list[str]]:
    """The whole text, one character at a time, and every two-piece split."""
    ways = [[text], list(text)]
    ways.extend([text[:cut], text[cut:]] for cut in range(1, len(text)))
    return ways


def _simple_parse(text: str) -> FinalAnswer:
    step = SimpleReActPlanner(llm=None, tool_registry=ToolRegistry())._parse_response(
        text
    )
    assert isinstance(step, FinalAnswer)
    return step


def _react_parse(text: str) -> FinalAnswer:
    step = ReActPlanner(llm=None, tool_registry=ToolRegistry())._parse_response(text)
    assert isinstance(step, FinalAnswer)
    return step


@pytest.mark.parametrize(
    ("text", "answer"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_simple_react_parser_keeps_the_whole_body(text, answer):
    assert _simple_parse(text).text == answer


@pytest.mark.parametrize(
    ("text", "answer"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_unanchored_stream_matches_the_simple_react_parser(text, answer):
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=False) == answer, chunks


@pytest.mark.parametrize("text", [c[1] for c in CASES], ids=[c[0] for c in CASES])
def test_anchored_stream_matches_the_react_kv_fallback(text):
    committed = _react_parse(text).text
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=True) == committed, chunks


@pytest.mark.parametrize(
    "text",
    [c[1] for c in CASES if c[0] != "trailing_whitespace_and_blank_lines"],
    ids=[c[0] for c in CASES if c[0] != "trailing_whitespace_and_blank_lines"],
)
def test_both_planners_commit_the_same_body(text):
    # The two planners differ only in whitespace at the body's edges (the
    # anchored fallback keeps a leading indent and trailing spaces).
    assert _react_parse(text).text == _simple_parse(text).text


def test_a_json_shaped_final_answer_streams_nothing_and_both_parsers_return_it():
    text = json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": "Line one\nLine two"},
        }
    )
    assert _simple_parse(text).text == "Line one\nLine two"
    assert _react_parse(text).text == "Line one\nLine two"
    for anchored in (False, True):
        assert _stream(text, [text], anchored=anchored) == ""


def test_a_prose_preamble_does_not_change_the_unanchored_body():
    text = "Here is my answer.\n" + CASES[1][1]
    assert _simple_parse(text).text == CASES[1][2]
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=False) == CASES[1][2], chunks


ONE_LINE_HEAD = "Thought: done\nAction: tool_name: final_answer tool_input:"


def _one_line_variants() -> list[tuple[str, str]]:
    """Every CASES body behind the one-line Action head, with and without a final newline."""
    variants = []
    for case_id, text, _ in CASES:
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
def test_one_line_action_head_streams_what_each_parser_commits(text):
    simple = _simple_parse(text).text
    anchored = _react_parse(text).text
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=False) == simple, chunks
        assert _stream(text, chunks, anchored=True) == anchored, chunks


@pytest.mark.parametrize("body", [" \t\n", "\t\n", "   ", "\n\n"])
def test_a_whitespace_only_body_commits_what_both_streams_send(body):
    text = HEAD + "tool_input:" + body
    assert _react_parse(text).text == ""
    assert _simple_parse(text).text == ""
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=False) == ""
        assert _stream(text, chunks, anchored=True) == ""


# Under the strict tool-input mode the body is one {"text": "..."} object.

_STRICT_READ = {"text_object_is_its_text", "text_object_across_lines"}


@pytest.mark.parametrize(
    ("case_id", "text", "answer"), CASES, ids=[c[0] for c in CASES]
)
def test_strict_reads_only_the_text_object(case_id, text, answer):
    planner = SimpleReActPlanner(llm=None, tool_registry=ToolRegistry())
    if case_id in _STRICT_READ:
        assert planner._parse_strict(text).text == answer
        return
    with pytest.raises(PlannerParseError):
        planner._parse_strict(text)


@pytest.mark.parametrize("parse", [_simple_parse, _react_parse])
def test_a_text_object_followed_by_more_text_is_refused_and_streams_its_text(parse):
    text = HEAD + 'tool_input: {"text": "Paris."}\nIt is the capital.\n'
    with pytest.raises(PlannerParseError):
        parse(text)
    for chunks in _chunkings(text):
        assert _stream(text, chunks, anchored=False) == "Paris.", chunks
        assert _stream(text, chunks, anchored=True) == "Paris.", chunks
