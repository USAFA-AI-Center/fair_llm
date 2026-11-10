# <NOT_REVIEWED>
# fairlib/modules/planning/example_turns.py
"""Split a worked example into the response turns it demonstrates.

A few-shot example is a transcript: a user request, the model's turns, and
the observations between them. Validation parses each model turn through
the planner's own parser, so these helpers find the turns and leave the
rest of the transcript alone.
"""

from __future__ import annotations

import json
import re
from typing import Iterator, List, Tuple

from fairlib.core.message import OBSERVATION_OPEN

# An assistant role label at the start of a line, as transcripts write it.
_ASSISTANT_LABEL = re.compile(r"[ \t]*(?:assistant|ai)[ \t]*:[ \t]*", re.IGNORECASE)


def _line_content_starts(text: str) -> Iterator[int]:
    """Yield where each line's content begins, past indentation and a role label."""
    offset = 0
    for line in text.splitlines(keepends=True):
        label = _ASSISTANT_LABEL.match(text, offset)
        if label is not None:
            yield label.end()
        else:
            yield offset + len(line) - len(line.lstrip(" \t"))
        offset += len(line)


def strip_assistant_labels(text: str) -> str:
    """Drop an assistant role label from the start of every line."""
    return "".join(
        _ASSISTANT_LABEL.sub("", line, count=1)
        if _ASSISTANT_LABEL.match(line)
        else line
        for line in text.splitlines(keepends=True)
    )


# The closing tag that ends an observation block's lines: the opening with
# a slash after its angle bracket.
_OBSERVATION_CLOSE = "</" + OBSERVATION_OPEN[1:]

# The characters that matter while scanning an object, and inside a string.
_OBJECT_TOKENS = re.compile(r'[{}"]')
_STRING_TOKENS = re.compile(r'["\\\n]')


def _object_extent(text: str, start: int) -> Tuple[int, bool]:
    """Where the brace-balanced object opening at start ends, and whether it closed.

    Braces inside strings do not count, and an escaped character inside a
    string is skipped. JSON strings cannot hold a raw newline, so an
    unterminated string stops the scan at its line. An object whose braces
    never balance runs to the end of the text. Each character is visited
    once, which keeps splitting linear however the example is shaped.
    """
    depth = 0
    position = start
    while True:
        token = _OBJECT_TOKENS.search(text, position)
        if token is None:
            return len(text), False
        position = token.end()
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0:
                return position, True
        else:
            while True:
                inner = _STRING_TOKENS.search(text, position)
                if inner is None:
                    return len(text), False
                position = inner.end()
                if inner.group() == "\\":
                    position += 1
                    continue
                if inner.group() == "\n":
                    return inner.start(), False
                break


def json_example_turns(text: str) -> List[str]:
    """The JSON objects in text that start a line, each one response turn.

    An object that starts a line, after optional indentation or an
    assistant label, is a turn. An object later on a line is not, and
    neither is any line of an observation block, from a line that opens
    with <observation (in any case) through the line that holds its
    </observation close, or to the end of the text when it never closes:
    an observation's payload is the tool's text, not a turn. A candidate
    whose object closes and decodes is returned whole; any other candidate is returned as its first
    line, so the parser can say what is wrong with it rather than the turn
    being skipped. Scanning resumes where the candidate's scan ended, and
    only a closed candidate's own text is decoded, so the split takes time
    linear in the length of the example.
    """
    turns: List[str] = []
    resume = 0
    inside_observation = False
    for start in _line_content_starts(text):
        if start < resume:
            continue
        if not inside_observation:
            opening = text[start : start + len(OBSERVATION_OPEN)]
            inside_observation = opening.lower() == OBSERVATION_OPEN
        if inside_observation:
            line_end = text.find("\n", start)
            line = text[start:] if line_end < 0 else text[start:line_end]
            inside_observation = _OBSERVATION_CLOSE not in line
            continue
        if not text.startswith("{", start):
            continue
        end, closed = _object_extent(text, start)
        if closed:
            try:
                json.loads(text[start:end])
            except (ValueError, RecursionError):
                closed = False
        if closed:
            turns.append(text[start:end])
        else:
            line_end = text.find("\n", start)
            turns.append(text[start:] if line_end < 0 else text[start:line_end])
        resume = end
    return turns


__all__ = ["json_example_turns", "strip_assistant_labels"]
