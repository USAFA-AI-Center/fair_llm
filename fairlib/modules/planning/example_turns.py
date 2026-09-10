"""Split a worked example into the response turns it demonstrates.

A few-shot example is a transcript: a user request, the model's turns, and
the observations between them. Validation parses each model turn through
the planner's own parser, so these helpers find the turns and leave the
rest of the transcript alone.
"""

from __future__ import annotations

import json
import re
from typing import Iterator, List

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


def json_example_turns(text: str) -> List[str]:
    """The JSON objects in text that start a line, each one response turn.

    An object that starts a line, after optional indentation or an
    assistant label, is a turn. An object later on a line, such as an
    observation's payload, is not. A line that starts with an opening
    brace but does not decode is still returned, so the parser can say
    what is wrong with it rather than the turn being skipped.
    """
    decoder = json.JSONDecoder()
    turns: List[str] = []
    resume = 0
    for start in _line_content_starts(text):
        if start < resume or not text.startswith("{", start):
            continue
        try:
            _, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            line_end = text.find("\n", start)
            end = len(text) if line_end < 0 else line_end
        turns.append(text[start:end])
        resume = end
    return turns


__all__ = ["json_example_turns", "strip_assistant_labels"]
