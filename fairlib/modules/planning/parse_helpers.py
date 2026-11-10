# <NOT_REVIEWED>
# fairlib/modules/planning/parse_helpers.py
"""Helpers the planner and its stream filters share."""

from __future__ import annotations

from fairlib.core.message import FINAL_ANSWER_TOOL


def names_final_answer(tool_name: str | None) -> bool:
    """Whether a tool name a reply wrote is the final_answer action.

    The match is exact: case and every character count, and None (no name
    read yet) is not the final answer. The planner's readers and the
    final-answer stream filters both decide with this one predicate, so a
    stream shows answer text only for a name the parse reads as the final
    answer.
    """
    return tool_name == FINAL_ANSWER_TOOL
