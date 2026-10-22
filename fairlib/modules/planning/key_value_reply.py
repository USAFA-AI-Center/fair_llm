# <NOT_REVIEWED>
"""Linear Thought/Action/tool_name/tool_input matching for SimpleReAct."""

from __future__ import annotations

import re
import string
from collections.abc import Collection
from dataclasses import dataclass
from typing import List, Optional, Tuple

from fairlib.core.limits import limit
from fairlib.core.message import OBSERVATION_PREFIX

_CHAT_ROLE_PREFIX_RE = re.compile(r"(?is)^(?:\s|assistant|user|system|tool|:|\*)+\n+")

# The labels are ASCII, so they are matched in any case by folding only the
# ASCII letters: the fold keeps every offset, where str.lower() can lengthen
# a character (U+0130 lowers to two code points) and move every offset after
# it.
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def fold_label_case(text: str) -> str:
    """text with its ASCII letters lowercased, every other character kept, so offsets match text's."""
    return text.translate(_ASCII_FOLD)


def label_end_after_whitespace(text: str, label: str) -> int:
    """The offset after label when text is only whitespace and then label (in any case), else -1."""
    start = len(text) - len(text.lstrip())
    end = start + len(label)
    if fold_label_case(text[start:end]) == fold_label_case(label):
        return end
    return -1


def strip_chat_role_prefix(text: str) -> str:
    """Drop leading chat role labels some local adapters echo into content.

    Only a prefix made of role tokens and whitespace is removed, so
    mid-response prose is left alone.
    """
    stripped = text.lstrip()
    match = _CHAT_ROLE_PREFIX_RE.match(stripped)
    if match is None:
        return text
    return stripped[match.end() :]


def _only_whitespace_to_line_start(text: str, idx: int) -> bool:
    """Whether only whitespace sits between the previous newline and idx.

    The scan walks back from idx and stops at the first newline or the
    first other character, so it never re-reads more than the whitespace
    in front of one candidate.
    """
    position = idx - 1
    while position >= 0:
        char = text[position]
        if char == "\n":
            return True
        if not char.isspace():
            return False
        position -= 1
    return True


def _find_line_label(
    text: str,
    label: str,
    start: int = 0,
    *,
    lower: Optional[str] = None,
    end: Optional[int] = None,
) -> int:
    """Find label at start-of-line with optional indent, case-insensitive.

    Only whitespace may sit between the previous newline and the label,
    which accepts indented Action blocks and rejects JSON lines where a
    quote precedes the key name. lower, when given, is fold_label_case(text): a
    caller that searches the same text many times passes it, so the text
    is folded once and each search costs only the distance it covers.
    The other finders take lower the same way. end, when given, bounds the
    search to text[:end].
    """
    if lower is None:
        lower = fold_label_case(text)
    needle = fold_label_case(label)
    stop = len(lower) if end is None else end
    pos = start
    while True:
        idx = lower.find(needle, pos, stop)
        if idx < 0:
            return -1
        if _only_whitespace_to_line_start(text, idx):
            return idx
        pos = idx + 1


def _find_label_after_ws(
    text: str, label: str, start: int, *, lower: Optional[str] = None
) -> int:
    """Find label when only whitespace separates start from the label."""
    if lower is None:
        lower = fold_label_case(text)
    needle = fold_label_case(label)
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        back = idx - 1
        while back >= start and text[back].isspace():
            back -= 1
        if back < start:
            return idx
        pos = idx + 1


def _find_tool_input_label(
    text: str, start: int, *, lower: Optional[str] = None
) -> int:
    """Find tool_input: after a tool_name: value.

    Accepts a new line with optional indent or the same-line form
    'tool_name: NAME tool_input: ...'; other mid-line embeddings are
    rejected.
    """
    if lower is None:
        lower = fold_label_case(text)
    needle = "tool_input:"
    # A candidate before the first newline after start is on the same line.
    first_newline = text.find("\n", start)
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if _only_whitespace_to_line_start(text, idx):
            return idx
        if first_newline < 0 or first_newline >= idx:
            return idx
        pos = idx + 1


def _locate_kv_fields(
    response_text: str,
) -> Optional[Tuple[str, int, int, int, int]]:
    """Locate Thought/Action/tool_name/tool_input offsets in KV text.

    Returns (text, after_thought, action_at, after_tool_name, tool_input_at),
    or None when the shape is absent.
    """
    if not isinstance(response_text, str):
        return None
    if not _within_kv_cap(response_text):
        return None

    text = response_text
    offsets = _kv_label_offsets(text)
    if min(offsets) < 0:
        return None
    thought_at, action_at, tool_name_at, tool_input_at = offsets
    after_thought = thought_at + len("Thought:")
    after_tool_name = tool_name_at + len("tool_name:")
    return text, after_thought, action_at, after_tool_name, tool_input_at


def _within_kv_cap(response_text: str) -> bool:
    """Whether the KV label walk may search this response at all.

    The opt-in cap bounds how much text any reader of the labels searches;
    every reader goes through this one check.
    """
    cap = limit("limits", "planner", "max_kv_response_chars")
    return not (cap > 0 and len(response_text) > cap)


def _kv_label_offsets(
    text: str, *, thought_at: Optional[int] = None, lower: Optional[str] = None
) -> Tuple[int, int, int, int]:
    """Offsets of the Thought:, Action:, tool_name:, and tool_input: labels.

    This is the one walk over the labels, shared by the matcher and the
    near-miss diagnosis. Each label is searched from where the previous
    one ended, with the matcher's rules: Thought: and Action: begin a
    line, tool_name: follows Action: across whitespace, and tool_input:
    follows the tool name. An absent label reads as -1 and leaves the
    cursor where it was; tool_name: then has no Action: to follow, so it
    is searched as a line label instead. A thought_at the caller already
    knows is taken as found. lower is fold_label_case(text) when
    the caller walks the same text more than once.
    """
    if lower is None:
        lower = fold_label_case(text)
    if thought_at is None:
        thought_at = _find_line_label(text, "Thought:", lower=lower)
    cursor = 0 if thought_at < 0 else thought_at + len("Thought:")
    action_at = _find_line_label(text, "Action:", cursor, lower=lower)
    if action_at >= 0:
        cursor = action_at + len("Action:")
        tool_name_at = _find_label_after_ws(text, "tool_name:", cursor, lower=lower)
    else:
        tool_name_at = _find_line_label(text, "tool_name:", cursor, lower=lower)
    if tool_name_at >= 0:
        cursor = tool_name_at + len("tool_name:")
    tool_input_at = _find_tool_input_label(text, cursor, lower=lower)
    return thought_at, action_at, tool_name_at, tool_input_at


SIMPLE_REACT_KV_LABELS: Tuple[str, ...] = (
    "Thought:",
    "Action:",
    "tool_name:",
    "tool_input:",
)

# The label other ReAct formats write a final answer under. It is not this
# format's: here a final answer is an Action whose tool_name is final_answer.
FOREIGN_FINAL_ANSWER_LABEL = "Final Answer:"

# The labels that structure a transcript: the response's own lines, the
# Observation: line the framework writes after a tool call, and the foreign
# Final Answer: line.
_OBSERVATION_LABEL = OBSERVATION_PREFIX.strip()
_SCAFFOLDING_LABELS: Tuple[str, ...] = SIMPLE_REACT_KV_LABELS + (
    _OBSERVATION_LABEL,
    FOREIGN_FINAL_ANSWER_LABEL,
)


def kv_scaffolding_label(line: str, field_names: Collection[str]) -> Optional[str]:
    """The format label line begins with (after whitespace, in any case), or None.

    The labels are Thought:, Action:, tool_name:, tool_input:,
    Observation: and the foreign Final Answer:. A label whose name, as the line writes it, is one of
    field_names is the tool's own field line, not scaffolding.
    """
    stripped = line.lstrip()
    lowered = fold_label_case(stripped)
    for label in _SCAFFOLDING_LABELS:
        if lowered.startswith(fold_label_case(label)):
            if stripped[: len(label) - 1] in field_names:
                return None
            return label
    return None


def missing_simple_react_kv_labels(response_text: str) -> Tuple[str, ...]:
    """Return the wire-format labels a response omits, in contract order.

    The labels are found by the same walk the matcher uses, so a response
    that drops one line reports exactly that line. A response with no
    label at all reports all four; a response the matcher accepts reports
    none. A response over the KV matching cap is not searched and reports
    none, the same bound under which the matcher declines it.
    """
    if not isinstance(response_text, str):
        return SIMPLE_REACT_KV_LABELS
    if not _within_kv_cap(response_text):
        return ()
    offsets = _kv_label_offsets(response_text)
    return tuple(label for label, at in zip(SIMPLE_REACT_KV_LABELS, offsets) if at < 0)


def simple_react_kv_blocks(text: str) -> List[str]:
    """Split text into the response turns a SimpleReAct transcript demonstrates.

    Each turn starts at a line that begins with Thought: and is read with
    the matcher's own walk, so its Action:, tool_name:, and tool_input:
    are found exactly as a live response's are, and a further Thought:
    line before the Action: stays inside the turn's thought. A turn ends at
    the next line-start Thought: or Observation: after its tool_input:
    line, and the next turn starts at that Thought:; a turn missing a label
    runs to the end of the text, so the parser can say what is wrong with
    it. Text over the KV matching cap is not searched and comes back whole,
    and the parser declines it under the same bound.
    """
    if not _within_kv_cap(text):
        return [text]
    # Lowercased once for the whole walk, so each turn costs only its own
    # search distance and many turns stay linear in the text's length.
    lower = fold_label_case(text)
    blocks: List[str] = []
    start = _find_line_label(text, "Thought:", lower=lower)
    while start >= 0:
        offsets = _kv_label_offsets(text, thought_at=start, lower=lower)
        line_end = text.find("\n", offsets[3]) if min(offsets) >= 0 else -1
        if line_end < 0:
            blocks.append(text[start:])
            break
        following = _find_line_label(text, "Thought:", line_end, lower=lower)
        # Searched only up to the next turn, so the walk stays linear.
        observation = _find_line_label(
            text,
            _OBSERVATION_LABEL,
            line_end,
            lower=lower,
            end=following if following >= 0 else None,
        )
        turn_end = observation if observation >= 0 else following
        blocks.append(text[start:] if turn_end < 0 else text[start:turn_end])
        start = following
    return blocks


@dataclass(frozen=True)
class SimpleReactKVMatch:
    """A key-value Action block found in a response, and the reader of its tool_input.

    thought and tool_name are the matched lines' text. tool_input is
    everything after tool_input: through the end of the response
    (tool_input_remainder), so no caller decides where it ends.
    """

    thought: str
    tool_name: str
    # The response, the text the labels were found in, and where
    # tool_input: starts in it.
    response_text: str
    text: str
    tool_input_at: int

    def tool_input_remainder(self) -> str:
        """All text after tool_input: through the end of the response.

        This is the tool_input's text, a final answer's included. The format
        ends tool_input only at the end of the response (the mandatory rules
        end the response right after the Action block), so every line after
        tool_input: belongs to it. One space after the label and one newline
        before a body that starts on the next line are dropped, and trailing
        newlines are removed; each planner applies its own whitespace rule to
        the rest. KVFinalAnswerStreamFilter streams only the decoded text of
        the {"text": "..."} object it opens with.
        """
        rest = self.text[self.tool_input_at + len("tool_input:") :]
        if rest.startswith(" "):
            rest = rest[1:]
        if rest.startswith("\n"):
            rest = rest[1:]
        return rest.rstrip("\n")


def match_simple_react_kv(response_text: str) -> Optional[SimpleReactKVMatch]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns the match when the SimpleReAct wire format is present, else
    None. Thought: and Action: must begin a line; tool_name: may follow
    Action: across whitespace; tool_input: follows the tool name on the
    same or the next line.
    """
    located = _locate_kv_fields(response_text)
    if located is None:
        return None
    text, after_thought, action_at, after_tool_name, tool_input_at = located
    return SimpleReactKVMatch(
        thought=text[after_thought:action_at].strip(),
        tool_name=text[after_tool_name:tool_input_at].strip(),
        response_text=response_text,
        text=text,
        tool_input_at=tool_input_at,
    )


def simple_react_kv_tool_input_remainder(response_text: str) -> Optional[str]:
    """The tool_input's text (SimpleReactKVMatch.tool_input_remainder), or None without the KV shape."""
    match = match_simple_react_kv(response_text)
    return None if match is None else match.tool_input_remainder()
