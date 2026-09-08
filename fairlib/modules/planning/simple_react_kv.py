"""Linear Thought/Action/tool_name/tool_input matching for SimpleReAct."""

from __future__ import annotations

import re
from typing import Optional, Tuple

from fairlib.core.limits import limit

_CHAT_ROLE_PREFIX_RE = re.compile(r"(?is)^(?:\s|assistant|user|system|tool|:|\*)+\n+")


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


def _find_line_label(text: str, label: str, start: int = 0) -> int:
    """Find label at start-of-line with optional indent, case-insensitive.

    Only whitespace may sit between the previous newline and the label,
    which accepts indented Action blocks and rejects JSON lines where a
    quote precedes the key name.
    """
    lower = text.lower()
    needle = label.lower()
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip() == "":
            return idx
        pos = idx + 1


def _find_label_after_ws(text: str, label: str, start: int) -> int:
    """Find label when only whitespace separates start from the label."""
    lower = text.lower()
    needle = label.lower()
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        if text[start:idx].strip() == "":
            return idx
        pos = idx + 1


def _find_tool_input_label(text: str, start: int) -> int:
    """Find tool_input: after a tool_name: value.

    Accepts a new line with optional indent or the same-line form
    'tool_name: NAME tool_input: ...'; other mid-line embeddings are
    rejected.
    """
    lower = text.lower()
    needle = "tool_input:"
    pos = start
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return -1
        line_start = text.rfind("\n", 0, idx) + 1
        if text[line_start:idx].strip() == "":
            return idx
        if "\n" not in text[start:idx]:
            return idx
        pos = idx + 1


def _locate_kv_fields(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[Tuple[str, int, int, int, int]]:
    """Locate Thought/Action/tool_name/tool_input offsets in KV text.

    Returns (text, after_thought, action_at, after_tool_name, tool_input_at)
    after optional role-prefix strip, or None when the shape is absent.
    """
    if not isinstance(response_text, str):
        return None
    # Bound KV matching so repeated Thought: tokens cannot stall the event loop.
    cap = limit("limits", "planner", "max_kv_response_chars")
    if cap > 0 and len(response_text) > cap:
        return None

    text = response_text
    if anchored:
        text = strip_chat_role_prefix(response_text).lstrip()
        if not text.lower().startswith("thought:"):
            return None

    thought_at = 0 if anchored else _find_line_label(text, "Thought:")
    if thought_at < 0:
        return None
    after_thought = thought_at + len("Thought:")
    action_at = _find_line_label(text, "Action:", after_thought)
    if action_at < 0:
        return None
    after_action = action_at + len("Action:")
    tool_name_at = _find_label_after_ws(text, "tool_name:", after_action)
    if tool_name_at < 0:
        return None
    after_tool_name = tool_name_at + len("tool_name:")
    tool_input_at = _find_tool_input_label(text, after_tool_name)
    if tool_input_at < 0:
        return None
    return text, after_thought, action_at, after_tool_name, tool_input_at


SIMPLE_REACT_KV_LABELS: Tuple[str, ...] = (
    "Thought:",
    "Action:",
    "tool_name:",
    "tool_input:",
)


def missing_simple_react_kv_labels(response_text: str) -> Tuple[str, ...]:
    """Return the wire-format labels a response omits, in contract order.

    The labels are searched with the same rules the matcher applies
    (Thought: and Action: begin a line, tool_name: follows Action: across
    whitespace, tool_input: follows the tool name), each from where the
    previous one ended, or from where it would have been, so a response
    that drops one line reports exactly that line. A response with no
    label at all reports all four; a complete response reports none.
    """
    if not isinstance(response_text, str):
        return SIMPLE_REACT_KV_LABELS
    missing = []
    text = response_text
    thought_at = _find_line_label(text, "Thought:")
    cursor = 0
    if thought_at < 0:
        missing.append("Thought:")
    else:
        cursor = thought_at + len("Thought:")
    action_at = _find_line_label(text, "Action:", cursor)
    if action_at < 0:
        missing.append("Action:")
    else:
        cursor = action_at + len("Action:")
    tool_name_at = _find_label_after_ws(text, "tool_name:", cursor)
    if tool_name_at < 0:
        missing.append("tool_name:")
    else:
        cursor = tool_name_at + len("tool_name:")
    if _find_tool_input_label(text, cursor) < 0 and (
        tool_name_at >= 0 or _find_line_label(text, "tool_input:", cursor) < 0
    ):
        missing.append("tool_input:")
    return tuple(missing)


def match_simple_react_kv(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[Tuple[str, str, str]]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns (thought, tool_name, tool_input) strings when the SimpleReAct
    wire format is present, else None. Thought: and Action: must begin a
    line; tool_name: may follow Action: across whitespace; tool_input:
    follows the tool name on the same or the next line. When anchored is
    True, a leading chat role prefix is stripped and the remaining text
    must start with Thought:, so mid-prose format descriptions cannot
    dispatch tools.
    """
    located = _locate_kv_fields(response_text, anchored=anchored)
    if located is None:
        return None
    text, after_thought, action_at, after_tool_name, tool_input_at = located
    thought_text = text[after_thought:action_at].strip()
    tool_name = text[after_tool_name:tool_input_at].strip()
    rest = text[tool_input_at + len("tool_input:") :]
    if rest.startswith(" "):
        rest = rest[1:]
    newline = rest.find("\n")
    tool_input = rest if newline < 0 else rest[:newline]
    return thought_text, tool_name, tool_input.strip()


def simple_react_kv_tool_input_remainder(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[str]:
    """Return all text after tool_input: (for multi-line final_answer bodies)."""
    located = _locate_kv_fields(response_text, anchored=anchored)
    if located is None:
        return None
    text, _after_thought, _action_at, _after_tool_name, tool_input_at = located
    rest = text[tool_input_at + len("tool_input:") :]
    if rest.startswith(" "):
        rest = rest[1:]
    if rest.startswith("\n"):
        rest = rest[1:]
    return rest.rstrip("\n")
