"""Linear Thought/Action/tool_name/tool_input matching for SimpleReAct."""

from __future__ import annotations

import re
from typing import Optional, Tuple

# Bound KV matching so repeated Thought: tokens cannot stall the event loop.
_SIMPLE_REACT_KV_MAX_CHARS = 65536

_CHAT_ROLE_PREFIX_RE = re.compile(r"(?is)^(?:\s|assistant|user|system|tool|:|\*)+\n+")


def strip_chat_role_prefix(text: str) -> str:
    """Drop leading chat role labels some local adapters echo into content.

    Ollama completions frequently start with a bare assistant line before
    the planner JSON object. Only prefixes made of role tokens / whitespace
    are removed so mid-response prose is left alone.
    """
    stripped = text.lstrip()
    match = _CHAT_ROLE_PREFIX_RE.match(stripped)
    if match is None:
        return text
    return stripped[match.end() :]


def _find_line_label(text: str, label: str, start: int = 0) -> int:
    """Find label at start-of-line with optional indent, case-insensitive.

    The span from the previous newline (or text start) to the label may
    contain only whitespace. That accepts indented Action blocks while
    rejecting JSON lines such as '    \"thought\": ...' where a quote sits
    between indent and the key name.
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

    Accepts a new line (optional indent) or the same-line form
    'tool_name: NAME tool_input: ...'. Rejects mid-line embeddings that are
    not the same-line clause (e.g. prose after a newline).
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


def match_simple_react_kv(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[Tuple[str, str, str]]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns (thought, tool_name, tool_input) strings when the SimpleReAct
    wire format is present; None when it is not or response_text is not a
    string.

    Thought: and Action: must begin a line (optional indent). tool_name:
    may follow Action: across whitespace (including same-line). tool_input:
    follows the tool name on the next line or the same line. When anchored
    is True, a leading chat role prefix is stripped and the remaining text
    must start with Thought: so mid-prose format descriptions cannot
    dispatch tools.
    """
    if not isinstance(response_text, str):
        return None
    if len(response_text) > _SIMPLE_REACT_KV_MAX_CHARS:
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
    thought_text = text[after_thought:action_at].strip()

    after_action = action_at + len("Action:")
    tool_name_at = _find_label_after_ws(text, "tool_name:", after_action)
    if tool_name_at < 0:
        return None
    after_tool_name = tool_name_at + len("tool_name:")
    tool_input_at = _find_tool_input_label(text, after_tool_name)
    if tool_input_at < 0:
        return None
    tool_name = text[after_tool_name:tool_input_at].strip()
    after_tool_input = tool_input_at + len("tool_input:")
    rest = text[after_tool_input:]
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
    if not isinstance(response_text, str):
        return None
    if len(response_text) > _SIMPLE_REACT_KV_MAX_CHARS:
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
    rest = text[tool_input_at + len("tool_input:") :]
    if rest.startswith(" "):
        rest = rest[1:]
    if rest.startswith("\n"):
        rest = rest[1:]
    return rest.rstrip("\n")
