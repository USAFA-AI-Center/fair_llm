"""Linear Thought/Action/tool_name/tool_input matching for SimpleReAct."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from fairlib.core.limits import limit
from fairlib.modules.planning.kv_repair import starts_with_field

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
    text: str, label: str, start: int = 0, *, lower: Optional[str] = None
) -> int:
    """Find label at start-of-line with optional indent, case-insensitive.

    Only whitespace may sit between the previous newline and the label,
    which accepts indented Action blocks and rejects JSON lines where a
    quote precedes the key name. lower, when given, is text.lower(): a
    caller that searches the same text many times passes it, so the text
    is lowercased once and each search costs only the distance it covers.
    The other finders take lower the same way.
    """
    if lower is None:
        lower = text.lower()
    needle = label.lower()
    pos = start
    while True:
        idx = lower.find(needle, pos)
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
        lower = text.lower()
    needle = label.lower()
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
        lower = text.lower()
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
    *,
    anchored: bool = False,
) -> Optional[Tuple[str, int, int, int, int]]:
    """Locate Thought/Action/tool_name/tool_input offsets in KV text.

    Returns (text, after_thought, action_at, after_tool_name, tool_input_at)
    after optional role-prefix strip, or None when the shape is absent.
    """
    if not isinstance(response_text, str):
        return None
    if not _within_kv_cap(response_text):
        return None

    text = response_text
    if anchored:
        text = strip_chat_role_prefix(response_text).lstrip()
        if not text.lower().startswith("thought:"):
            return None

    offsets = _kv_label_offsets(text, thought_at=0 if anchored else None)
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
    knows (the anchored form) is taken as found. lower is text.lower() when
    the caller walks the same text more than once.
    """
    if lower is None:
        lower = text.lower()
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
    the next line-start Thought: after its tool_input: line; a turn missing
    a label runs to the end of the text, so the parser can say what is
    wrong with it. Text over the KV matching cap is not searched and comes
    back whole, and the parser declines it under the same bound.
    """
    if not _within_kv_cap(text):
        return [text]
    # Lowercased once for the whole walk, so each turn costs only its own
    # search distance and many turns stay linear in the text's length.
    lower = text.lower()
    blocks: List[str] = []
    start = _find_line_label(text, "Thought:", lower=lower)
    while start >= 0:
        offsets = _kv_label_offsets(text, thought_at=start, lower=lower)
        line_end = text.find("\n", offsets[3]) if min(offsets) >= 0 else -1
        if line_end < 0:
            blocks.append(text[start:])
            break
        following = _find_line_label(text, "Thought:", line_end, lower=lower)
        blocks.append(text[start:] if following < 0 else text[start:following])
        start = following
    return blocks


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
    """Return all text after tool_input: through the end of the response.

    This is a final answer's body. The format ends tool_input only at the
    end of the response (the mandatory rules end the response right after
    the Action block), so every line after tool_input: belongs to the
    answer: a lead-in line, a list under it, blank lines, closing prose.
    One space after the label and one newline before a body that starts on
    the next line are dropped, and trailing newlines are removed; each
    planner applies its own whitespace rule to the rest.
    KVFinalAnswerStreamFilter streams the same text.
    """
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


def extend_tool_input(
    first_line: str, remainder: str, field_names: frozenset[str]
) -> str:
    """Extend a tool call's first tool_input line with the lines that belong to it.

    first_line is the tool_input text the matcher kept (its first line);
    remainder is all text after tool_input:, from
    simple_react_kv_tool_input_remainder. Three cases:

    A first line opening a JSON object that does not close on that line
    extends to the whole object, read from remainder; text after the
    object is dropped.

    A first line beginning with a field name from field_names and = or :
    extends over the following lines that begin with a field name and a
    sign, begin with whitespace, or are blank, up to the first line at
    column 0 that is none of those; trailing blank lines are dropped.

    Any other first line is returned unchanged. A final answer is not
    extended here: its body is simple_react_kv_tool_input_remainder.
    """
    stripped = first_line.strip()
    if stripped.startswith("{"):
        try:
            json.loads(stripped, strict=False)
        except json.JSONDecodeError:
            source = remainder.lstrip()
            try:
                _, end = json.JSONDecoder(strict=False).raw_decode(source)
            except json.JSONDecodeError:
                return first_line
            return source[:end]
        return first_line
    if not starts_with_field(stripped, field_names):
        return first_line
    lines = [stripped]
    for line in remainder.split("\n")[1:]:
        if (
            not line.strip()
            or line[0].isspace()
            or starts_with_field(line, field_names)
        ):
            lines.append(line.rstrip("\r"))
            continue
        break
    while len(lines) > 1 and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)
