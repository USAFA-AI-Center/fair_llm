"""Linear Thought/Action/tool_name/tool_input matching for SimpleReAct."""

from __future__ import annotations

import re
import string
from collections.abc import Collection
from dataclasses import dataclass
from typing import List, Optional, Tuple

from pydantic import BaseModel

from fairlib.core.errors import PlannerParseError
from fairlib.core.limits import limit
from fairlib.core.message import OBSERVATION_PREFIX
from fairlib.core.prompts.schema_render import (
    ToolInputShape,
    read_tool_input_text,
    render_schema_example,
    render_schema_hint,
)
from fairlib.core.tool_input_schema import FinalAnswerInput, input_schema_keys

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
        if not fold_label_case(text).startswith("thought:"):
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
    knows (the anchored form) is taken as found. lower is fold_label_case(text) when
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

# How a final answer is written in the key-value format, for a refusal that
# tells the model.
KV_FINAL_ANSWER_FORMAT = (
    "a final answer is an Action of its own, with tool_name: final_answer "
    f"and tool_input: {render_schema_example(FinalAnswerInput)}"
)


def writes_foreign_final_answer(response_text: str) -> bool:
    """Whether a line of the response begins with Final Answer: (after whitespace, in any case).

    Other ReAct formats write a final answer under that label; fairlib's
    planners do not, so a planner that cannot read a response names the
    label and states its own final-answer format. A response over the KV
    matching cap is not searched.
    """
    if not isinstance(response_text, str) or not _within_kv_cap(response_text):
        return False
    return _find_line_label(response_text, FOREIGN_FINAL_ANSWER_LABEL) >= 0


def foreign_final_answer_refusal(own_format: str) -> str:
    """The sentence a parse error opens with when the response answers under Final Answer:.

    own_format is the planner's own final-answer format, stated as a clause.
    """
    return (
        "The response gives its final answer under a 'Final Answer:' line, "
        f"which is not this planner's format; {own_format}."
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
    """A key-value Action block found in a response, and the readers of its tool_input.

    thought and tool_name are the matched lines' text. tool_input is read
    by tool_input_value for a tool call and tool_input_remainder for a
    final answer, so no caller decides where it ends.
    """

    thought: str
    tool_name: str
    # The response, the text the labels were found in (the anchored form
    # drops a chat role prefix), and where tool_input: starts in it.
    response_text: str
    text: str
    tool_input_at: int

    def tool_input_remainder(self) -> str:
        """All text after tool_input: through the end of the response.

        This is a final answer's body. The format ends tool_input only at
        the end of the response (the mandatory rules end the response right
        after the Action block), so every line after tool_input: belongs to
        the answer: a lead-in line, a list under it, blank lines, closing
        prose. One space after the label and one newline before a body that
        starts on the next line are dropped, and trailing newlines are
        removed; each planner applies its own whitespace rule to the rest.
        KVFinalAnswerStreamFilter streams the same text.
        """
        rest = self.text[self.tool_input_at + len("tool_input:") :]
        if rest.startswith(" "):
            rest = rest[1:]
        if rest.startswith("\n"):
            rest = rest[1:]
        return rest.rstrip("\n")

    def tool_input_value(self, schema: Optional[type[BaseModel]]) -> str:
        """The tool_input this tool call carries, read against the tool's schema.

        The format ends tool_input at the end of the response, so the value
        is the text after tool_input: through the end, read by these rules:

        It starts on the label's line when there is text after the label,
        else on exactly the next line. Only whitespace after the label is
        the empty value; a blank next line with more text after it is
        refused, since the value's start is then a guess.

        The indentation of the label's own line is removed from each
        following line that starts with it, and lines indented less are
        left alone, so an indented Action block reads as one written at
        column 0. A value that starts on the next line also has that line's
        own indentation removed from the lines after it, so a field block
        nested under its label reads as one at the label's column; the field
        reader measures a value's continuation against its key's line.

        A value line that begins with a format label (Thought:, Action:,
        tool_name:, tool_input:, Observation: or Final Answer:, in any case)
        is refused: the response must end after tool_input, and such a line
        is the model going on with a turn of its own (a Final Answer: line
        is an answer written in another format). A label that is one of the
        tool's declared field names is a field line.

        The value is then classified against schema (read_tool_input_text;
        None for a tool that is not registered) and sent whole: JSON-shaped
        text and a field rendering go to the executor and the field reader
        to decide on, and free text on one line is the value. Free text on
        several lines is refused: the key-value format cannot say where
        plain text ends, so the model is told to send one JSON object, with
        the tool's schema hint when the tool is registered. A final answer
        is not read here: its body is tool_input_remainder.

        Raises:
            PlannerParseError: when the value starts after a blank line, a
                value line is a format label, or the value is plain text on
                several lines. The response rides on raw_output.
        """
        label_line_start = self.text.rfind("\n", 0, self.tool_input_at) + 1
        label_line = self.text[label_line_start : self.tool_input_at]
        indent = _indent_of(label_line)
        first, newline, following = self.text[
            self.tool_input_at + len("tool_input:") :
        ].partition("\n")
        lines = following.split("\n") if newline else []
        lines = _without_indent(lines, indent)
        if first.strip():
            value_lines = [first.lstrip(), *lines]
        elif not any(line.strip() for line in lines):
            return ""
        elif not lines[0].strip():
            raise PlannerParseError(
                "tool_input's value must start on its line or the next; it starts "
                "after a blank line.",
                raw_output=self.response_text,
            )
        else:
            value_lines = _without_indent(lines, _indent_of(lines[0]))
        names = () if schema is None else input_schema_keys(schema)
        for line in value_lines:
            label = kv_scaffolding_label(line, names)
            if label is not None:
                message = (
                    f"The response goes on after tool_input with a '{label}' line; "
                    "the response must end right after the tool_input value."
                )
                if label == FOREIGN_FINAL_ANSWER_LABEL:
                    message += (
                        " 'Final Answer:' is not this format's label; "
                        f"{KV_FINAL_ANSWER_FORMAT}."
                    )
                raise PlannerParseError(message, raw_output=self.response_text)
        value = "\n".join(value_lines).strip()
        if "\n" in value and (
            read_tool_input_text(value, schema).shape is ToolInputShape.FREE_TEXT
        ):
            message = (
                "tool_input is plain text on several lines, and the key-value "
                "format cannot say where plain text ends; send the input as one "
                "JSON object instead."
            )
            if schema is not None:
                message += f" The tool's fields:\n{render_schema_hint(schema)}"
            raise PlannerParseError(message, raw_output=self.response_text)
        return value


def match_simple_react_kv(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[SimpleReactKVMatch]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns the match when the SimpleReAct wire format is present, else
    None. Thought: and Action: must begin a line; tool_name: may follow
    Action: across whitespace; tool_input: follows the tool name on the
    same or the next line. When anchored is True, a leading chat role
    prefix is stripped and the remaining text must start with Thought:, so
    mid-prose format descriptions cannot dispatch tools.
    """
    located = _locate_kv_fields(response_text, anchored=anchored)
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


def simple_react_kv_tool_input_remainder(
    response_text: str,
    *,
    anchored: bool = False,
) -> Optional[str]:
    """A final answer's body (SimpleReactKVMatch.tool_input_remainder), or None without the KV shape."""
    match = match_simple_react_kv(response_text, anchored=anchored)
    return None if match is None else match.tool_input_remainder()


def _indent_of(line: str) -> str:
    """The spaces and tabs that open line."""
    return line[: len(line) - len(line.lstrip(" \t"))]


def _without_indent(lines: List[str], indent: str) -> List[str]:
    """lines with indent removed from each line that starts with it."""
    if not indent:
        return lines
    return [line[len(indent) :] if line.startswith(indent) else line for line in lines]
