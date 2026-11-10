# <NOT_REVIEWED>
# fairlib/modules/planning/key_value_reply.py
"""The key-value reply format: its labels, rules, linear reader, and stored turn.

A key-value reply writes the Thought:, Action:, tool_name: and tool_input:
lines (ReplyFormat.KEY_VALUE). This module holds those labels and the case
fold they are matched under, the tool names the format can write, the
format rules a key-value ReActPlanner merges into its prompt, the linear
label walk that reads a reply, the text of a stored turn and of a refusal,
and the composer of an Example call's text in this format, which
ReActPlanner passes to its catalog.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import List, Optional, Tuple

from fairlib.core.limits import exact_str, limit
from fairlib.core.message import OBSERVATION_OPEN
from fairlib.core.prompts import FormatInstruction

# The labels of a key-value reply, in the order a reply writes them.
KEY_VALUE_LABELS: Tuple[str, ...] = (
    "Thought:",
    "Action:",
    "tool_name:",
    "tool_input:",
)

# The labels are ASCII, so they are matched in any case by folding only the
# ASCII letters: the fold keeps every offset, where str.lower() can lengthen
# a character (U+0130 lowers to two code points) and move every offset after
# it.
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def fold_label_case(text: str) -> str:
    """text with its ASCII letters lowercased, every other character kept, so offsets match text's."""
    return text.translate(_ASCII_FOLD)


def key_value_name_refusal(name: str) -> Optional[str]:
    """Why a key-value reply cannot write name as a tool name, or None when it can.

    A name holding a label in any ASCII letter case, also inside a word (as
    transaction:get holds action:), would be read as that label's line, so
    the reader could not read the name back whole.
    """
    folded = fold_label_case(exact_str(name))
    for label in KEY_VALUE_LABELS:
        if fold_label_case(label) in folded:
            return f"it holds the key-value reply label {label!r} in some letter case"
    return None


def label_end_after_whitespace(text: str, label: str) -> int:
    """The offset after label when text is only whitespace and then label (in any case), else -1."""
    start = len(text) - len(text.lstrip())
    end = start + len(label)
    if fold_label_case(text[start:end]) == fold_label_case(label):
        return end
    return -1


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


# The label other ReAct formats write a final answer under. It is not this
# format's: here a final answer is an Action whose tool_name is final_answer.
FOREIGN_FINAL_ANSWER_LABEL = "Final Answer:"

# The labels that structure a transcript: the response's own lines, the
# opening of the observation block the framework writes after a tool call,
# and the foreign Final Answer: line.
_OBSERVATION_LABEL = OBSERVATION_OPEN
_SCAFFOLDING_LABELS: Tuple[str, ...] = KEY_VALUE_LABELS + (
    _OBSERVATION_LABEL,
    FOREIGN_FINAL_ANSWER_LABEL,
)


def kv_scaffolding_label(line: str) -> Optional[str]:
    """The format label line begins with (after whitespace, in any case), or None.

    The labels are Thought:, Action:, tool_name:, tool_input:, the
    <observation opening of an observation block and the foreign Final
    Answer:.
    """
    lowered = fold_label_case(line.lstrip())
    for label in _SCAFFOLDING_LABELS:
        if lowered.startswith(fold_label_case(label)):
            return label
    return None


def missing_key_value_labels(response_text: str) -> Tuple[str, ...]:
    """Return the wire-format labels a response omits, in contract order.

    The labels are found by the same walk the matcher uses, so a response
    that drops one line reports exactly that line. A response with no
    label at all reports all four; a response the matcher accepts reports
    none. A response over the KV matching cap is not searched and reports
    none, the same bound under which the matcher declines it.
    """
    if not isinstance(response_text, str):
        return KEY_VALUE_LABELS
    if not _within_kv_cap(response_text):
        return ()
    offsets = _kv_label_offsets(response_text)
    return tuple(label for label, at in zip(KEY_VALUE_LABELS, offsets) if at < 0)


def key_value_blocks(text: str) -> List[str]:
    """Split text into the response turns a key-value transcript demonstrates.

    Each turn starts at a line that begins with Thought: and is read with
    the matcher's own walk, so its Action:, tool_name:, and tool_input:
    are found exactly as a live response's are, and a further Thought:
    line before the Action: stays inside the turn's thought. A turn ends at
    the next line-start Thought: or observation block opening after its
    tool_input: line, and the next turn starts at that Thought:; a turn
    missing a label runs to the end of the text, so the parser can say what
    is wrong with it. Text over the KV matching cap is not searched and comes back whole,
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
class KeyValueMatch:
    """A key-value Action block found in a response, and the reader of its tool_input.

    thought and tool_name are the matched lines' text. tool_input is
    everything after tool_input: through the end of the response
    (tool_input_remainder), so no caller decides where it ends.
    """

    thought: str
    tool_name: str
    # The text the labels were found in, and where tool_input: starts in it.
    text: str
    tool_input_at: int

    def tool_input_remainder(self) -> str:
        """All text after tool_input: through the end of the response.

        This is the tool_input's text, a final answer's included. The format
        ends tool_input only at the end of the response (the mandatory rules
        end the response right after the Action block), so every line after
        tool_input: belongs to it. One space after the label and one newline
        before a body that starts on the next line are dropped, and trailing
        newlines are removed; the planner applies its own whitespace rule to
        the rest. KVFinalAnswerStreamFilter streams only the decoded text of
        the {"text": "..."} object it opens with.
        """
        rest = self.text[self.tool_input_at + len("tool_input:") :]
        if rest.startswith(" "):
            rest = rest[1:]
        if rest.startswith("\n"):
            rest = rest[1:]
        return rest.rstrip("\n")


def match_key_value_reply(response_text: str) -> Optional[KeyValueMatch]:
    """Match Thought/Action/tool_name/tool_input KV lines via linear finds.

    Returns the match when the key-value reply format is present, else
    None. Thought: and Action: must begin a line; tool_name: may follow
    Action: across whitespace; tool_input: follows the tool name on the
    same or the next line.
    """
    located = _locate_kv_fields(response_text)
    if located is None:
        return None
    text, after_thought, action_at, after_tool_name, tool_input_at = located
    return KeyValueMatch(
        thought=text[after_thought:action_at].strip(),
        tool_name=text[after_tool_name:tool_input_at].strip(),
        text=text,
        tool_input_at=tool_input_at,
    )


def key_value_example_call(tool_name: str, input_text: str) -> str:
    """The text of a catalog entry's Example call in the key-value reply format.

    The tool_name: and tool_input: lines of an Action block; the catalog
    writes the label and indents them under it. The name is written as the
    reader reads it back, the text after tool_name: on its line, and
    input_text is the entry's tool_input text as given, never rendered
    again here.
    """
    return "tool_name: " + tool_name + "\ntool_input: " + input_text


def key_value_format_instructions() -> List[FormatInstruction]:
    """The key-value format rules a text-path call's prompt carries; the reader depends on them."""
    return [
        FormatInstruction(
            "On every turn, you MUST provide your reasoning in a 'Thought' and your action in an 'Action' block.\n"
            "Your response must use this exact key-value format:\n\n"
            "Thought: [Your analysis and step-by-step reasoning for what to do next.]\n"
            "Action:\n"
            "tool_name: [The name of the ONE tool to use, or 'final_answer']\n"
            "tool_input: [The tool_input of that tool's Example call, with your "
            "values; for a tool with no Example call, one JSON object of the keys "
            "you send it.]\n\n"
            "The Action block is the 'tool_name:' line, then the 'tool_input:' "
            "line. Never write the tool name and its input together on one line.\n\n"
            "==> IMPORTANT: Every Action block carries BOTH lines, 'tool_name:' "
            "and then 'tool_input:'. Your response MUST end immediately after "
            "that Action block.",
            name="response_format",
        )
    ]


def key_value_turn_text(thought: str, tool_name: str, input_text: str) -> str:
    """A stored turn in the key-value format: the Thought line, then the Action block."""
    return (
        f"Thought: {thought}\nAction:\ntool_name: {tool_name}\ntool_input: {input_text}"
    )


def key_value_thought_carries(thought: str) -> bool:
    """Whether a thought reparses unchanged from the key-value block.

    It does when it equals its strip and no line of it is read as a
    format label (a line opening with Action:, for one, would end the
    thought there and start an Action block of the model's own).
    """
    return thought == thought.strip() and all(
        kv_scaffolding_label(line) is None for line in thought.split("\n")
    )


def _quoted_list(labels: Tuple[str, ...]) -> str:
    """Join quoted labels as an English list, with a serial comma for three."""
    quoted = [f"'{label}'" for label in labels]
    if len(quoted) <= 2:
        return " and ".join(quoted)
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


# The whole key-value reply a refusal shows; each tool's Example call in the
# catalog shows its tool_input.
KEY_VALUE_REPLY_SHAPE = (
    "Thought: [your reasoning]\n"
    "Action:\n"
    "tool_name: [tool name]\n"
    "tool_input: [the tool_input of its Example call]"
)


def key_value_shape_error_text(
    planner_name: str, missing: Tuple[str, ...], reply_shape: str
) -> str:
    """The refusal of a reply that is not the key-value block, naming the lines a near-miss omitted.

    The agent's corrective retry message carries this text back to the
    model, so a response that omitted some lines is told which ones
    and does not re-read the whole contract. The refusal ends with
    reply_shape, the whole reply (KEY_VALUE_REPLY_SHAPE as the planner
    states it).
    """
    base = (
        f"{planner_name}: LLM response did not match the required "
        "key-value format. The planner contract requires 'Thought:', "
        "'Action:', 'tool_name:', and 'tool_input:' lines."
    )
    shape = f" The reply is this block, and nothing after it:\n{reply_shape}"
    if not missing or len(missing) == len(KEY_VALUE_LABELS):
        return base + shape
    present = [label for label in KEY_VALUE_LABELS if label not in missing]
    return (
        f"{base} The response omitted the "
        + _quoted_list(missing)
        + " line"
        + ("s" if len(missing) > 1 else "")
        + " (present: "
        + ", ".join(f"'{label}'" for label in present)
        + ")."
        + shape
    )
