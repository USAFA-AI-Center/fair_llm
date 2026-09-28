# fairlib.modules.planning/streaming.py
"""Incremental final-answer filtering for the key-value planner format.

A raw planner stream carries the whole completion (Thought, Action,
tool_name, tool_input), but a chat surface should render only the
final-answer text. KVFinalAnswerStreamFilter consumes the deltas of one
SimpleReActPlanner stream and passes through exactly the answer text the
parser's primary key-value shape commits. For a ReActPlanner stream,
construct it with anchored=True so it matches the anchored form of
match_simple_react_kv: a leading chat role prefix is skipped and the
remaining text must start with Thought:. The format-neutral contract is
fairlib.core.interfaces.streaming.AbstractStreamFilter.

Scope: the KV shape only. A JSON-shaped final answer is invisible to this
filter and yields nothing, so a consumer whose run returned an answer but
whose filter emitted nothing falls back to the returned text.
VALIDATOR_REWRITE streams carry plain answer text and must not pass through
this filter at all; route streams by their StreamSource.

The matching mirrors the parser's binding rules so marker phrases in
un-anchored positions, the cheapest thing a prompt-injected document can
make a model echo, can neither arm the filter nor suppress a real answer.
Marker literals are the parser's own. The answer is the whole body after
tool_input: through the end of the stream, as the parser reads it
(simple_react_kv_tool_input_remainder), with the edge whitespace each
parser drops removed incrementally: unanchored streams drop all leading
and trailing whitespace, as SimpleReActPlanner strips the value; anchored
streams drop one space after the marker, one newline before a body on the
next line, and trailing newlines. A turn whose bound action names any other
tool yields nothing. A body that is exactly one JSON string literal is
committed as its decoded text (final_answer_text), so a body whose first
character is a double quote is withheld until it is known: once the literal
closes and other text follows, it streams as written; a literal that runs
to the end of the stream is passed through decoded at finish(). Held
partial lines, withheld whitespace runs and a withheld literal are capped;
past the cap the stream is treated as malformed and yields nothing more.
"""

import re
from enum import Enum, auto

from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.limits import limit
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.modules.planning.json_recovery import (
    json_string_literal_end,
    json_string_literal_text,
)
from fairlib.modules.planning.simple_react_kv import strip_chat_role_prefix

# Marker literals aligned with simple_react_kv.match_simple_react_kv:
# Thought:/Action: at line start (optional indent); tool_name/tool_input
# may follow across whitespace. Case-insensitive; no space before the colon.
_THOUGHT_RE = re.compile(r"^\s*thought:", re.IGNORECASE)
_ACTION_LINE_RE = re.compile(r"^\s*action:", re.IGNORECASE)
_TOOL_NAME_START_RE = re.compile(r"\s*tool_name:", re.IGNORECASE)
_TOOL_INPUT_START_RE = re.compile(r"\s*tool_input:", re.IGNORECASE)
_TOOL_INPUT_ANY_RE = re.compile(r"tool_input:", re.IGNORECASE)


def _over_hold(text: str) -> bool:
    """Whether held text exceeds limits.planner.max_stream_hold_chars.

    Applies to a partial line held while scanning for markers and to a
    withheld trailing-whitespace run; past the cap the stream is treated
    as malformed. 0 holds without limit.
    """
    cap = limit("limits", "planner", "max_stream_hold_chars")
    return cap > 0 and len(text) > cap


def _is_leading_role_line(line: str) -> bool:
    """True when line is only a chat-role prefix token or blank.

    Mirrors strip_chat_role_prefix on a single streamed line so anchored
    mode can skip an echoed role label before requiring Thought:.
    """
    if not line.strip():
        return True
    return strip_chat_role_prefix(line + "\n") == ""


class _FilterState(Enum):
    PRE_THOUGHT = auto()  # waiting for the Thought: anchor
    SCANNING = auto()  # anchored; waiting for a binding Action:
    ACTIONED = auto()  # saw Action:; tool_name must bind across whitespace
    NAME_PENDING = auto()  # tool_name: seen with no name text yet
    ARMED = auto()  # bound name is the sentinel; waiting for tool_input
    STREAMING = auto()  # inside the answer text (see _stream_answer)
    DONE = auto()  # answer complete or turn is not a KV final answer


class KVFinalAnswerStreamFilter(AbstractStreamFilter):
    """Passes through only the final-answer text of one KV planner stream.

    One instance serves exactly one stream: create it at stream start and
    call finish() at the end event. A used filter is inert.

    anchored=False matches SimpleReActPlanner's primary KV parse, which
    accepts Thought: after a prose preamble. anchored=True matches
    ReActPlanner's KV fallback: skip a leading chat-role prefix, then
    require Thought: at the start of the remaining text.
    """

    def __init__(self, *, anchored: bool = False) -> None:
        self._buffer = ""
        self._state = _FilterState.PRE_THOUGHT
        self._anchored = anchored
        self._role_prefix_done = not anchored
        self._prefix_space_ok = anchored
        self._prefix_newline_ok = anchored
        # The parser trims the body's edges; mirror that incrementally. The
        # leading edge is dropped, and a trailing run is withheld until later
        # text proves it interior.
        self._answer_started = False
        self._held_whitespace = ""
        # A body is withheld from its first character until it is known
        # whether it opens with a JSON string literal; _quoted holds a body
        # that does, until the literal is settled.
        self._opening_settled = False
        self._quoted: str | None = None

    def feed(self, delta: str) -> str:
        if self._state is _FilterState.DONE:
            return ""
        self._buffer += delta
        out: list[str] = []
        while self._state is not _FilterState.DONE:
            if self._state is _FilterState.STREAMING:
                self._stream_answer(out)
                break

            newline = self._buffer.find("\n")
            if newline == -1:
                # A partial line is held back, except in ARMED state where
                # the answer must start flowing before its newline arrives.
                if self._state is _FilterState.ARMED:
                    match = _TOOL_INPUT_START_RE.match(self._buffer)
                    if match:
                        self._buffer = self._buffer[match.end() :]
                        self._state = _FilterState.STREAMING
                        continue
                if _over_hold(self._buffer):
                    # Untrusted output with no newline is not a marker
                    # line; stop holding it (and any later text).
                    self._buffer = ""
                    self._state = _FilterState.DONE
                break

            line, self._buffer = self._buffer[:newline], self._buffer[newline + 1 :]
            self._consume_line(line, out, terminated=True)
        return "".join(out)

    def finish(self) -> str:
        """Flush the tail: resolve a held partial line at end-of-stream."""
        buffer, self._buffer = self._buffer, ""
        out: list[str] = []
        if self._state is _FilterState.STREAMING:
            if buffer:
                self._buffer = buffer
                self._stream_answer(out)
            self._flush_quoted(out)
        elif buffer and self._state is not _FilterState.DONE:
            # The stream ended on an unterminated line; the parser still
            # resolves it, so consume it as a final line.
            self._consume_line(buffer, out, terminated=False)
        self._state = _FilterState.DONE
        # A withheld trailing run is the body's trailing edge, which the
        # parser drops from the committed answer.
        self._held_whitespace = ""
        return "".join(out)

    # State machine internals.

    def _stream_answer(self, out: list[str]) -> None:
        """Emit body text from the buffer, trimming its edges as the parser does.

        The buffer holds raw text after the tool_input: marker. Unanchored:
        skip leading whitespace, and withhold a trailing whitespace run
        until later text proves it interior. Anchored: drop at most one
        leading space and then one leading newline, and withhold a trailing
        run of newlines the same way. finish() drops whatever is withheld.
        """
        if not self._answer_started:
            if not self._consume_leading_edge():
                return
            self._answer_started = True
        if not self._settle_opening():
            return
        combined = self._held_whitespace + self._buffer
        self._buffer = ""
        kept = combined.rstrip("\n") if self._anchored else combined.rstrip()
        self._held_whitespace = combined[len(kept) :]
        if _over_hold(self._held_whitespace):
            # A whitespace flood is not answer text; drop it and end the
            # stream.
            self._held_whitespace = ""
            self._state = _FilterState.DONE
        if kept:
            out.append(kept)

    def _settle_opening(self) -> bool:
        """Withhold a body that opens with a JSON string literal; True once it streams as written.

        The body's first non-whitespace character decides: anything but a
        double quote streams as written. A double quote starts a hold in
        _quoted, released as written once the literal closes and other
        text follows it, and otherwise flushed decoded by finish().
        Whitespace ahead of the first character is held with it.
        """
        if self._quoted is not None:
            self._quoted += self._buffer
            self._buffer = ""
        elif not self._opening_settled:
            if not self._buffer.strip():
                if _over_hold(self._buffer):
                    self._buffer = ""
                    self._state = _FilterState.DONE
                return False
            if not self._buffer.lstrip().startswith('"'):
                self._opening_settled = True
                return True
            self._quoted, self._buffer = self._buffer, ""
        else:
            return True
        body = self._quoted.lstrip()
        end = json_string_literal_end(body)
        if end is not None and body[end:].strip():
            # The literal closed and more text follows: not one literal.
            self._buffer, self._quoted = self._quoted, None
            self._opening_settled = True
            return True
        if _over_hold(self._quoted):
            self._quoted = None
            self._state = _FilterState.DONE
        return False

    def _flush_quoted(self, out: list[str]) -> None:
        """At end of stream, pass a withheld body through as the parser commits it."""
        if self._quoted is None:
            return
        held, self._quoted = self._quoted, None
        body = held.rstrip("\n") if self._anchored else held.rstrip()
        decoded = json_string_literal_text(body)
        text = body if decoded is None else decoded
        if text:
            out.append(text)

    def _consume_leading_edge(self) -> bool:
        """Drop the body's leading edge from the buffer; True once it is settled.

        Unanchored, the edge is all leading whitespace, settled at the
        first other character. Anchored, it is one optional space and then
        one optional newline, each settled once a character is there to
        decide it.
        """
        if not self._anchored:
            self._buffer = self._buffer.lstrip()
            return bool(self._buffer)
        if self._prefix_space_ok:
            if not self._buffer:
                return False
            if self._buffer.startswith(" "):
                self._buffer = self._buffer[1:]
            self._prefix_space_ok = False
        if self._prefix_newline_ok:
            if not self._buffer:
                return False
            if self._buffer.startswith("\n"):
                self._buffer = self._buffer[1:]
            self._prefix_newline_ok = False
        return True

    def _consume_line(self, line: str, out: list[str], *, terminated: bool) -> None:
        """Advance the state machine over one line.

        terminated says whether a newline ended the line in the stream; a
        body that starts on this line keeps that newline.
        """
        if self._state is _FilterState.PRE_THOUGHT:
            if not self._role_prefix_done:
                if _is_leading_role_line(line):
                    return
                self._role_prefix_done = True
            match = _THOUGHT_RE.match(line)
            if match is None:
                if self._anchored:
                    self._state = _FilterState.DONE
                return
            self._state = _FilterState.SCANNING
            # Action: must begin a later line, so one embedded in the
            # Thought text on this line does not bind.
            return
        if self._state is _FilterState.SCANNING:
            # Action: must sit at line start with optional indent, matching
            # simple_react_kv._find_line_label.
            line_match = _ACTION_LINE_RE.match(line)
            if line_match is not None:
                self._scan_for_action(line, out, terminated=terminated)
            return
        if self._state is _FilterState.ACTIONED:
            if not line.strip():
                return
            match = _TOOL_NAME_START_RE.match(line)
            if match is None:
                # Non-whitespace between Action: and tool_name: breaks the
                # binding; the parser backtracks to a later Action:.
                self._state = _FilterState.SCANNING
                self._consume_line(line, out, terminated=terminated)
                return
            self._bind_name_text(line[match.end() :], out, terminated=terminated)
            return
        if self._state is _FilterState.NAME_PENDING:
            if not line.strip():
                return
            self._bind_name_text(line, out, terminated=terminated)
            return
        if self._state is _FilterState.ARMED:
            if not line.strip():
                # Whitespace between the name and tool_input is allowed.
                return
            match = _TOOL_INPUT_START_RE.match(line)
            if match is not None:
                self._resolve_input_text(
                    line[match.end() :], out, terminated=terminated
                )
                return
            # A non-whitespace line here joins the captured name, so the
            # committed name is not the bare sentinel.
            self._state = _FilterState.DONE
            return

    def _scan_for_action(self, text: str, out: list[str], *, terminated: bool) -> None:
        """Bind one Action: at the start of text.

        A non-binding Action: does not hunt for a later Action: on the
        same line; the parser likewise refuses that shape.
        """
        match = _ACTION_LINE_RE.match(text)
        if match is None:
            return
        remainder = text[match.end() :]
        if not remainder.strip():
            self._state = _FilterState.ACTIONED
            return
        name_match = _TOOL_NAME_START_RE.match(remainder)
        if name_match is not None:
            self._bind_name_text(
                remainder[name_match.end() :], out, terminated=terminated
            )
            return
        self._state = _FilterState.SCANNING
        return

    def _bind_name_text(
        self, name_text: str, out: list[str], *, terminated: bool
    ) -> None:
        """Consume text following a bound tool_name: marker.

        The parser captures the name up to the first tool_input: literal
        and strips it, so the name may sit on the marker's line, a later
        line, or run straight into tool_input: with no separator.
        """
        input_match = _TOOL_INPUT_ANY_RE.search(name_text)
        if input_match is not None:
            name = name_text[: input_match.start()].strip().lower()
            if name == FINAL_ANSWER_TOOL:
                self._resolve_input_text(
                    name_text[input_match.end() :], out, terminated=terminated
                )
            else:
                self._state = _FilterState.DONE
            return
        name = name_text.strip().lower()
        if not name:
            self._state = _FilterState.NAME_PENDING
        elif name == FINAL_ANSWER_TOOL:
            self._state = _FilterState.ARMED
        else:
            # A bound tool-call turn: no user-facing text will follow.
            self._state = _FilterState.DONE

    def _resolve_input_text(
        self, input_text: str, out: list[str], *, terminated: bool
    ) -> None:
        """Start the body at the text following the bound tool_input: marker.

        The body runs from the marker through the end of the stream, so
        the rest of the marker's line, its newline when the stream carried
        one, and every later line flow into STREAMING, which trims the
        edges.
        """
        self._state = _FilterState.STREAMING
        self._buffer = input_text + ("\n" if terminated else "") + self._buffer
        self._stream_answer(out)
