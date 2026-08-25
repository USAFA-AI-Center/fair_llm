# fairlib.modules.planning/streaming.py
"""
Incremental final-answer filtering for the key-value planner format.

A raw planner stream carries the whole completion - Thought, Action,
tool_name, tool_input - but a chat surface should render only the
final-answer text. KVFinalAnswerStreamFilter consumes the deltas of one
SimpleReActPlanner stream (default, unanchored) and passes through exactly
the answer text the parser's PRIMARY key-value shape commits. For a
ReActPlanner stream, construct KVFinalAnswerStreamFilter(anchored=True) so
the filter matches match_simple_react_kv(anchored=True): a leading chat
role prefix is skipped, and the remaining text must start with Thought:.
Otherwise a chat surface can stream a phantom final answer the ReAct
parser rejects. It lives in the planning module because it encodes the KV
wire format the planner's parser owns; the format-neutral contract is
fairlib.core.interfaces.streaming.AbstractStreamFilter.

Scope: the KV shape only. The parser also accepts a secondary JSON
object shape (and the stored-turn format deliberately uses it for
multi-line answers); a JSON-shaped final answer is invisible to this
filter and yields nothing. A consumer should treat "the run returned an
answer but the filter emitted nothing" as fall back to the returned
text. Likewise, VALIDATOR_REWRITE streams carry plain answer text with
no KV scaffolding and must not be passed through this filter at all -
route streams by their StreamSource.

The matching mirrors the parser's binding regex, which is a security
property, not a convenience: the parser matches Thought: first, then the
first Action: after it that is followed (across only whitespace) by
tool_name:, then tool_input:, so marker phrases in un-anchored positions
- the cheapest thing a prompt-injected document can make a model echo -
can neither arm the filter nor suppress a real answer. Marker literals
are the parser's own (case-insensitive, no space before the colon), the
whitespace the parser's regex or strip() would remove is removed here
incrementally, a value separated from its marker by newlines binds the
way the regex's whitespace-crossing does, and for unanchored (SimpleReAct)
streams the answer stops at the first newline after it starts. For
anchored (ReAct) streams the answer is the full tool_input remainder
(multi-line bodies included), matching simple_react_kv_tool_input_remainder.
A turn whose bound action names any
other tool yields nothing: the filter concludes no user-facing text
will arrive rather than replaying hallucinated continuations. Held
partial lines and withheld whitespace runs are capped; a stream that
exceeds a cap is treated as malformed and yields nothing more.
"""

import re
from enum import Enum, auto

from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.limits import limit
from fairlib.core.message import FINAL_ANSWER_TOOL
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
    mode can skip an echoed assistant/user/system label before requiring
    Thought: at the start of the remaining text.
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

    One instance serves exactly one stream: create it on
    ModelStreamStartEvent (or before the run) and call finish() at the
    end event. Feeding a second stream into a used filter is a consumer
    bug; the DONE state makes it inert rather than wrong.

    anchored=False (default) matches SimpleReActPlanner's primary KV
    parse, which accepts Thought: after a prose preamble. anchored=True
    matches ReActPlanner's KV fallback: skip a leading chat-role prefix,
    then require Thought: at the start of the remaining text.
    """

    def __init__(self, *, anchored: bool = False) -> None:
        self._buffer = ""
        self._state = _FilterState.PRE_THOUGHT
        self._anchored = anchored
        self._role_prefix_done = not anchored
        self._prefix_space_ok = anchored
        self._prefix_newline_ok = anchored
        # The parser strips the resolved tool_input value at both ends;
        # mirror that incrementally. Whitespace before the answer is
        # skipped (crossing newlines, like the regex's marker-to-value
        # whitespace), and a trailing whitespace run is withheld until
        # later text proves it interior - at line or stream end it is
        # dropped, so the filtered stream never diverges from the
        # FinalAnswer text the parser commits.
        self._answer_started = False
        self._held_whitespace = ""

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
                # Partial line held back - except in ARMED state, where
                # the answer must start flowing before its newline ever
                # arrives (the answer line is usually the last line).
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
            self._consume_line(line, out)
        return "".join(out)

    def finish(self) -> str:
        """Flush the tail: resolve a held partial line at end-of-stream."""
        buffer, self._buffer = self._buffer, ""
        out: list[str] = []
        if self._state is _FilterState.STREAMING:
            if buffer:
                self._buffer = buffer
                self._stream_answer(out)
            if self._anchored and self._held_whitespace:
                # Remainder keeps trailing spaces; only trailing newlines drop.
                kept = self._held_whitespace.rstrip("\n")
                if kept:
                    out.append(kept)
                self._held_whitespace = ""
        elif buffer and self._state is not _FilterState.DONE:
            # The stream ended on an unterminated line; the parser's
            # regex still resolves it, so consume it as a final line.
            self._consume_line(buffer, out)
        self._state = _FilterState.DONE
        # Unanchored: a withheld trailing-whitespace run is dropped - the
        # parser strips it from the committed answer.
        return "".join(out)

    # ------------------------------------------------------------------
    # State machine internals
    # ------------------------------------------------------------------

    def _stream_answer(self, out: list[str]) -> None:
        """Emit answer text from the buffer.

        Unanchored (SimpleReAct): mirror the primary KV parse - skip
        leading whitespace, then pass through until the answer's first
        newline. Anchored (ReAct): mirror simple_react_kv_tool_input_remainder
        (drop at most one leading space and one leading newline, keep
        interior indent, rstrip only trailing newlines).
        """
        if self._anchored and (self._prefix_space_ok or self._prefix_newline_ok):
            if self._prefix_space_ok:
                if not self._buffer:
                    return
                if self._buffer.startswith(" "):
                    self._buffer = self._buffer[1:]
                self._prefix_space_ok = False
            if self._prefix_newline_ok:
                if not self._buffer:
                    return
                if self._buffer.startswith("\n"):
                    self._buffer = self._buffer[1:]
                self._prefix_newline_ok = False
            if not self._buffer:
                return
        if not self._answer_started:
            if self._anchored:
                self._answer_started = True
            else:
                stripped = self._buffer.lstrip()
                if not stripped:
                    self._buffer = ""
                    return
                self._buffer = stripped
                self._answer_started = True
        if self._anchored:
            combined = self._held_whitespace + self._buffer
            self._buffer = ""
            kept = combined.rstrip("\n")
            self._held_whitespace = combined[len(kept) :]
            if _over_hold(self._held_whitespace):
                self._held_whitespace = ""
                self._state = _FilterState.DONE
            if kept:
                out.append(kept)
            return
        newline = self._buffer.find("\n")
        if newline == -1:
            combined = self._held_whitespace + self._buffer
            kept = combined.rstrip()
            self._held_whitespace = combined[len(kept) :]
            self._buffer = ""
            if _over_hold(self._held_whitespace):
                # A whitespace flood is not answer text; drop it and end
                # the stream rather than holding it unbounded.
                self._held_whitespace = ""
                self._state = _FilterState.DONE
            if kept:
                out.append(kept)
            return
        combined = self._held_whitespace + self._buffer[:newline]
        self._held_whitespace = ""
        self._buffer = ""
        self._state = _FilterState.DONE
        kept = combined.rstrip()
        if kept:
            out.append(kept)

    def _consume_line(self, line: str, out: list[str]) -> None:
        """Advance the state machine over one complete line."""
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
            # Action: must begin a later line (optional indent), matching
            # parse_helpers._find_line_label - do not bind Action: embedded
            # in the Thought text on this same line.
            return
        if self._state is _FilterState.SCANNING:
            # New lines must present Action: at line start (optional indent),
            # matching parse_helpers._find_line_label.
            line_match = _ACTION_LINE_RE.match(line)
            if line_match is not None:
                self._scan_for_action(line, out)
            return
        if self._state is _FilterState.ACTIONED:
            if not line.strip():
                return
            match = _TOOL_NAME_START_RE.match(line)
            if match is None:
                # Non-whitespace between Action: and tool_name: breaks
                # this binding; the parser backtracks to a later Action:.
                self._state = _FilterState.SCANNING
                self._consume_line(line, out)
                return
            self._bind_name_text(line[match.end() :], out)
            return
        if self._state is _FilterState.NAME_PENDING:
            if not line.strip():
                return
            self._bind_name_text(line, out)
            return
        if self._state is _FilterState.ARMED:
            if not line.strip():
                # Whitespace between the name and tool_input is the
                # regex's \s* - allowed, keep waiting.
                return
            match = _TOOL_INPUT_START_RE.match(line)
            if match is not None:
                self._resolve_input_text(line[match.end() :], out)
                return
            # A non-whitespace line here joins the parser's captured
            # name, so the committed name is no longer the bare
            # sentinel: this turn is not a clean final answer.
            self._state = _FilterState.DONE
            return

    def _scan_for_action(self, text: str, out: list[str]) -> None:
        """Bind one Action: at the start of text.

        A non-binding Action: does not hunt for a later Action: on the same
        line: parse_helpers likewise refuses
        'Action: junk Action: tool_name: ...'.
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
            self._bind_name_text(remainder[name_match.end() :], out)
            return
        self._state = _FilterState.SCANNING
        return

    def _bind_name_text(self, name_text: str, out: list[str]) -> None:
        """Consume text following a bound tool_name: marker.

        The parser's name capture is non-greedy up to the first
        tool_input: literal and whitespace-stripped, so the name may sit
        on the marker's line, a later line, or run straight into
        tool_input: with no separator.
        """
        input_match = _TOOL_INPUT_ANY_RE.search(name_text)
        if input_match is not None:
            name = name_text[: input_match.start()].strip().lower()
            if name == FINAL_ANSWER_TOOL:
                self._resolve_input_text(name_text[input_match.end() :], out)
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
            # Going DONE avoids replaying hallucinated post-action text.
            self._state = _FilterState.DONE

    def _resolve_input_text(self, input_text: str, out: list[str]) -> None:
        """Consume text following the bound tool_input: marker.

        A non-blank remainder on the marker's line starts the answer. For
        unanchored streams that line is the whole answer (its newline already
        ended it). For anchored streams, continue in STREAMING so later lines
        join the body the way simple_react_kv_tool_input_remainder does. A
        blank remainder means the value follows across whitespace - enter
        STREAMING to skip it and pass the answer through as it arrives.
        """
        if input_text.strip():
            # Drop one leading space after the marker (KV "tool_input: value").
            body = input_text[1:] if input_text.startswith(" ") else input_text
            if self._anchored:
                self._answer_started = True
                self._prefix_space_ok = False
                self._prefix_newline_ok = False
                self._state = _FilterState.STREAMING
                # Re-join a newline when more lines already sit in the buffer
                # so multi-line bodies match simple_react_kv_tool_input_remainder.
                self._buffer = body + (("\n" + self._buffer) if self._buffer else "")
                self._stream_answer(out)
                return
            out.append(body.strip())
            self._state = _FilterState.DONE
            return
        self._state = _FilterState.STREAMING
        # The marker line's blank remainder and its consumed newline are
        # exactly the whitespace the pre-answer skip removes; restore
        # them so _stream_answer sees the stream from the marker onward.
        self._buffer = input_text + "\n" + self._buffer
        self._stream_answer(out)
