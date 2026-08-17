# fairlib.modules.planning/streaming.py
"""
Incremental final-answer filtering for the key-value planner format.

A raw planner stream carries the whole completion - Thought, Action,
tool_name, tool_input - but a chat surface should render only the
final-answer text. KVFinalAnswerStreamFilter consumes the deltas of one
SimpleReActPlanner stream and passes through exactly the answer text the
parser's PRIMARY key-value shape commits. It lives in the planning
module because it encodes the KV wire format the planner's parser owns;
the format-neutral contract is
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
way the regex's whitespace-crossing does, and the answer stops at the
first newline after it starts. A turn whose bound action names any
other tool yields nothing: the filter concludes no user-facing text
will arrive rather than replaying hallucinated continuations. Held
partial lines and withheld whitespace runs are capped; a stream that
exceeds a cap is treated as malformed and yields nothing more.
"""

import re
from enum import Enum, auto

from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.message import FINAL_ANSWER_TOOL

# Marker literals aligned with simple_react_kv.match_simple_react_kv:
# Thought:/Action: at line start (optional indent); tool_name/tool_input
# may follow across whitespace. Case-insensitive; no space before the colon.
_THOUGHT_RE = re.compile(r"^\s*thought:", re.IGNORECASE)
_ACTION_RE = re.compile(r"action:", re.IGNORECASE)
_ACTION_LINE_RE = re.compile(r"^\s*action:", re.IGNORECASE)
_TOOL_NAME_START_RE = re.compile(r"\s*tool_name:", re.IGNORECASE)
_TOOL_INPUT_START_RE = re.compile(r"\s*tool_input:", re.IGNORECASE)
_TOOL_INPUT_ANY_RE = re.compile(r"tool_input:", re.IGNORECASE)

# Upper bound on a single partial line held while scanning for markers,
# and on a withheld trailing-whitespace run inside the answer. Marker
# lines are tens of characters and no real answer carries tens of
# kilobytes of contiguous whitespace; past the cap the stream is treated
# as malformed, because holding more would let untrusted model output
# grow memory without limit.
_MAX_HELD = 65536


class _FilterState(Enum):
    PRE_THOUGHT = auto()  # waiting for the Thought: anchor
    SCANNING = auto()  # anchored; waiting for a binding Action:
    ACTIONED = auto()  # saw Action:; tool_name must bind across whitespace
    NAME_PENDING = auto()  # tool_name: seen with no name text yet
    ARMED = auto()  # bound name is the sentinel; waiting for tool_input
    STREAMING = auto()  # inside the answer text, until its first newline
    DONE = auto()  # answer complete or turn is not a KV final answer


class KVFinalAnswerStreamFilter(AbstractStreamFilter):
    """Passes through only the final-answer text of one KV planner stream.

    One instance serves exactly one stream: create it on
    ModelStreamStartEvent (or before the run) and call finish() at the
    end event. Feeding a second stream into a used filter is a consumer
    bug; the DONE state makes it inert rather than wrong.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._state = _FilterState.PRE_THOUGHT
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
                if len(self._buffer) > _MAX_HELD:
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
        if buffer and self._state not in (
            _FilterState.STREAMING,
            _FilterState.DONE,
        ):
            # The stream ended on an unterminated line; the parser's
            # regex still resolves it, so consume it as a final line.
            self._consume_line(buffer, out)
        self._state = _FilterState.DONE
        # A withheld trailing-whitespace run is dropped - the parser
        # strips it from the committed answer.
        return "".join(out)

    # ------------------------------------------------------------------
    # State machine internals
    # ------------------------------------------------------------------

    def _stream_answer(self, out: list[str]) -> None:
        """Emit answer text from the buffer, mirroring the parser's
        whitespace handling: skip everything (including newlines, like
        the regex's marker-to-value whitespace) until the answer starts,
        then pass through to the answer's first newline, withholding a
        trailing whitespace run until proven interior."""
        if not self._answer_started:
            stripped = self._buffer.lstrip()
            if not stripped:
                self._buffer = ""
                return
            self._buffer = stripped
            self._answer_started = True
        newline = self._buffer.find("\n")
        if newline == -1:
            combined = self._held_whitespace + self._buffer
            kept = combined.rstrip()
            self._held_whitespace = combined[len(kept) :]
            self._buffer = ""
            if len(self._held_whitespace) > _MAX_HELD:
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
            match = _THOUGHT_RE.match(line)
            if match is None:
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
                self._scan_for_action(line[line_match.start() :], out)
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
            match = _ACTION_RE.match(text)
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

        A non-blank remainder on the marker's line is the whole answer
        (its newline already ended it). A blank remainder means the
        value follows across whitespace, exactly like the regex's \\s*
        after the marker - enter STREAMING to skip it and pass the
        answer through as it arrives.
        """
        if input_text.strip():
            out.append(input_text.strip())
            self._state = _FilterState.DONE
            return
        self._state = _FilterState.STREAMING
        # The marker line's blank remainder and its consumed newline are
        # exactly the whitespace the pre-answer skip removes; restore
        # them so _stream_answer sees the stream from the marker onward.
        self._buffer = input_text + "\n" + self._buffer
        self._stream_answer(out)
