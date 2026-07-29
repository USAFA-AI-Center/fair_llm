# fairlib.modules.planning/streaming.py
"""
Incremental final-answer filtering for the key-value planner format.

A raw planner stream carries the whole completion - Thought, Action,
tool_name, tool_input - but a chat surface should render only the
final-answer text. KVFinalAnswerStreamFilter consumes the deltas of one
SimpleReActPlanner stream and passes through exactly the answer: the
remainder of the tool_input line on a turn whose committed action names
the final-answer sentinel. It lives in the planning module because it
encodes the KV wire format the planner's parser owns; the format-neutral
contract is fairlib.core.interfaces.streaming.AbstractStreamFilter.

The matching mirrors the parser's binding order, which is a security
property, not a convenience: tool_name binds only when it follows an
Action: marker (with nothing but whitespace between), so a
"tool_name: final_answer" phrase inside Thought prose - the cheapest
thing a prompt-injected document can make a model echo - can neither arm
the filter nor suppress a real answer. Markers are case-insensitive and
whitespace-tolerant, the sentinel comparison is the planners' shared
policy (strip + casefold against FINAL_ANSWER_TOOL), the resolved answer
is stripped at both ends exactly like the parser's tool_input, and the
answer stops at the first newline. A turn whose bound action names any
other tool yields nothing: the filter concludes no user-facing text will
arrive rather than replaying hallucinated continuations. A partial line
held while looking for markers is capped; a stream that exceeds the cap
without a newline is treated as malformed and yields nothing more.
"""

import re
from enum import Enum, auto

from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.message import FINAL_ANSWER_TOOL

# Line-oriented markers, matched with the parser's tolerance. The Action:
# marker is searched within its line; tool_name must then be the next
# binding token (the parser's regex allows only whitespace between
# Action: and tool_name:), and tool_input is anchored to the start of its
# line so answer text mentioning the word cannot re-trigger it.
_ACTION_RE = re.compile(r"action\s*:", re.IGNORECASE)
_TOOL_NAME_START_RE = re.compile(r"\s*tool_name\s*:", re.IGNORECASE)
_TOOL_INPUT_START_RE = re.compile(r"\s*tool_input\s*:", re.IGNORECASE)

# Upper bound on a single partial line held while scanning for markers.
# Marker lines are tens of characters; a stream that produces this much
# text with no newline is not a KV action block, and holding it further
# would let untrusted model output grow the buffer without limit.
_MAX_HELD_LINE = 65536


class _FilterState(Enum):
    SCANNING = auto()   # waiting for the Action: marker line
    ACTIONED = auto()   # saw Action:; tool_name must bind next
    ARMED = auto()      # bound tool_name was the sentinel; waiting for tool_input
    STREAMING = auto()  # inside the answer text, passing through until newline
    DONE = auto()       # answer complete (or turn was a tool call); ignore the rest


class KVFinalAnswerStreamFilter(AbstractStreamFilter):
    """Passes through only the final-answer text of one KV planner stream.

    One instance serves exactly one stream: create it on
    ModelStreamStartEvent (or before the run) and call finish() at the
    end event. Feeding a second stream into a used filter is a consumer
    bug; the DONE state makes it inert rather than wrong.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._state = _FilterState.SCANNING
        # The parser strips the resolved tool_input line at both ends;
        # mirror that incrementally. Leading blanks are held until the
        # first real answer character arrives, and a trailing whitespace
        # run is withheld until later text proves it interior - at line
        # or stream end it is dropped, so the filtered stream never
        # diverges from the FinalAnswer text the parser commits.
        self._answer_started = False
        self._held_whitespace = ""

    def feed(self, delta: str) -> str:
        if self._state is _FilterState.DONE:
            return ""
        self._buffer += delta
        out: list[str] = []
        while True:
            if self._state is _FilterState.STREAMING:
                if not self._answer_started:
                    stripped = self._buffer.lstrip(" \t")
                    if not stripped:
                        self._buffer = ""
                        break
                    self._buffer = stripped
                    self._answer_started = True
                newline = self._buffer.find("\n")
                if newline == -1:
                    combined = self._held_whitespace + self._buffer
                    kept = combined.rstrip(" \t\r")
                    self._held_whitespace = combined[len(kept):]
                    self._buffer = ""
                    if kept:
                        out.append(kept)
                    break
                combined = self._held_whitespace + self._buffer[:newline]
                self._held_whitespace = ""
                self._buffer = ""
                self._state = _FilterState.DONE
                kept = combined.rstrip(" \t\r")
                if kept:
                    out.append(kept)
                break

            newline = self._buffer.find("\n")
            if newline == -1:
                # Partial line held back - except in ARMED state, where the
                # answer must start flowing before its newline ever arrives
                # (the answer line is usually the last line of the turn).
                if self._state is _FilterState.ARMED:
                    match = _TOOL_INPUT_START_RE.match(self._buffer)
                    if match:
                        self._buffer = self._buffer[match.end():]
                        self._state = _FilterState.STREAMING
                        continue
                if len(self._buffer) > _MAX_HELD_LINE:
                    # Untrusted output with no newline is not a marker
                    # line; stop holding it (and any later text).
                    self._buffer = ""
                    self._state = _FilterState.DONE
                break

            line, self._buffer = self._buffer[:newline], self._buffer[newline + 1:]
            self._consume_line(line, out)
            if self._state is _FilterState.DONE:
                break
        return "".join(out)

    def finish(self) -> str:
        """Flush the tail: resolve a held partial line at end-of-stream."""
        buffer, self._buffer = self._buffer, ""
        state, self._state = self._state, _FilterState.DONE
        if state is _FilterState.ARMED:
            # The stream ended on a partial line that never got its
            # newline; if it is the tool_input line, everything after the
            # marker is the answer, stripped like the parser's.
            match = _TOOL_INPUT_START_RE.match(buffer)
            if match:
                return buffer[match.end():].strip()
        # Every other state: an unterminated marker line carries no
        # answer text, and STREAMING has already emitted everything but
        # withheld trailing whitespace, which the parser strips anyway.
        return ""

    def _consume_line(self, line: str, out: list[str]) -> None:
        """Advance the state machine over one complete line."""
        if self._state is _FilterState.SCANNING:
            match = _ACTION_RE.search(line)
            if match is None:
                return
            remainder = line[match.end():]
            if remainder.strip():
                # The parser allows only whitespace between Action: and
                # tool_name:, so a same-line remainder must BE the
                # tool_name clause or this Action: does not bind.
                self._bind_tool_name_clause(remainder, out)
            else:
                self._state = _FilterState.ACTIONED
            return
        if self._state is _FilterState.ACTIONED:
            if not line.strip():
                return
            match = _TOOL_NAME_START_RE.match(line)
            if match is None:
                # Non-blank, non-tool_name text after Action: breaks the
                # binding; the parser would look for a later Action:.
                self._state = _FilterState.SCANNING
                self._consume_line(line, out)
                return
            self._bind_tool_name_clause(line, out)
            return
        if self._state is _FilterState.ARMED:
            if not line.strip():
                # Whitespace between tool_name and tool_input is allowed.
                return
            match = _TOOL_INPUT_START_RE.match(line)
            if match is not None:
                # Complete line: the whole remainder is the answer and the
                # newline already ended it; stripped both ends like the
                # parser's resolved tool_input.
                out.append(line[match.end():].strip())
                self._state = _FilterState.DONE
                return
            # A non-blank line between tool_name and tool_input becomes
            # part of the parser's captured name, so the committed name is
            # no longer the bare sentinel: this turn is not a clean final
            # answer and nothing should stream.
            self._state = _FilterState.DONE
            return

    def _bind_tool_name_clause(self, clause: str, out: list[str]) -> None:
        """Bind a tool_name clause that follows an Action: marker.

        Handles both the usual next-line shape and the one-line
        "tool_name: <name> tool_input: <answer>" shape the parser's
        non-greedy name capture accepts.
        """
        match = _TOOL_NAME_START_RE.match(clause)
        if match is None:
            # Only whitespace may sit between Action: and tool_name:.
            self._state = _FilterState.SCANNING
            return
        name_part = clause[match.end():]
        input_match = _TOOL_INPUT_START_RE.search(name_part)
        if input_match is not None:
            name = name_part[: input_match.start()].strip().lower()
            if name == FINAL_ANSWER_TOOL:
                out.append(name_part[input_match.end():].strip())
            self._state = _FilterState.DONE
            return
        name = name_part.strip().lower()
        if name == FINAL_ANSWER_TOOL:
            self._state = _FilterState.ARMED
        else:
            # A bound tool-call turn: no user-facing text will follow.
            # Going DONE avoids replaying hallucinated post-action text.
            self._state = _FilterState.DONE
