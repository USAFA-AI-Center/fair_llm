# fairlib.modules.planning/streaming.py
"""
Incremental final-answer filtering for the key-value planner format.

A raw planner stream carries the whole completion - Thought, Action,
tool_name, tool_input - but a chat surface should render only the
final-answer text. KVFinalAnswerStreamFilter consumes the deltas of one
SimpleReActPlanner stream and passes through exactly the answer: the
remainder of the tool_input line on a turn whose tool_name is the
final-answer sentinel. It lives in the planning module because it
encodes the KV wire format the planner's parser owns; the format-neutral
contract is fairlib.core.interfaces.streaming.AbstractStreamFilter.

The matching mirrors the parser: markers are case-insensitive and
whitespace-tolerant, the sentinel comparison is the planners' shared
policy (strip + casefold against FINAL_ANSWER_TOOL), and the answer
stops at the first newline - the parser's tool_input reads to end of
line only. A turn that names any other tool yields nothing: the filter
concludes no user-facing text will arrive rather than replaying
hallucinated continuations.
"""

import re
from enum import Enum, auto

from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.message import FINAL_ANSWER_TOOL

# Line-oriented markers, matched with the parser's tolerance. tool_name
# is searched within a line ("Action: tool_name: x" is one line in some
# completions); tool_input is anchored to the start of its line so answer
# text mentioning the word cannot re-trigger it.
_TOOL_NAME_RE = re.compile(r"tool_name\s*:\s*(?P<name>.*)$", re.IGNORECASE)
_TOOL_INPUT_START_RE = re.compile(r"\s*tool_input\s*:", re.IGNORECASE)


class _FilterState(Enum):
    SCANNING = auto()  # waiting for the tool_name line
    ARMED = auto()     # tool_name was the final-answer sentinel; waiting for tool_input
    STREAMING = auto() # inside the answer text, passing through until newline
    DONE = auto()      # answer complete (or turn was a tool call); ignore the rest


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
        # The parser skips whitespace between the tool_input marker and the
        # answer text; mirror that by holding back leading blanks until the
        # first real answer character arrives.
        self._answer_started = False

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
                    out.append(self._buffer)
                    self._buffer = ""
                    break
                out.append(self._buffer[:newline])
                self._buffer = ""
                self._state = _FilterState.DONE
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
                break

            line, self._buffer = self._buffer[:newline], self._buffer[newline + 1:]
            self._consume_line(line, out)
            if self._state is _FilterState.DONE:
                break
        return "".join(out)

    def finish(self) -> str:
        """Flush the tail: resolve a held partial line at end-of-stream."""
        buffer, self._buffer = self._buffer, ""
        if self._state is _FilterState.ARMED:
            # The stream ended on a partial line that never got its newline;
            # if it is the tool_input line, everything after the marker is
            # the answer.
            match = _TOOL_INPUT_START_RE.match(buffer)
            self._state = _FilterState.DONE
            if match:
                return buffer[match.end():].lstrip(" \t")
            return ""
        if self._state is _FilterState.SCANNING:
            # A completion may end on an unterminated tool_name line; a
            # final-answer sentinel there carries no answer text either way.
            self._state = _FilterState.DONE
            return ""
        self._state = _FilterState.DONE
        return ""

    def _consume_line(self, line: str, out: list) -> None:
        """Advance the state machine over one complete line."""
        if self._state is _FilterState.SCANNING:
            match = _TOOL_NAME_RE.search(line)
            if match is None:
                return
            name = match.group("name").strip().lower()
            if name == FINAL_ANSWER_TOOL:
                self._state = _FilterState.ARMED
            else:
                # A tool-call turn: no user-facing text will follow. Going
                # DONE avoids replaying hallucinated post-action text.
                self._state = _FilterState.DONE
            return
        if self._state is _FilterState.ARMED:
            match = _TOOL_INPUT_START_RE.match(line)
            if match is not None:
                # Complete line: the whole remainder is the answer and the
                # newline already ended it.
                out.append(line[match.end():].lstrip(" \t"))
                self._state = _FilterState.DONE
            # Anything else between tool_name and tool_input (blank lines)
            # is ignored; stay armed.
