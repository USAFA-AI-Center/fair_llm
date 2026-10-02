# fairlib.modules.planning/streaming.py
"""Incremental final-answer filtering for the planner wire formats.

A raw planner stream carries the whole completion (the thought, the tool
name, the tool input), but a chat surface should render only the
final-answer text. The planner that opens a PLANNER stream states the
stream's wire format on ModelStreamStartEvent.reply_format, and
final_answer_stream_filter(reply_format) builds the filter for that one
stream: KVFinalAnswerStreamFilter for KEY_VALUE, JsonFinalAnswerStreamFilter
for JSON_ACTION, and None when the planner states none (the consumer prints
the returned answer). VALIDATOR_REWRITE streams carry plain answer text and
must not pass through a filter at all; route streams by their StreamSource.
The format-neutral contract is
fairlib.core.interfaces.streaming.AbstractStreamFilter.

JsonFinalAnswerStreamFilter reads one language: a reply whose first
non-whitespace character is "{", holding the action object of a ReAct reply
({"thought", "action": {...}}) or of a MultiAction reply ({"thought",
"actions": [{...}]}). It streams the decoded text of the first action's
tool_input.text once that action's tool_name is final_answer; a text seen
before the name is held, bounded, and released when the name is read. Any
other reply (a fence, a preamble, a key-value reply) streams nothing, and
the consumer prints the returned answer.

KVFinalAnswerStreamFilter consumes the deltas of one SimpleReActPlanner
text-path stream and passes through exactly the answer text the parser's
primary key-value shape commits. For a ReActPlanner key-value fallback,
construct it with anchored=True so it matches the anchored form of
match_simple_react_kv: a leading chat role prefix is skipped and the
remaining text must start with Thought:. Its labels are the parser's own
(SIMPLE_REACT_KV_LABELS), matched by the parser's case fold.

The matching mirrors the parser's binding rules so marker phrases in
un-anchored positions, the cheapest thing a prompt-injected document can
make a model echo, can neither arm the filter nor suppress a real answer.
Marker literals are the parser's own. The answer is the whole body after
tool_input: through the end of the stream, as the parser reads it
(SimpleReactKVMatch.tool_input_remainder), with the edge whitespace each
parser drops removed incrementally: unanchored streams drop all leading
and trailing whitespace, as SimpleReActPlanner strips the value; anchored
streams drop one space after the marker, one newline before a body on the
next line, and trailing newlines. A turn whose bound action names any other
tool yields nothing. A body that opens with a {"text": "..."} object (the
taught shape) streams the decoded text of that string and nothing after it;
an object whose first key is not text, or whose text is not a string,
streams as written, as the parser reads it. A body that is exactly one JSON
string literal is committed as its decoded text (final_answer_text), so a
body whose first character is a double quote is withheld until it is known:
once the literal closes and other text follows, it streams as written; a
literal that runs to the end of the stream is passed through decoded at
finish(). Held partial lines, withheld whitespace runs, a withheld literal
and the text held before an object's value are capped; past the cap the
stream is treated as malformed and yields nothing more.
"""

from enum import Enum, auto
from typing import List, Optional, Tuple, Union, assert_never

from fairlib.core.events import ReplyFormat
from fairlib.core.interfaces.streaming import AbstractStreamFilter
from fairlib.core.json_utils import MAX_JSON_DEPTH, json_string_literal_text
from fairlib.core.limits import limit
from fairlib.core.message import FINAL_ANSWER_TOOL
from fairlib.modules.planning.json_recovery import json_string_literal_end
from fairlib.modules.planning.simple_react_kv import (
    SIMPLE_REACT_KV_LABELS,
    fold_label_case,
    label_end_after_whitespace,
    strip_chat_role_prefix,
)

# The parser's labels, matched as match_simple_react_kv matches them:
# Thought: and Action: at line start (optional indent), tool_name: and
# tool_input: across whitespace, in any case, with no space before the colon.
_THOUGHT, _ACTION, _TOOL_NAME, _TOOL_INPUT = SIMPLE_REACT_KV_LABELS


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


# The JSON escapes a string decodes; any other escaped character is kept as
# written with its backslash, as the lenient decoder reads an invalid escape.
_JSON_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class _StringReader:
    """Decodes the inside of one JSON string as its text arrives, up to the closing quote.

    The reader starts after the opening quote. Escapes are decoded as the
    decoder reads them, a \\uXXXX pair of surrogates joins into one
    character, and a raw character (a control character included) is kept
    as written.
    """

    def __init__(self) -> None:
        self.closed = False
        self._escape: Optional[str] = None
        self._high: Optional[int] = None

    def read(self, text: str, start: int) -> Tuple[str, int]:
        """Decode text from start; return the decoded text and the offset after what was read.

        Reading stops after the closing quote (closed is then True) or at
        the end of text.
        """
        out: List[str] = []
        index = start
        while index < len(text):
            char = text[index]
            index += 1
            if self._escape is None:
                if char == '"':
                    self._flush_high(out)
                    self.closed = True
                    break
                if char == "\\":
                    self._escape = ""
                    continue
                self._flush_high(out)
                out.append(char)
            elif self._escape == "":
                if char == "u":
                    self._escape = "u"
                    continue
                self._escape = None
                self._flush_high(out)
                out.append(_JSON_ESCAPES.get(char, "\\" + char))
            else:
                self._escape += char
                if len(self._escape) < 5:
                    continue
                digits, self._escape = self._escape[1:], None
                if all(digit in _HEX_DIGITS for digit in digits):
                    self._code_point(int(digits, 16), out)
                else:
                    self._flush_high(out)
                    out.append("\\u" + digits)
        return "".join(out), index

    def _code_point(self, code: int, out: List[str]) -> None:
        """Append one \\uXXXX code point, joining a surrogate pair."""
        if 0xDC00 <= code <= 0xDFFF and self._high is not None:
            high, self._high = self._high, None
            out.append(chr(0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00)))
            return
        self._flush_high(out)
        if 0xD800 <= code <= 0xDBFF:
            self._high = code
        else:
            out.append(chr(code))

    def _flush_high(self, out: List[str]) -> None:
        """Append a high surrogate no low one followed, alone, as the decoder keeps it."""
        if self._high is not None:
            out.append(chr(self._high))
            self._high = None


class _TextObjectBody:
    """Reads a key-value body that opens with "{": the decoded text of a {"text": "..."} object.

    The reader starts after the "{". It streams the decoded string once the
    first key is text and its value opens with a quote, and stops at the
    string's close. Anything else before the value - another first key, a
    value that is not a string, a malformed object - is a body the parser
    reads as written, so the raw text read so far is handed back.
    """

    def __init__(self, prefix: str) -> None:
        # raw is the body as written up to where the reader stopped, and
        # unread what it did not read; together they are the body a
        # fallback streams as written.
        self.raw = prefix + "{"
        self.unread = ""
        self.fallback = False
        self.closed = False
        self._step = "before_key"
        self._key = ""
        self._key_reader: Optional[_StringReader] = None
        self._value: Optional[_StringReader] = None

    def read(self, text: str) -> str:
        """Read text; return the decoded answer text it confirms."""
        if self._value is not None:
            decoded, _ = self._value.read(text, 0)
            self.closed = self._value.closed
            return decoded
        index = 0
        while index < len(text):
            char = text[index]
            if self._step == "key" and self._key_reader is not None:
                decoded, end = self._key_reader.read(text, index)
                self.raw += text[index:end]
                self._key += decoded
                index = end
                if self._key_reader.closed:
                    if self._key != "text":
                        self.fallback = True
                        self.unread = text[index:]
                        return ""
                    self._step = "colon"
                continue
            self.raw += char
            index += 1
            if char.isspace():
                continue
            if self._step == "before_key" and char == '"':
                self._step = "key"
                self._key_reader = _StringReader()
            elif self._step == "colon" and char == ":":
                self._step = "value"
            elif self._step == "value" and char == '"':
                self._value = _StringReader()
                decoded, _ = self._value.read(text, index)
                self.closed = self._value.closed
                return decoded
            else:
                self.fallback = True
                self.unread = text[index:]
                return ""
        return ""


# Where the action's name and its final-answer text sit in a JSON action
# reply: ReAct's single action, or the first action of a MultiAction batch.
_NAME_PATHS = (("action", "tool_name"), ("actions", 0, "tool_name"))
_TEXT_PATHS = (("action", "tool_input", "text"), ("actions", 0, "tool_input", "text"))
# The deepest role path; a string nested deeper is neither the name nor the text.
_ROLE_DEPTH = max(len(path) for path in _NAME_PATHS + _TEXT_PATHS)


class _Expect(Enum):
    """What the next character outside a string may be."""

    VALUE = auto()
    VALUE_OR_CLOSE = auto()  # a value, or the close of an empty array
    KEY = auto()
    KEY_OR_CLOSE = auto()  # a key, or the close of an empty object
    COLON = auto()
    AFTER_VALUE = auto()  # a comma or a close


class _Role(Enum):
    """What the open string is to the filter."""

    KEY = auto()
    NAME = auto()
    TEXT = auto()
    SKIP = auto()


class _Frame:
    """One open JSON container: an object with its current key, or an array with its index."""

    def __init__(self, is_object: bool) -> None:
        self.is_object = is_object
        self.key: Union[str, int, None] = None if is_object else 0


class JsonFinalAnswerStreamFilter(AbstractStreamFilter):
    """Passes through only the final-answer text of one JSON action stream.

    The stream is a ReAct reply ({"thought", "action": {"tool_name",
    "tool_input"}}) or a MultiAction reply ({"thought", "actions": [...]}),
    as a constrained call or a JSON planner writes it. Once the first
    action's tool_name is final_answer, the decoded text of its
    tool_input.text streams as it arrives and the filter stops at that
    string's close; a text read before the name is held until the name
    arrives, within limits.planner.max_stream_hold_chars. A reply whose
    first non-whitespace character is not "{", a malformed reply, one that
    nests deeper than MAX_JSON_DEPTH, or one whose action names another
    tool streams nothing. One instance serves exactly one stream: create it
    at stream start and call finish() at the end event.
    """

    def __init__(self) -> None:
        self._done = False
        self._started = False
        self._stack: List[_Frame] = []
        self._expect = _Expect.VALUE
        self._reader: Optional[_StringReader] = None
        self._role = _Role.SKIP
        self._captured: List[str] = []
        self._captured_chars = 0
        self._in_literal = False
        self._name: Optional[str] = None
        self._held: List[str] = []
        self._held_chars = 0
        self._text_closed = False
        self._hold_cap = limit("limits", "planner", "max_stream_hold_chars")

    def feed(self, delta: str) -> str:
        out: List[str] = []
        index = 0
        while index < len(delta) and not self._done:
            if self._reader is not None:
                index = self._read_string(delta, index, out)
                continue
            char = delta[index]
            index += 1
            self._step(char)
        return "".join(out)

    def finish(self) -> str:
        """End of stream: a text held for a name that never arrived is dropped."""
        self._done = True
        self._held = []
        self._held_chars = 0
        return ""

    def _over_cap(self, chars: int) -> bool:
        """Whether a held or captured run exceeds the hold cap; 0 holds without limit."""
        return self._hold_cap > 0 and chars > self._hold_cap

    def _read_string(self, text: str, index: int, out: List[str]) -> int:
        """Read the open string from index; route its decoded text by its role."""
        reader = self._reader
        if reader is None:
            return index
        decoded, end = reader.read(text, index)
        role = self._role
        if role is _Role.TEXT:
            if self._name == FINAL_ANSWER_TOOL:
                out.append(decoded)
            else:
                self._held.append(decoded)
                self._held_chars += len(decoded)
                if self._over_cap(self._held_chars):
                    self._done = True
        elif role is _Role.KEY or role is _Role.NAME:
            self._captured.append(decoded)
            self._captured_chars += len(decoded)
            if self._over_cap(self._captured_chars):
                self._done = True
        if reader.closed and not self._done:
            self._reader = None
            self._string_closed(out)
        return end

    def _string_closed(self, out: List[str]) -> None:
        """Act on a string that closed: a key names the next value, the name and text decide."""
        role, captured = self._role, "".join(self._captured)
        self._captured = []
        self._captured_chars = 0
        if role is _Role.KEY:
            self._stack[-1].key = captured
            self._expect = _Expect.COLON
            return
        self._expect = _Expect.AFTER_VALUE
        if role is _Role.NAME:
            self._name = captured
            if captured != FINAL_ANSWER_TOOL:
                self._done = True
            elif self._held:
                out.append("".join(self._held))
                self._held = []
                self._held_chars = 0
                if self._text_closed:
                    self._done = True
        elif role is _Role.TEXT:
            self._text_closed = True
            if self._name == FINAL_ANSWER_TOOL:
                self._done = True

    def _open_string(self, role: _Role) -> None:
        self._reader = _StringReader()
        self._role = role
        self._captured = []
        self._captured_chars = 0

    def _value_role(self) -> _Role:
        """What the string value at the current position is: the name, the text, or neither."""
        if len(self._stack) > _ROLE_DEPTH:
            return _Role.SKIP
        path = tuple(frame.key for frame in self._stack)
        if path in _NAME_PATHS:
            return _Role.NAME
        if path in _TEXT_PATHS:
            return _Role.TEXT
        return _Role.SKIP

    def _open(self, is_object: bool) -> None:
        """Open a container; a reply nested deeper than MAX_JSON_DEPTH streams nothing more."""
        if len(self._stack) >= MAX_JSON_DEPTH:
            self._done = True
            return
        self._stack.append(_Frame(is_object))
        self._expect = _Expect.KEY_OR_CLOSE if is_object else _Expect.VALUE_OR_CLOSE

    def _step(self, char: str) -> None:
        """Advance over one character outside a string."""
        if not self._started:
            if char.isspace():
                return
            self._started = True
            if char != "{":
                self._done = True
                return
        if self._in_literal:
            if char not in ",]}" and not char.isspace():
                return
            self._in_literal = False
            self._expect = _Expect.AFTER_VALUE
        if char.isspace():
            return
        expect = self._expect
        if expect is _Expect.VALUE or expect is _Expect.VALUE_OR_CLOSE:
            if expect is _Expect.VALUE_OR_CLOSE and char == "]":
                self._close()
            elif char == "{":
                self._open(True)
            elif char == "[":
                self._open(False)
            elif char == '"':
                self._open_string(self._value_role())
            elif char in ",:]}":
                self._done = True
            else:
                self._in_literal = True
        elif expect is _Expect.KEY or expect is _Expect.KEY_OR_CLOSE:
            if expect is _Expect.KEY_OR_CLOSE and char == "}":
                self._close()
            elif char == '"':
                self._open_string(_Role.KEY)
            else:
                self._done = True
        elif expect is _Expect.COLON:
            if char == ":":
                self._expect = _Expect.VALUE
            else:
                self._done = True
        elif expect is _Expect.AFTER_VALUE:
            self._after_value(char)
        else:
            assert_never(expect)

    def _after_value(self, char: str) -> None:
        """A comma or a close after a value."""
        if not self._stack:
            self._done = True
            return
        frame = self._stack[-1]
        if char == ",":
            if frame.is_object:
                self._expect = _Expect.KEY
            elif isinstance(frame.key, int):
                frame.key += 1
                self._expect = _Expect.VALUE
        elif char == ("}" if frame.is_object else "]"):
            self._close()
        else:
            self._done = True

    def _close(self) -> None:
        """Close the innermost container; the reply is over when the outermost closes."""
        self._stack.pop()
        self._expect = _Expect.AFTER_VALUE
        if not self._stack:
            self._done = True


def final_answer_stream_filter(
    reply_format: Optional[ReplyFormat],
) -> Optional[AbstractStreamFilter]:
    """The filter for one planner stream, chosen from the format its start event states.

    KEY_VALUE builds KVFinalAnswerStreamFilter (the SimpleReActPlanner
    text-path parse); JSON_ACTION builds JsonFinalAnswerStreamFilter. None,
    a stream whose producer states no format, gets no filter: the consumer
    prints the answer the run returns.
    """
    if reply_format is ReplyFormat.KEY_VALUE:
        return KVFinalAnswerStreamFilter()
    if reply_format is ReplyFormat.JSON_ACTION:
        return JsonFinalAnswerStreamFilter()
    return None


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
        # that does, until the literal is settled. A body that opens with
        # an object is read by _object.
        self._opening_settled = False
        self._quoted: str | None = None
        self._object: Optional[_TextObjectBody] = None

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
                    end = label_end_after_whitespace(self._buffer, _TOOL_INPUT)
                    if end >= 0:
                        self._buffer = self._buffer[end:]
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
        elif buffer and self._state is not _FilterState.DONE:
            # The stream ended on an unterminated line; the parser still
            # resolves it, so consume it as a final line. The newline the
            # line is read with is a trailing edge both modes trim.
            self._consume_line(buffer, out)
        # A body withheld as a possible JSON string literal is passed through
        # as the parser commits it, whichever line it started on.
        self._flush_quoted(out)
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
        if self._object is not None or (
            not self._opening_settled
            and self._quoted is None
            and self._buffer.lstrip().startswith("{")
        ):
            if not self._read_object(out):
                return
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

    def _read_object(self, out: list[str]) -> bool:
        """Read a body that opens with an object; True when it is to stream as written instead.

        A {"text": "..."} object streams its decoded text and ends the
        answer at the string's close. Any other opening hands the raw text
        read so far back to the buffer, settled as written.
        """
        if self._object is None:
            stripped = self._buffer.lstrip()
            prefix = self._buffer[: len(self._buffer) - len(stripped)]
            self._object = _TextObjectBody(prefix)
            self._buffer = stripped[1:]
        body = self._object
        text, self._buffer = self._buffer, ""
        decoded = body.read(text)
        if body.fallback:
            self._object = None
            self._opening_settled = True
            self._buffer = body.raw + body.unread
            return True
        if decoded:
            out.append(decoded)
        if body.closed:
            self._state = _FilterState.DONE
        elif _over_hold(body.raw):
            self._object = None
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

    def _consume_line(self, line: str, out: list[str]) -> None:
        """Advance the state machine over one line, read as ending in a newline.

        A body that starts on this line keeps that newline.
        """
        if self._state is _FilterState.PRE_THOUGHT:
            if not self._role_prefix_done:
                if _is_leading_role_line(line):
                    return
                self._role_prefix_done = True
            if label_end_after_whitespace(line, _THOUGHT) < 0:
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
            if label_end_after_whitespace(line, _ACTION) >= 0:
                self._scan_for_action(line, out)
            return
        if self._state is _FilterState.ACTIONED:
            if not line.strip():
                return
            end = label_end_after_whitespace(line, _TOOL_NAME)
            if end < 0:
                # Non-whitespace between Action: and tool_name: breaks the
                # binding; the parser backtracks to a later Action:.
                self._state = _FilterState.SCANNING
                self._consume_line(line, out)
                return
            self._bind_name_text(line[end:], out)
            return
        if self._state is _FilterState.NAME_PENDING:
            if not line.strip():
                return
            self._bind_name_text(line, out)
            return
        if self._state is _FilterState.ARMED:
            if not line.strip():
                # Whitespace between the name and tool_input is allowed.
                return
            end = label_end_after_whitespace(line, _TOOL_INPUT)
            if end >= 0:
                self._resolve_input_text(line[end:], out)
                return
            # A non-whitespace line here joins the captured name, so the
            # committed name is not the bare sentinel.
            self._state = _FilterState.DONE
            return

    def _scan_for_action(self, text: str, out: list[str]) -> None:
        """Bind one Action: at the start of text.

        A non-binding Action: does not hunt for a later Action: on the
        same line; the parser likewise refuses that shape.
        """
        end = label_end_after_whitespace(text, _ACTION)
        if end < 0:
            return
        remainder = text[end:]
        if not remainder.strip():
            self._state = _FilterState.ACTIONED
            return
        name_end = label_end_after_whitespace(remainder, _TOOL_NAME)
        if name_end >= 0:
            self._bind_name_text(remainder[name_end:], out)
            return
        self._state = _FilterState.SCANNING
        return

    def _bind_name_text(self, name_text: str, out: list[str]) -> None:
        """Consume text following a bound tool_name: marker.

        The parser captures the name up to the first tool_input: literal
        and strips it, so the name may sit on the marker's line, a later
        line, or run straight into tool_input: with no separator.
        """
        input_at = fold_label_case(name_text).find(fold_label_case(_TOOL_INPUT))
        if input_at >= 0:
            name = name_text[:input_at].strip().lower()
            if name == FINAL_ANSWER_TOOL:
                self._resolve_input_text(name_text[input_at + len(_TOOL_INPUT) :], out)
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

    def _resolve_input_text(self, input_text: str, out: list[str]) -> None:
        """Start the body at the text following the bound tool_input: marker.

        The body runs from the marker through the end of the stream, so
        the rest of the marker's line, its newline, and every later line
        flow into STREAMING, which trims the edges.
        """
        self._state = _FilterState.STREAMING
        self._buffer = input_text + "\n" + self._buffer
        self._stream_answer(out)
