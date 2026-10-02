"""JSON helpers: lenient parsing of model text, and plain_data.

LaTeX such as \\(x\\) or \\log_2 is not a valid JSON escape, so json.loads
rejects it. The sanitizer doubles those backslashes before a retry so the
structure is recovered without losing content. Every read of model JSON
goes through one decoder: safe_json_loads and read_json_value read text
that is one JSON value, read_first_json_value reads the first value and
ignores what follows it, and read_leading_json unwraps a leading markdown
fence first; the read_ forms also return where the read mixed literal
backslashes with decoded escapes (EscapeMix). Each one accepts a raw
control character inside a string, retries once on the sanitized text,
and refuses an object that repeats a key or nests deeper than
MAX_JSON_DEPTH. safe_json_loads and read_json_value raise only
json.JSONDecodeError (no JSON value here) or PlannerParseError (a JSON
value it refuses to read); read_first_json_value and read_leading_json
raise NoJsonValueError (a PlannerParseError) when there is no JSON value to
read and PlannerParseError for a value they refuse. read_json_strict is the
same decoder with nothing repaired: exactly one JSON value, no raw control
character, invalid escape, NaN or Infinity. plain_data is the one
conversion fairlib's JSON writers use to turn dataclasses, mappings and
enum members into plain data.
"""

import copy
import json
import math
import re
from bisect import bisect_left
from dataclasses import fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fairlib.core.errors import (
    ConfigurationError,
    NoJsonValueError,
    PlannerParseError,
)
from fairlib.core.limits import bounded, exact_isinstance, exception_text
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# The escape sequences JSON allows after a backslash.
_VALID_JSON_ESCAPES = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')


def sanitize_json_string(text: str) -> str:
    """Double every backslash that does not start a valid JSON escape.

    LaTeX such as \\(x\\) becomes \\\\(x\\\\); valid escapes like \\n and
    \\" are left untouched. The scan is linear in the text.
    """
    return _sanitize_with_insertions(text)[0]


# Escapes that decode to a control character or a code point, not to the
# character after the backslash.
_LETTER_ESCAPES = frozenset("bfnrtu")


def _sanitize_with_insertions(text: str) -> Tuple[str, List[int], bool]:
    """The sanitized text, the index in it of each backslash the sanitizer added, and a letter-escape flag.

    A read of the sanitized text maps an index back onto text by
    subtracting the insertions before it. The flag says whether text also
    holds a valid letter escape (\\b, \\f, \\n, \\r, \\t or \\u), which the
    sanitized read still decodes.
    """
    if "\\" not in text:
        return text, [], False
    parts: List[str] = []
    inserted: List[int] = []
    letter_escape = False
    length = 0
    position = 0
    while True:
        backslash = text.find("\\", position)
        if backslash < 0:
            parts.append(text[position:])
            break
        parts.append(text[position:backslash])
        length += backslash - position
        match = _VALID_JSON_ESCAPES.match(text, backslash)
        if match is not None:
            letter_escape = letter_escape or text[backslash + 1] in _LETTER_ESCAPES
            parts.append(match.group())
            length += match.end() - backslash
            position = match.end()
        else:
            inserted.append(length)
            parts.append("\\\\")
            length += 2
            position = backslash + 1
    return "".join(parts), inserted, letter_escape


def plain_data(
    value: Any, *, copy_leaves: bool = True, expand_dataclasses: bool = True
) -> Any:
    """Return value as plain data for a JSON writer.

    It follows the dataclasses.asdict walk: a dataclass instance becomes a
    dict of its fields, and a dict, list or tuple is rebuilt as its own
    type (a defaultdict from its factory and then item by item, a named
    tuple from its fields), all walked recursively. It adds two things
    asdict lacks: a read-only mapping proxy, such as Message metadata,
    becomes a dict, and an enum member becomes its value, keys included.
    Anything else - any other mapping included - is deep-copied whole, or
    passed through when copy_leaves is False, so its own methods are never
    walked. With expand_dataclasses False a dataclass instance is kept as it
    is, as a leaf, so a caller comparing values keeps the dataclass's own
    equality. A container that holds itself is returned as it is rather than
    walked forever.

    Raises:
        ConfigurationError: When a value cannot be copied - a container
            whose own methods fail while it is read or rebuilt, a leaf that
            cannot be deep-copied, or nesting too deep to walk.
    """
    try:
        return _plain(value, copy_leaves, expand_dataclasses, set())
    except Exception as exc:
        raise ConfigurationError(
            f"A value could not be converted to plain data: {exception_text(exc)}"
        ) from exc


def _is_dataclass_instance(value: Any) -> bool:
    """True for an instance of a dataclass, False for the dataclass itself."""
    return is_dataclass(value) and not exact_isinstance(value, type)


def _plain(
    value: Any, copy_leaves: bool, expand_dataclasses: bool, active: Set[int]
) -> Any:
    if exact_isinstance(value, Enum):
        return value.value
    is_instance = expand_dataclasses and _is_dataclass_instance(value)
    if not (
        is_instance or exact_isinstance(value, (dict, MappingProxyType, list, tuple))
    ):
        return copy.deepcopy(value) if copy_leaves else value
    marker = id(value)
    if marker in active:
        return value
    active.add(marker)
    try:
        if is_instance:
            return {
                item.name: _plain(
                    getattr(value, item.name), copy_leaves, expand_dataclasses, active
                )
                for item in fields(value)
            }
        if exact_isinstance(value, (dict, MappingProxyType)):
            pairs = [
                (
                    _plain(key, copy_leaves, expand_dataclasses, active),
                    _plain(item, copy_leaves, expand_dataclasses, active),
                )
                for key, item in value.items()
            ]
            if exact_isinstance(value, MappingProxyType):
                return dict(pairs)
            if hasattr(type(value), "default_factory"):
                result = type(value)(value.default_factory)
                for key, item in pairs:
                    result[key] = item
                return result
            return type(value)(pairs)
        items = [
            _plain(item, copy_leaves, expand_dataclasses, active) for item in value
        ]
        if exact_isinstance(value, tuple) and hasattr(type(value), "_fields"):
            return type(value)(*items)
        return type(value)(items)
    finally:
        active.discard(marker)


# The longest model-written key a refusal quotes (a repeated key here, an
# undeclared key in the executor).
MAX_QUOTED_KEY_CHARS = 80

# The deepest nesting of arrays and objects the decoder returns. A decoded
# value then stays well inside the interpreter's recursion limit for every
# fairlib consumer of it: copy.deepcopy, the deepest, takes about two frames
# a level and fails near 500 levels at the default limit of 1000 from a
# shallow stack, so 256 leaves room for the agent loop's own frames; the
# stored-turn writer and schema validation need less, and the escape scan
# here and the tool-input wire dump (input_wire_dump, the same count with
# the root as 1) keep their own stacks. Deeper JSON is refused as too deep.
MAX_JSON_DEPTH = 256
_TOO_DEEP = "JSON nesting too deep to parse safely."


def _refusing_repeated_keys(
    text: str,
) -> Callable[[List[Tuple[str, Any]]], Dict[str, Any]]:
    """An object_pairs_hook that builds each object and refuses a repeated key."""

    def build(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise PlannerParseError(
                    "The JSON object repeats the key "
                    f"{bounded(key, MAX_QUOTED_KEY_CHARS)!r}, so which value is "
                    "meant is not known.",
                    raw_output=text,
                )
            result[key] = value
        return result

    return build


def _refusing_constant(text: str) -> Callable[[str], Any]:
    """A parse_constant hook that refuses NaN, Infinity and -Infinity, which JSON does not have."""

    def refuse(name: str) -> Any:
        raise PlannerParseError(
            f"The JSON text holds {name}, which is not a JSON number.",
            raw_output=text,
        )

    return refuse


def _finite_float(text: str) -> Callable[[str], float]:
    """A parse_float hook that refuses a number too large for a float (it would read as infinity)."""

    def read(literal: str) -> float:
        number = float(literal)
        if not math.isfinite(number):
            raise PlannerParseError(
                "The JSON text holds a number too large to read.", raw_output=text
            )
        return number

    return read


def _decode_once(
    candidate: str, first_only: bool, text: str, strict: bool = False
) -> Tuple[Any, int]:
    """One decoder pass over candidate: the value and the index just past it.

    text is the model's text a refusal carries on raw_output. strict is
    the non-repairing mode: a raw control character inside a string, NaN,
    Infinity and a number too large for a float are refused.
    """
    if strict:
        decoder = json.JSONDecoder(
            strict=True,
            object_pairs_hook=_refusing_repeated_keys(text),
            parse_constant=_refusing_constant(text),
            parse_float=_finite_float(text),
        )
    else:
        decoder = json.JSONDecoder(
            strict=False, object_pairs_hook=_refusing_repeated_keys(text)
        )
    if first_only:
        return decoder.raw_decode(candidate)
    return decoder.decode(candidate), len(candidate)


def _too_deep(value: Any) -> bool:
    """Whether value nests arrays and objects deeper than MAX_JSON_DEPTH.

    The walk keeps its own stack, so it never recurses.
    """
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if exact_isinstance(item, dict):
            children: Any = item.values()
        elif exact_isinstance(item, list):
            children = item
        else:
            continue
        if depth > MAX_JSON_DEPTH:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


# A path to a value inside a decoded value: the keys and indexes from the
# top.
JsonPath = Tuple[Any, ...]


class _EscapeNode:
    """One container or string of a read, with the escape kinds its subtree holds."""

    __slots__ = ("literal", "decoded", "children")

    def __init__(self) -> None:
        self.literal = False
        self.decoded = False
        self.children: Dict[Any, "_EscapeNode"] = {}

    def child(self, slot: Any) -> "_EscapeNode":
        node = self.children.get(slot)
        if node is None:
            node = self.children[slot] = _EscapeNode()
        return node


class EscapeMix:
    """Where a lenient read kept backslashes literal and where it decoded letter escapes.

    A read that needed the sanitized pass keeps a backslash that begins no
    valid escape (\\d, \\() literal while it still decodes a letter escape
    (\\b, \\f, \\n, \\r, \\t, \\u). EscapeMix records, per container and
    per string of the read, whether its subtree holds each kind, so a caller
    can ask about one path (a tool call's tool_input) without the rest of
    the response deciding. It is empty unless the read needed the
    sanitized pass and the text also holds a letter escape.
    """

    __slots__ = ("_root",)

    def __init__(self, root: Optional[_EscapeNode] = None) -> None:
        self._root = root

    def mixed_within(self, path: JsonPath = ()) -> bool:
        """Whether the value at path holds both a literal backslash and a decoded letter escape.

        Such a value mixes two readings of one backslash, so what the model
        meant (\\b a word boundary or a backspace) is not known.
        """
        node = self._root
        for part in path:
            if node is None:
                return False
            node = node.children.get(part)
        return node is not None and node.literal and node.decoded

    def __repr__(self) -> str:
        return f"EscapeMix(mixed={self.mixed_within()})"


NO_ESCAPE_MIX = EscapeMix()

MIXED_ESCAPES_MESSAGE = (
    "The JSON mixes literal backslashes (such as \\d) with escapes that "
    "decode to other characters (such as \\b or \\n), so what each backslash "
    "means is not known; write each literal backslash as \\\\."
)


class _Frame:
    """An open container during the escape scan."""

    __slots__ = ("node", "is_object", "expecting_key", "slot")

    def __init__(self, node: _EscapeNode, is_object: bool) -> None:
        self.node = node
        self.is_object = is_object
        self.expecting_key = is_object
        self.slot: Any = None if is_object else 0


def _string_escapes(text: str, start: int) -> Tuple[int, bool, bool]:
    """Scan the string token opening at start: the index after it, and its literal and letter escapes.

    The scan runs only over text the decoder has read, so the string closes
    within text.
    """
    literal = decoded = False
    position = start + 1
    while True:
        char = text[position]
        if char == "\\":
            match = _VALID_JSON_ESCAPES.match(text, position)
            if match is None:
                literal = True
                position += 1
            else:
                decoded = decoded or text[position + 1] in _LETTER_ESCAPES
                position = match.end()
            continue
        if char == '"':
            return position + 1, literal, decoded
        position += 1


def _escape_mix(text: str) -> EscapeMix:
    """Place a read's literal backslashes and letter escapes by their container path.

    One linear scan over the JSON text's tokens, keeping the open containers
    on a stack: each string's escape kinds are recorded on the string's own
    node, keyed by the object key or array index that leads to it, and on
    its container, which hands them to its parent when it closes. It stops
    where the first value ends. Memory is one node per container and per
    string that holds an escape.

    text is the model's own text of one value the decoder has just read
    (sanitized), so every string closes, every key reads back, and every
    closing bracket has its opener; the scan relies on that and checks none
    of it again.
    """
    root = _EscapeNode()
    frames: List[_Frame] = []
    position = 0
    while position < len(text):
        char = text[position]
        if char == '"':
            end, literal, decoded = _string_escapes(text, position)
            if not frames:
                root.literal, root.decoded = literal, decoded
                break
            frame = frames[-1]
            if frame.is_object and frame.expecting_key:
                frame.slot = json.loads(
                    sanitize_json_string(text[position:end]), strict=False
                )
                frame.expecting_key = False
            if literal or decoded:
                leaf = frame.node.child(frame.slot)
                leaf.literal = leaf.literal or literal
                leaf.decoded = leaf.decoded or decoded
                frame.node.literal = frame.node.literal or literal
                frame.node.decoded = frame.node.decoded or decoded
            position = end
            continue
        if char in "{[":
            node = root if not frames else frames[-1].node.child(frames[-1].slot)
            frames.append(_Frame(node, char == "{"))
        elif char in "}]":
            closed = frames.pop().node
            if not frames:
                break
            # A container's kinds reach its parent when it closes.
            parent = frames[-1].node
            parent.literal = parent.literal or closed.literal
            parent.decoded = parent.decoded or closed.decoded
        elif char == "," and frames:
            frame = frames[-1]
            if frame.is_object:
                frame.expecting_key = True
            else:
                frame.slot += 1
        position += 1
    return EscapeMix(root)


def _decode(
    text: str, *, first_only: bool, strict: bool = False
) -> Tuple[Any, int, EscapeMix]:
    """The one decoder for JSON a model wrote: the value, where it ends in text, and its escape mix.

    It has two modes. The strict mode (read_json_strict) repairs nothing:
    the text must be exactly one JSON value, with only whitespace around
    it, and a raw control character inside a string, an invalid escape,
    NaN, Infinity and a number too large for a float are refused like a
    repeated key or nesting deeper than MAX_JSON_DEPTH. The repairing mode
    below is every other reader's.

    A raw control character inside a string is accepted: a model writing a
    multi-paragraph value emits them, and they carry no ambiguity. When the
    text does not decode and holds a backslash, it is read once more with
    every invalid escape's backslash doubled (sanitize_json_string), and the
    end is mapped back onto text, so text[:end] is always the model's own
    text. first_only reads the first value and ignores what follows it;
    otherwise the text must be one value with only whitespace around it.

    When the sanitized read was needed and the text also holds a letter
    escape (\\b, \\f, \\n, \\r, \\t, \\u), the EscapeMix says where the
    read kept backslashes literal and where it decoded them, so a caller
    can refuse a value whose backslashes mean two things (a tool input's
    "\\d+\\b") and keep one where they do not. The depth is checked before
    that second scan of the text.

    Raises:
        json.JSONDecodeError: when there is no JSON value to read, even on
            the sanitized text (the error is the one for text itself).
        PlannerParseError: when the value is refused - an object repeats a
            key, the nesting is deeper than MAX_JSON_DEPTH, or a number is
            too long to convert safely - so the typed error routes the
            model's text through the retry path the caller already has.
    """
    try:
        try:
            value, end = _decode_once(text, first_only, text, strict)
        except ValueError as exc:
            if (
                strict
                or not exact_isinstance(exc, json.JSONDecodeError)
                or "\\" not in text
            ):
                raise
            text_error = exc
        else:
            return _depth_checked(value, text), end, NO_ESCAPE_MIX
        sanitized, inserted, letter_escape = _sanitize_with_insertions(text)
        try:
            value, end = _decode_once(sanitized, first_only, text)
        except ValueError as exc:
            if exact_isinstance(exc, json.JSONDecodeError):
                raise text_error from None
            raise
        # The depth is refused before the escape scan reads the text again.
        value = _depth_checked(value, text)
        end -= bisect_left(inserted, end)
        mix = _escape_mix(text[:end]) if letter_escape else NO_ESCAPE_MIX
        logger.debug("Recovered JSON after sanitizing invalid backslash escapes")
        return value, end, mix
    except RecursionError as exc:
        raise PlannerParseError(_TOO_DEEP, raw_output=text) from exc
    except ValueError as exc:
        if exact_isinstance(exc, json.JSONDecodeError):
            raise
        # The decoder's only other ValueError is the interpreter's limit on
        # the digits of an integer it converts.
        raise PlannerParseError(
            "A JSON number is too long to parse safely.", raw_output=text
        ) from exc


def _depth_checked(value: Any, text: str) -> Any:
    """value, or a refusal when it nests deeper than MAX_JSON_DEPTH."""
    if _too_deep(value):
        raise PlannerParseError(_TOO_DEEP, raw_output=text)
    return value


def safe_json_loads(text: str) -> Any:
    """Parse text that is one JSON value, with the leniency of the one decoder.

    A raw control character inside a string is accepted, an invalid
    backslash escape is read as a literal backslash (sanitize_json_string),
    and an object that repeats a key or nests deeper than MAX_JSON_DEPTH is
    refused. read_json_value is the same read with its EscapeMix.

    Args:
        text: JSON string to parse.

    Returns:
        The parsed JSON value.

    Raises:
        json.JSONDecodeError: If the text is not one JSON value, even after
            sanitization.
        PlannerParseError: If the value is refused: a repeated key, nesting
            too deep, or a number too long to convert. The typed error routes
            model output through the planner retry path.
    """
    return _decode(text, first_only=False)[0]


def read_json_value(text: str) -> Tuple[Any, EscapeMix]:
    """Read text that is one JSON value (safe_json_loads), with its EscapeMix.

    The EscapeMix says where the lenient read kept backslashes literal and
    decoded letter escapes, so a caller can refuse the part of the value
    whose backslashes mean two things.

    Raises:
        json.JSONDecodeError: If the text is not one JSON value.
        PlannerParseError: If the decoder refuses the value.
    """
    value, _, mix = _decode(text, first_only=False)
    return value, mix


def read_json_strict(text: str) -> Any:
    """Read text that is exactly one JSON value, repairing nothing (the strict mode of the one decoder).

    Only whitespace may surround the value. A raw control character inside
    a string, an invalid escape, NaN, Infinity, a number too large for a
    float or too long to convert, a repeated key and nesting deeper than
    MAX_JSON_DEPTH are refused; nothing is sanitized and no fence or
    preamble is read past.

    Raises:
        NoJsonValueError: If the text is not one JSON value.
        PlannerParseError: If the decoder refuses the value.
    """
    try:
        return _decode(text, first_only=False, strict=True)[0]
    except json.JSONDecodeError as exc:
        raise NoJsonValueError(
            f"The text is not one JSON value: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}.",
            raw_output=text,
        ) from exc


# Leading fence only (opening line + body + closing fence). Trailing text after
# the close fence is ignored so ReAct can prefer fenced JSON over trailing KV.
_LEADING_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```", re.DOTALL)


def strip_markdown_fence(text: str) -> str:
    """Unwrap a response that is a single markdown code fence.

    Small local models often fence an otherwise conformant JSON object.
    Unwrapping applies only when the whole response is one fenced block
    with an opening-fence line, content, and a closing fence; anything
    else is returned unchanged. Callers that parse the unwrapped text
    emit MarkdownFenceStrippedEvent.
    """
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return text
    inner = stripped[3:-3]
    first_newline = inner.find("\n")
    if first_newline == -1:
        return text
    # The opening-fence line, with or without a language tag, is dropped.
    return inner[first_newline + 1 :]


def extract_leading_markdown_fence(text: str) -> Optional[str]:
    """Return the inner text of a leading markdown fence, else None.

    Unlike strip_markdown_fence, trailing content after the closing fence
    is allowed, so a fenced JSON object is recoverable when the model also
    appends KV scaffolding.
    """
    match = _LEADING_FENCE_RE.match(text.strip())
    if match is None:
        return None
    return match.group(1)


def read_leading_json(text: str) -> Tuple[Any, str, EscapeMix]:
    """Read the JSON object or array a model wrote at the start of its text.

    A leading markdown fence is unwrapped (trailing text after the closing
    fence is allowed), and the first value is read as read_first_json_value
    reads it: trailing siblings or prose are ignored.

    Returns:
        (value, retained, escapes), where retained is the text the value
        was read from, as the model wrote it (a prefix of the stripped text,
        or of the fence's stripped inner text when a fence was unwrapped),
        and escapes its EscapeMix.

    Raises:
        NoJsonValueError: when the text does not start with a JSON object
            or array that parses.
        PlannerParseError: when the value is refused (a repeated key,
            nesting too deep, or a number too long to convert).
    """
    candidate = text.strip()
    fenced_inner = extract_leading_markdown_fence(candidate)
    if fenced_inner is not None:
        candidate = fenced_inner.strip()
    if not candidate.startswith(("{", "[")):
        raise NoJsonValueError(
            "No JSON value could be read: the text does not start with a JSON "
            "object or array.",
            raw_output=candidate,
        )
    return read_first_json_value(candidate)


def read_first_json_value(text: str) -> Tuple[Any, str, EscapeMix]:
    """Read the first JSON value in text, ignoring what follows it.

    The read has the leniency of safe_json_loads: a raw newline inside a
    string is accepted, an invalid backslash escape is read as a literal
    backslash, and an object that repeats a key is refused.

    Returns:
        (value, retained, escapes), where retained is the model's own text
        the value was read from (always a prefix of text with its edge
        whitespace stripped, never the sanitized form) and escapes its
        EscapeMix.

    Raises:
        NoJsonValueError: when text does not start with a JSON value that
            parses (the decoder's json.JSONDecodeError is its cause).
        PlannerParseError: when the value is refused (a repeated key,
            nesting too deep, or a number too long to convert).
    """
    text = text.strip()
    try:
        value, end, mix = _decode(text, first_only=True)
    except json.JSONDecodeError as exc:
        raise NoJsonValueError(_no_json_value_message(exc), raw_output=text) from exc
    return value, text[:end], mix


def _no_json_value_message(error: json.JSONDecodeError) -> str:
    """The refusal for text with no JSON value to read, naming the decoder's reason."""
    return f"No JSON value could be read: {exception_text(error)}."


def json_string_literal_text(text: str) -> Optional[str]:
    """The decoded text when text is exactly one complete JSON string literal, else None.

    Surrounding whitespace is ignored, and the literal is read by the one
    decoder (read_json_value), so a raw control character is accepted and an
    invalid escape such as \\d reads as a literal backslash. Anything else is
    not a literal: text that is not one JSON string (quotes inside a longer
    text, two literals, an unterminated one), a string that mixes literal
    backslashes with letter escapes such as \\n (what the model meant is not
    known), or one decoding to a lone surrogate that cannot be encoded. The
    value is decoded once: a literal whose text is itself quoted keeps its
    inner quotes.
    """
    candidate = text.strip()
    if not candidate.startswith('"'):
        return None
    try:
        value, escapes = read_json_value(candidate)
    except (json.JSONDecodeError, PlannerParseError):
        return None
    if not exact_isinstance(value, str) or escapes.mixed_within():
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value
