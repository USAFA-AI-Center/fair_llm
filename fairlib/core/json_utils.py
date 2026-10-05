"""JSON helpers: one decoder for model text, and plain_data.

Every read of model JSON goes through one decoder, in one of two modes.
read_json_strict repairs nothing: exactly one JSON value, no raw control
character, invalid escape, NaN or Infinity; the planners, the executor and
validate_tool_input read through it. The repairing mode serves the readers
of grades and other model text below the planning layer: LaTeX such as
\\(x\\) or \\log_2 is not a valid JSON escape, so json.loads rejects it, and
the sanitizer doubles those backslashes before a retry so the structure is
recovered without losing content. safe_json_loads reads text that is one
JSON value, read_first_json_value reads the first value and ignores what
follows it, and read_leading_json unwraps a leading markdown fence first.
Each one accepts a raw control character inside a string, retries once on
the sanitized text, and refuses an object that repeats a key or nests
deeper than MAX_JSON_DEPTH. safe_json_loads raises only
json.JSONDecodeError (no JSON value here) or PlannerParseError (a JSON value
it refuses to read); read_first_json_value and read_leading_json raise
NoJsonValueError (a PlannerParseError) when there is no JSON value to read
and PlannerParseError for a value they refuse. plain_data is the one
conversion fairlib's JSON writers use to turn dataclasses, mappings and
enum members into plain data.
"""

import collections.abc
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
from fairlib.core.limits import bounded, exact_isinstance, exception_text, type_name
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


def _sanitize_with_insertions(text: str) -> Tuple[str, List[int]]:
    """The sanitized text, and the index in it of each backslash the sanitizer added.

    A read of the sanitized text maps an index back onto text by
    subtracting the insertions before it.
    """
    if "\\" not in text:
        return text, []
    parts: List[str] = []
    inserted: List[int] = []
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
            parts.append(match.group())
            length += match.end() - backslash
            position = match.end()
        else:
            inserted.append(length)
            parts.append("\\\\")
            length += 2
            position = backslash + 1
    return "".join(parts), inserted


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


# A tool call nests at most this many containers: the entry and its
# function around arguments that nest at most MAX_JSON_DEPTH, the bound
# the strict reader reads a model's tool input under.
_TOOL_CALL_DEPTH = MAX_JSON_DEPTH + 2
# The most characters of a path a tool-call refusal quotes.
_TOOL_CALL_PATH_CHARS = 500


def _plain_tool_call_data(value: Any, field: str, leaf: Callable[[str], str]) -> Any:
    """Return tool-call data as plain JSON data, with leaf applied to every str in it.

    The value is read by its real type. A str, a str subclass included,
    goes to leaf as an exact str; a mapping of any kind becomes a dict,
    its keys read the same way; a list or a tuple, a subclass included,
    becomes a tuple; None, a bool, and an int or a float (a subclass read
    as its exact base) are kept. Anything else (a set, bytes, a deque, any
    other object) can carry text that no template or scan reads safely,
    so it is refused rather than passed through, and so is nesting deeper
    than _TOOL_CALL_DEPTH containers. Message reads every tool call it is
    built with through this walk, so a stored turn holds only what a
    request can carry, and the control-token neutralizer reads each call
    through it again with its own leaf. A MemoryError, and a BaseException
    that is not an Exception, propagates as raised.

    Raises:
        ConfigurationError: Naming field and the path to the value, for a
            value of any other type, a key that is not a str, two keys that
            read alike once leaf has rewritten them, a container that
            contains itself or nests too deep, or a container whose own
            methods fail while it is read.
    """
    active: Set[int] = set()

    def refused(path: str, problem: str) -> ConfigurationError:
        return ConfigurationError(
            f"{field}{bounded(path, _TOOL_CALL_PATH_CHARS)} {problem}; tool-call "
            "data is JSON data: a str, an int, a float, a bool, None, a mapping "
            "with str keys, or a list."
        )

    def walk(value: Any, path: str, depth: int) -> Any:
        if exact_isinstance(value, str):
            return leaf(str.__str__(value))
        if value is None or type(value) is bool:
            return value
        if exact_isinstance(value, int):
            return int.__int__(value)
        if exact_isinstance(value, float):
            return float.__float__(value)
        if not exact_isinstance(value, (collections.abc.Mapping, list, tuple)):
            raise refused(path, f"is a {type_name(value)}")
        if id(value) in active:
            raise refused(path, "contains itself")
        if depth > _TOOL_CALL_DEPTH:
            raise refused(path, f"nests deeper than {_TOOL_CALL_DEPTH} containers")
        active.add(id(value))
        try:
            if not exact_isinstance(value, collections.abc.Mapping):
                items: List[Any] = []
                for index, item in enumerate(value):
                    items.append(walk(item, f"{path}[{index}]", depth + 1))
                return tuple(items)
            plain: Dict[str, Any] = {}
            for key, item in list(value.items()):
                if not exact_isinstance(key, str):
                    raise refused(
                        f"{path}[<{type_name(key)}>]", "is a key that is not a str"
                    )
                where = f"{path}[{str.__str__(key)!r}]"
                name = leaf(str.__str__(key))
                if name in plain:
                    raise refused(where, "reads alike another key of its mapping")
                plain[name] = walk(item, where, depth + 1)
            return plain
        finally:
            active.discard(id(value))

    try:
        return walk(value, "", 1)
    except (ConfigurationError, MemoryError):
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"{field} could not be read as tool-call data: {exception_text(exc)}"
        ) from exc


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


def nests_too_deep(value: Any) -> bool:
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


def _decode(text: str, *, first_only: bool, strict: bool = False) -> Tuple[Any, int]:
    """The one decoder for JSON a model wrote: the value, and where it ends in text.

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
            return _depth_checked(value, text), end
        sanitized, inserted = _sanitize_with_insertions(text)
        try:
            value, end = _decode_once(sanitized, first_only, text)
        except ValueError as exc:
            if exact_isinstance(exc, json.JSONDecodeError):
                raise text_error from None
            raise
        value = _depth_checked(value, text)
        end -= bisect_left(inserted, end)
        logger.debug("Recovered JSON after sanitizing invalid backslash escapes")
        return value, end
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
    if nests_too_deep(value):
        raise PlannerParseError(_TOO_DEEP, raw_output=text)
    return value


def safe_json_loads(text: str) -> Any:
    """Parse text that is one JSON value, with the leniency of the one decoder.

    A raw control character inside a string is accepted, an invalid
    backslash escape is read as a literal backslash (sanitize_json_string),
    and an object that repeats a key or nests deeper than MAX_JSON_DEPTH is
    refused.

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
            f"The text is not one JSON value: {exc.msg}: line {exc.lineno} "
            f"column {exc.colno}.",
            raw_output=text,
        ) from exc


# Leading fence only (opening line + body + closing fence). Trailing text after
# the close fence is ignored.
_LEADING_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```", re.DOTALL)


def extract_leading_markdown_fence(text: str) -> Optional[str]:
    """Return the inner text of a leading markdown fence, else None.

    Trailing content after the closing fence is allowed, so a fenced JSON
    object is recoverable when the model also appends text after it.
    """
    match = _LEADING_FENCE_RE.match(text.strip())
    if match is None:
        return None
    return match.group(1)


def read_leading_json(text: str) -> Tuple[Any, str]:
    """Read the JSON object or array a model wrote at the start of its text.

    A leading markdown fence is unwrapped (trailing text after the closing
    fence is allowed), and the first value is read as read_first_json_value
    reads it: trailing siblings or prose are ignored.

    Returns:
        (value, retained), where retained is the text the value was read
        from, as the model wrote it (a prefix of the stripped text, or of
        the fence's stripped inner text when a fence was unwrapped).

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


def read_first_json_value(text: str) -> Tuple[Any, str]:
    """Read the first JSON value in text, ignoring what follows it.

    The read has the leniency of safe_json_loads: a raw newline inside a
    string is accepted, an invalid backslash escape is read as a literal
    backslash, and an object that repeats a key is refused.

    Returns:
        (value, retained), where retained is the model's own text the value
        was read from (always a prefix of text with its edge whitespace
        stripped, never the sanitized form).

    Raises:
        NoJsonValueError: when text does not start with a JSON value that
            parses (the decoder's json.JSONDecodeError is its cause).
        PlannerParseError: when the value is refused (a repeated key,
            nesting too deep, or a number too long to convert).
    """
    text = text.strip()
    try:
        value, end = _decode(text, first_only=True)
    except json.JSONDecodeError as exc:
        raise NoJsonValueError(_no_json_value_message(exc), raw_output=text) from exc
    return value, text[:end]


def _no_json_value_message(error: json.JSONDecodeError) -> str:
    """The refusal for text with no JSON value to read, naming the decoder's reason."""
    return f"No JSON value could be read: {exception_text(error)}."
