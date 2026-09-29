"""JSON helpers: lenient parsing of model text, and plain_data.

LaTeX such as \\(x\\) or \\log_2 is not a valid JSON escape, so json.loads
rejects it. The sanitizer doubles those backslashes before a retry so the
structure is recovered without losing content. Every read of model JSON
goes through one decoder: safe_json_loads reads text that is one JSON
value, load_first_json_value reads the first value and ignores what follows
it, and load_leading_json unwraps a leading markdown fence first. Each one
accepts a raw control character inside a string, retries once on the
sanitized text, refuses an object that repeats a key or nests deeper than
MAX_JSON_DEPTH, and raises only json.JSONDecodeError (no JSON value here)
or PlannerParseError (a JSON value it refuses to read). plain_data is the one conversion fairlib's JSON
writers use to turn dataclasses, mappings and enum members into plain data.
"""

import copy
import json
import re
from bisect import bisect_left
from dataclasses import fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from fairlib.core.errors import ConfigurationError, PlannerParseError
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


# The longest key a repeated-key refusal quotes.
_KEY_QUOTE_CHARS = 80

# The deepest nesting of arrays and objects the decoder returns. Every
# fairlib consumer of a decoded value (the stored-turn writer, deep copies,
# schema validation) handles this depth within the interpreter's recursion
# limit; deeper JSON is refused as too deep.
MAX_JSON_DEPTH = 512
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
                    f"{bounded(key, _KEY_QUOTE_CHARS)!r}, so which value is "
                    "meant is not known.",
                    raw_output=text,
                )
            result[key] = value
        return result

    return build


def _decode_once(candidate: str, first_only: bool, text: str) -> Tuple[Any, int]:
    """One decoder pass over candidate: the value and the index just past it.

    text is the model's text a refusal carries on raw_output.
    """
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


def _decode(
    text: str, *, first_only: bool, refuse_mixed_escapes: bool = False
) -> Tuple[Any, int]:
    """The one decoder for JSON a model wrote: the value and where it ends in text.

    A raw control character inside a string is accepted: a model writing a
    multi-paragraph value emits them, and they carry no ambiguity. When the
    text does not decode and holds a backslash, it is read once more with
    every invalid escape's backslash doubled (sanitize_json_string), and the
    end is mapped back onto text, so text[:end] is always the model's own
    text. first_only reads the first value and ignores what follows it;
    otherwise the text must be one value with only whitespace around it.

    With refuse_mixed_escapes, a text that decodes only on the sanitized
    read and also holds a letter escape (\\b, \\f, \\n, \\r, \\t, \\u) is
    refused: some of its backslashes are literal and some are escapes, so
    what the model meant by \\b in "\\d+\\b" is not known.

    Raises:
        json.JSONDecodeError: when there is no JSON value to read, even on
            the sanitized text (the error is the one for text itself).
        PlannerParseError: when the value is refused - an object repeats a
            key, the nesting is deeper than MAX_JSON_DEPTH, a number is too
            long to convert safely, or (refuse_mixed_escapes) the escapes
            are mixed - so the typed error routes the model's text through
            the retry path the caller already has.
    """
    try:
        try:
            value, end = _decode_once(text, first_only, text)
        except ValueError as exc:
            if not exact_isinstance(exc, json.JSONDecodeError) or "\\" not in text:
                raise
            text_error = exc
        else:
            return _depth_checked(value, text), end
        sanitized, inserted, letter_escape = _sanitize_with_insertions(text)
        try:
            value, end = _decode_once(sanitized, first_only, text)
        except ValueError as exc:
            if exact_isinstance(exc, json.JSONDecodeError):
                raise text_error from None
            raise
        if refuse_mixed_escapes and letter_escape:
            raise PlannerParseError(
                "The JSON mixes literal backslashes (such as \\d) with escapes "
                "that decode to other characters (such as \\b or \\n), so what "
                "each backslash means is not known; write each literal "
                "backslash as \\\\.",
                raw_output=text,
            )
        logger.debug("Recovered JSON after sanitizing invalid backslash escapes")
        return _depth_checked(value, text), end - bisect_left(inserted, end)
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


def safe_json_loads(text: str, *, refuse_mixed_escapes: bool = False) -> Any:
    """Parse text that is one JSON value, with the leniency of the one decoder.

    A raw control character inside a string is accepted, an invalid
    backslash escape is read as a literal backslash (sanitize_json_string),
    and an object that repeats a key or nests deeper than MAX_JSON_DEPTH is
    refused. refuse_mixed_escapes also refuses text whose invalid escapes
    sit beside letter escapes such as \\b (a tool input's regex, say), where
    the sanitized read would decode some backslashes and keep others.

    Args:
        text: JSON string to parse.

    Returns:
        The parsed JSON value.

    Raises:
        json.JSONDecodeError: If the text is not one JSON value, even after
            sanitization.
        PlannerParseError: If the value is refused: a repeated key, nesting
            too deep, a number too long to convert, or mixed escapes when
            refuse_mixed_escapes is set. The typed error routes model output
            through the planner retry path.
    """
    return _decode(text, first_only=False, refuse_mixed_escapes=refuse_mixed_escapes)[0]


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


def load_leading_json(text: str) -> Tuple[Any, str]:
    """Parse the JSON object or array a model wrote at the start of its text.

    A leading markdown fence is unwrapped (trailing text after the closing
    fence is allowed), and the first value is read with the leniency of
    load_first_json_value: trailing siblings or prose are ignored.

    Args:
        text: The model's text.

    Returns:
        (value, retained), where retained is the text the value was read
        from, as the model wrote it: a prefix of the stripped text, or of
        the fence's stripped inner text when a fence was unwrapped.

    Raises:
        json.JSONDecodeError: when the text does not start with a JSON
            object or array, or that value does not parse.
        PlannerParseError: when the value is refused (a repeated key,
            nesting too deep, or a number too long to convert).
    """
    candidate = text.strip()
    fenced_inner = extract_leading_markdown_fence(candidate)
    if fenced_inner is not None:
        candidate = fenced_inner.strip()
    if not candidate.startswith(("{", "[")):
        raise json.JSONDecodeError(
            "Expected a JSON object or array at the start of the text", candidate, 0
        )
    return load_first_json_value(candidate)


def load_first_json_value(text: str) -> Tuple[Any, str]:
    """Parse the first JSON value in text, ignoring what follows it.

    The read has the leniency of safe_json_loads: a raw newline inside a
    string is accepted, an invalid backslash escape is read as a literal
    backslash, and an object that repeats a key is refused.

    Returns:
        (value, retained), where retained is the model's own text the value
        was read from: always a prefix of text with its edge whitespace
        stripped, never the sanitized form.

    Raises:
        json.JSONDecodeError: when text does not start with a JSON value
            that parses.
        PlannerParseError: when the value is refused (a repeated key,
            nesting too deep, or a number too long to convert).
    """
    text = text.strip()
    value, end = _decode(text, first_only=True)
    return value, text[:end]
