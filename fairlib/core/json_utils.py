"""JSON helpers: lenient parsing of model text, and plain_data.

LaTeX such as \\(x\\) or \\log_2 is not a valid JSON escape, so json.loads
rejects it. The sanitizer doubles those backslashes before a retry so the
structure is recovered without losing content. load_leading_json reads the
JSON value a model wrote, unwrapping a markdown fence and ignoring trailing
text; load_first_json_value is its first-value read with the same leniency. plain_data is the one conversion fairlib's JSON writers use to turn
dataclasses, mappings and enum members into plain data.
"""

import copy
import json
import re
from dataclasses import fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional, Set, Tuple

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.limits import exact_isinstance, exception_text
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# The escape sequences JSON allows after a backslash.
_VALID_JSON_ESCAPES = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')


def sanitize_json_string(text: str) -> str:
    """Double every backslash that does not start a valid JSON escape.

    LaTeX such as \\(x\\) becomes \\\\(x\\\\); valid escapes like \\n and
    \\" are left untouched.
    """
    if "\\" not in text:
        return text

    result = []
    i = 0
    while i < len(text):
        if text[i] == "\\":
            remaining = text[i:]
            match = _VALID_JSON_ESCAPES.match(remaining)
            if match:
                result.append(match.group())
                i += match.end()
            else:
                result.append("\\\\")
                i += 1
        else:
            result.append(text[i])
            i += 1

    return "".join(result)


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


def safe_json_loads(text: str) -> Any:
    """Parse JSON, retrying once on sanitized text when the first pass fails.

    Literal control characters (a raw newline or tab) inside a string value
    are accepted: a model writing a multi-paragraph value emits them, and
    they carry no ambiguity.

    Args:
        text: JSON string to parse.

    Returns:
        The parsed JSON value.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed even after sanitization.
        PlannerParseError: If the text is nested too deeply to parse; the typed
            error routes model output through the planner retry path instead
            of a bare RecursionError.
    """
    # One RecursionError handler covers both parse attempts.
    try:
        try:
            return json.loads(text, strict=False)
        except json.JSONDecodeError as original_error:
            if "\\" in text:
                sanitized = sanitize_json_string(text)
                try:
                    result = json.loads(sanitized, strict=False)
                    logger.debug(
                        "Recovered JSON after sanitizing invalid backslash escapes"
                    )
                    return result
                except json.JSONDecodeError:
                    pass
            raise original_error
    except RecursionError as exc:
        raise PlannerParseError(
            "JSON nesting too deep to parse safely.",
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


def load_leading_json(text: str) -> Tuple[Any, str]:
    """Parse the JSON object or array a model wrote at the start of its text.

    A leading markdown fence is unwrapped (trailing text after the closing
    fence is allowed), the parse is lenient (safe_json_loads: a raw newline
    inside a string value and an invalid backslash escape are accepted),
    and when the whole text is not one JSON value the first value is read
    and trailing siblings or prose are ignored.

    Args:
        text: The model's text.

    Returns:
        (value, retained), where retained is the literal text parsed.

    Raises:
        json.JSONDecodeError: when the text does not start with a JSON
            object or array, or that value does not parse.
        PlannerParseError: when the value is nested too deeply to parse.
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
    """Parse the first JSON value in text, with the leniency of safe_json_loads.

    The whole text is tried first (safe_json_loads). When text follows the
    value, the first value is read and the rest ignored, with the same
    leniency: a raw newline inside a string is accepted, and an invalid
    backslash escape is accepted by reading the text with those backslashes
    doubled (sanitize_json_string).

    Returns:
        (value, retained), where retained is the text that was decoded: a
        prefix of text, or of its sanitized form when the escapes needed it.

    Raises:
        json.JSONDecodeError: when text does not start with a JSON value
            that parses.
        PlannerParseError: when the value is nested too deeply to parse.
    """
    text = text.strip()
    try:
        return safe_json_loads(text), text
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder(strict=False)
    try:
        try:
            data, end = decoder.raw_decode(text)
            return data, text[:end]
        except json.JSONDecodeError as first_value_error:
            if "\\" not in text:
                raise
            original_error = first_value_error
        sanitized = sanitize_json_string(text)
        try:
            data, end = decoder.raw_decode(sanitized)
        except json.JSONDecodeError:
            raise original_error from None
        return data, sanitized[:end]
    except RecursionError as exc:
        raise PlannerParseError(
            "JSON nesting too deep to parse safely.",
            raw_output=text,
        ) from exc
