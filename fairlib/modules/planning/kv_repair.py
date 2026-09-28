"""Read schema-field text renderings in tool_input, and filter dict keys to the schema."""

from __future__ import annotations

from collections.abc import Collection, Set
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel

from fairlib.core.interfaces.tools import StringInput

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractToolRegistry


# Characters that separate one field pair from the next. A newline counts,
# so a multi-line rendering reads the same as a one-line one.
_SEPARATORS = frozenset(" \t\r\n,")
# Characters allowed between a key and its = or : sign.
_KEY_PADDING = frozenset(" \t")
_PAIR_SIGNS = frozenset("=:")
_NULL_WORDS = frozenset({"None", "null"})


def allowed_keys_for_tool(
    tool_name: str,
    tool_registry: Optional[AbstractToolRegistry],
) -> Optional[frozenset[str]]:
    """Return declared input_schema field names, or None when unavailable."""
    if tool_registry is None:
        return None
    tool = tool_registry.get_all_tools().get(tool_name)
    if tool is None:
        return None
    fields = getattr(tool.input_schema, "model_fields", None)
    if not fields:
        return None
    return frozenset(fields)


def filter_tool_input_to_schema(
    tool_input: object,
    allowed_keys: Optional[Set[str]],
) -> object:
    """Drop undeclared keys from a dict tool_input when allowed_keys is set.

    Applies to JSON-shaped tool_input so extras never reach the Action.
    """
    if allowed_keys is None or not isinstance(tool_input, dict):
        return tool_input
    return {key: value for key, value in tool_input.items() if key in allowed_keys}


def is_payload_schema(schema: object) -> bool:
    """Whether schema is StringInput or a subclass: a tool that parses its own payload."""
    return isinstance(schema, type) and issubclass(schema, StringInput)


def schema_key_names(schema: type[BaseModel]) -> dict[str, str]:
    """Map every name a field can be written under (its name and its alias) to the field name."""
    names: dict[str, str] = {}
    for field_name, field in schema.model_fields.items():
        names[field_name] = field_name
        if isinstance(field.alias, str) and field.alias:
            names[field.alias] = field_name
    return names


def _output_keys(schema: type[BaseModel]) -> dict[str, str]:
    """The dict key each field is read into: the key the schema validates by.

    That is the field name, unless the field has an alias and the schema
    does not accept field names, in which case it is the alias.
    """
    config = schema.model_config
    by_name = bool(config.get("populate_by_name") or config.get("validate_by_name"))
    keys: dict[str, str] = {}
    for field_name, field in schema.model_fields.items():
        alias = field.alias if isinstance(field.alias, str) and field.alias else None
        keys[field_name] = alias if alias is not None and not by_name else field_name
    return keys


def _identifier_end(text: str, start: int) -> int:
    """End of the identifier starting at start, or start when there is none."""
    if start >= len(text):
        return start
    first = text[start]
    if not (first.isascii() and (first.isalpha() or first == "_")):
        return start
    end = start + 1
    while end < len(text):
        char = text[end]
        if not (char.isascii() and (char.isalnum() or char == "_")):
            break
        end += 1
    return end


def _pair_head(
    text: str, start: int, names: Collection[str]
) -> Optional[tuple[str, int]]:
    """Read "KEY [spaces] SIGN" at start: the key as written and the index after the sign."""
    end = _identifier_end(text, start)
    if end == start:
        return None
    key = text[start:end]
    if key not in names:
        return None
    position = end
    while position < len(text) and text[position] in _KEY_PADDING:
        position += 1
    if position >= len(text) or text[position] not in _PAIR_SIGNS:
        return None
    return key, position + 1


def starts_with_field(text: str, field_names: Collection[str]) -> bool:
    """Whether text begins, at its first character, with a name from field_names and = or :.

    The name matches exactly; only spaces or tabs may sit between it and
    the sign.
    """
    return _pair_head(text, 0, field_names) is not None


def _skip_separators(text: str, start: int) -> int:
    position = start
    while position < len(text) and text[position] in _SEPARATORS:
        position += 1
    return position


def _read_quoted(text: str, start: int) -> Optional[tuple[str, int]]:
    """Read a quoted value opening at start; the value and the index after its closing quote.

    A backslash before a backslash or before the opening quote character
    escapes it; any other backslash is literal.
    """
    quote = text[start]
    chars: list[str] = []
    position = start + 1
    while position < len(text):
        char = text[position]
        if (
            char == "\\"
            and position + 1 < len(text)
            and text[position + 1] in ("\\", quote)
        ):
            chars.append(text[position + 1])
            position += 2
            continue
        if char == quote:
            return "".join(chars), position + 1
        chars.append(char)
        position += 1
    return None


def _names_an_undeclared_field(text: str, start: int, names: dict[str, str]) -> bool:
    """Whether text at start is an undeclared name written as a field: name= or name:.

    The sign must follow the name directly. A URL scheme (name://) is not a
    field.
    """
    end = _identifier_end(text, start)
    if end == start or end >= len(text) or text[start:end] in names:
        return False
    if text[end] == "=":
        return True
    return text[end] == ":" and not text.startswith("//", end + 1)


def _read_unquoted(
    text: str, start: int, names: dict[str, str]
) -> Optional[tuple[str, int]]:
    """Read an unquoted value: up to a separator run followed by a declared pair, or the end.

    A separator run followed by an undeclared name written as a field
    returns None: the text names a field the tool does not have. Each
    separator run is skipped as a whole after one look at what follows it,
    so the scan is linear in the text.
    """
    position = start
    while position < len(text):
        if text[position] not in _SEPARATORS:
            position += 1
            continue
        after = _skip_separators(text, position)
        if after >= len(text) or _pair_head(text, after, names) is not None:
            return text[start:position], position
        if _names_an_undeclared_field(text, after, names):
            return None
        position = after
    return text[start:], len(text)


def _unquoted_value(raw: str, key: str) -> Optional[str]:
    """Normalize an unquoted value: a null word, one nested key prefix, a leading line break."""
    value = raw.lstrip("\r\n")
    if value in _NULL_WORDS:
        return None
    for sign in _PAIR_SIGNS:
        prefix = f"{key}{sign}"
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def read_field_pairs(text: str, schema: type[BaseModel]) -> Optional[dict[str, object]]:
    """Read tool_input written as field=value or field: value pairs into a dict.

    Pairs are separated by whitespace (newlines included) or commas. A key
    is a declared field name or alias, matched exactly, followed by = or :.
    A value is quoted with ' or " (a backslash escapes a backslash or the
    quote), or unquoted, running up to the next separator that is followed
    by a declared key and its sign; None and null read as None. Values stay
    strings otherwise, and the schema's own validation coerces them.

    The dict is returned only when the pairs cover the whole text, every
    key is declared, no field repeats, and either every required field is
    present or there are at least two pairs. An undeclared name written as
    a field (name= or name: after a separator) inside an unquoted value
    means the text names a field the tool does not have, so it is not read.
    Anything else returns None, and a payload schema (StringInput) is never
    read.

    Known limits: an unquoted value containing a separator, a declared key
    and a sign is split there; one containing a separator, then any other
    name directly followed by = or : (a keyword argument, say) is not read;
    and a quoted literal double backslash reads as one backslash.
    """
    if not isinstance(text, str) or is_payload_schema(schema):
        return None
    names = schema_key_names(schema)
    if not names:
        return None
    output_keys = _output_keys(schema)
    read: dict[str, object] = {}
    seen: set[str] = set()
    position = _skip_separators(text, 0)
    if position >= len(text):
        return None
    while position < len(text):
        head = _pair_head(text, position, names)
        if head is None:
            return None
        key, value_start = head
        field_name = names[key]
        if field_name in seen:
            return None
        seen.add(field_name)
        sign_end = value_start
        while value_start < len(text) and text[value_start] in _KEY_PADDING:
            value_start += 1
        value: Optional[str]
        if value_start > sign_end and _pair_head(text, value_start, names) is not None:
            # "path= offset=0": the padding after the sign is a separator and
            # the value is empty.
            value, position = "", value_start
        elif value_start < len(text) and text[value_start] in ("'", '"'):
            quoted = _read_quoted(text, value_start)
            if quoted is None:
                return None
            value, position = quoted
            if position < len(text) and text[position] not in _SEPARATORS:
                return None
        else:
            unquoted = _read_unquoted(text, value_start, names)
            if unquoted is None:
                return None
            raw, position = unquoted
            value = _unquoted_value(raw.rstrip("".join(_SEPARATORS)), key)
        read[output_keys[field_name]] = value
        position = _skip_separators(text, position)
    required = {
        name for name, field in schema.model_fields.items() if field.is_required()
    }
    if not required <= seen and len(read) < 2:
        return None
    return read
