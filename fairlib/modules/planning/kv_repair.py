"""Read schema-field text renderings in tool_input."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

from fairlib.core.interfaces.tools import is_payload_schema
from fairlib.core.prompts.schema_render import (
    FIELD_KEY_PADDING,
    FIELD_PAIR_SIGNS,
    field_pair_head,
    identifier_end,
    schema_key_names,
    schema_wire_keys,
)

# Characters that separate one field pair from the next. A newline counts,
# so a multi-line rendering reads the same as a one-line one.
_SEPARATORS = frozenset(" \t\r\n,")
_WHITESPACE = " \t\r\n"
_NULL_WORDS = frozenset({"None", "null"})


def _skip_separators(text: str, start: int) -> int:
    position = start
    while position < len(text) and text[position] in _SEPARATORS:
        position += 1
    return position


def _one_line_break(text: str, start: int) -> int:
    """Index after one line break at start (CRLF or LF), or start when there is none."""
    if text.startswith("\r\n", start):
        return start + 2
    if text.startswith("\n", start):
        return start + 1
    return start


def _quote_opening(text: str, start: int) -> int:
    """Where a quoted value would open: after one line break, then spaces or tabs."""
    position = _one_line_break(text, start)
    if position == start:
        return start
    while position < len(text) and text[position] in FIELD_KEY_PADDING:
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
    end = identifier_end(text, start)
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
    returns None: the text names a field the tool does not have. So does a
    run before a declared pair that holds both a comma and a line break: a
    comma ending a line is as often the value's own (code, CSV) as a
    separator, so where the value ends is not known. At the end of the text
    the value runs to the end, trailing separators included. Each separator
    run is skipped as a whole after one look at what follows it, so the
    scan is linear in the text.
    """
    position = start
    while position < len(text):
        if text[position] not in _SEPARATORS:
            position += 1
            continue
        after = _skip_separators(text, position)
        if after >= len(text):
            return text[start:], len(text)
        if field_pair_head(text, after, names) is not None:
            run = text[position:after]
            if "," in run and "\n" in run:
                return None
            return text[start:position], position
        if _names_an_undeclared_field(text, after, names):
            return None
        position = after
    return text[start:], len(text)


def _unquoted_value(value: str, key: str) -> Optional[str]:
    """Normalize an unquoted value: a null word, then one nested key prefix."""
    if value in _NULL_WORDS:
        return None
    for sign in FIELD_PAIR_SIGNS:
        prefix = f"{key}{sign}"
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value


def _without_layout(raw: str) -> Optional[str]:
    """raw without its one leading line break and the layout indent under its key.

    A value that starts on the line after its key is indented there as
    layout: the first line's leading spaces and tabs are dropped, and the
    same prefix from each later line. A later line that is not blank and
    does not start with that prefix (indented less than the first line)
    leaves the layout unknown, so None is returned and the text is not
    read. A value on its key's own line is returned as it is.
    """
    start = _one_line_break(raw, 0)
    value = raw[start:]
    if start == 0:
        return value
    lines = value.split("\n")
    first = lines[0]
    prefix = first[: len(first) - len(first.lstrip(" \t"))]
    kept = [first[len(prefix) :]]
    for line in lines[1:]:
        if line.startswith(prefix):
            kept.append(line[len(prefix) :])
        elif line.strip():
            return None
        else:
            kept.append(line)
    return "\n".join(kept)


def _is_block_indicator(value: str) -> bool:
    """Whether a value's first line is only a YAML block indicator (| or >, with - or +)."""
    first = value.split("\n", 1)[0].strip()
    return first in ("|", ">", "|-", "|+", ">-", ">+")


def _starts_after_a_blank_line(raw: str) -> bool:
    """Whether an unquoted value, after its one line break, opens with a blank line.

    Only a blank line with more of the value after it counts: it leaves the
    later line's place in the value unknown, whatever its indentation.
    """
    body = raw[_one_line_break(raw, 0) :]
    first, newline, _rest = body.partition("\n")
    return bool(newline) and not first.strip()


def _line_indent(text: str, position: int) -> int:
    """The width of the whitespace that opens the line holding position."""
    start = text.rfind("\n", 0, position) + 1
    end = start
    while end < len(text) and text[end] in FIELD_KEY_PADDING:
        end += 1
    return end - start


def _continues_outside_its_key(value: str, key_indent: int) -> bool:
    """Whether an unquoted value runs onto a later line not indented past its key's line.

    Such a line is not blank and not a declared field line (that would have
    ended the value), and it sits at or left of the indent of the line the
    key is on, so it is code or prose the text does not say belongs to the
    value. key_indent is that line's indent width.
    """
    for line in value.split("\n")[1:]:
        content = line.lstrip()
        if content and len(line) - len(content) <= key_indent:
            return True
    return False


def read_field_pairs(text: str, schema: type[BaseModel]) -> Optional[dict[str, object]]:
    """Read tool_input written as field=value or field: value pairs into a dict.

    Pairs are separated by whitespace (newlines included) or commas. A key
    is any spelling of a declared field (schema_key_names), matched exactly,
    followed by = or :, and each value is read into the field's wire key
    (schema_wire_keys). A value is quoted with ' or " (a backslash escapes a
    backslash or the quote), or unquoted, running up to the next separator
    run that is followed by a declared key and its sign; None and null read
    as None. Values stay strings otherwise, and the schema's own validation
    coerces them. Only whitespace is dropped from the end of an unquoted
    value, so a comma that ends it is kept.

    The dict is returned only when the pairs cover the whole text, every
    key is declared, no field repeats, and either every required field is
    present or there are at least two pairs. An undeclared name written as
    a field (name= or name: after a separator) inside an unquoted value
    means the text names a field the tool does not have, so it is not read.
    A comma separates pairs only on one line ("a, b=1"); a separator run
    holding a comma and a line break before a declared key is not read. A
    value's first line may start on the line right after its key (one line
    break), and the indentation of that line is layout: it is dropped, with
    the same prefix from each later line of the value, and a later line
    indented less than the first (though deeper than the key's line) is not
    read. A value that is only a YAML block indicator (| or >, with - or +)
    is not read either. A value after a blank line is not read, whatever
    its indentation. An unquoted value that runs onto a later line indented no
    deeper than the line its key is on (not blank, not a declared field
    line) is not read, and a line holding only commas counts as such a
    line: that line may be more of the value or text after it (code and
    prose look alike), so the text is left for the executor to refuse. The
    rule is relative to the key's own line, so a field block nested under
    its label reads the same as one at column 0. The text may start with
    whitespace, not with a separator. A quoted value may hold any lines.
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
    wire_keys = schema_wire_keys(schema)
    read: dict[str, object] = {}
    seen: set[str] = set()
    position = len(text) - len(text.lstrip(_WHITESPACE))
    if position >= len(text):
        return None
    while position < len(text):
        key_indent = _line_indent(text, position)
        head = field_pair_head(text, position, names)
        if head is None:
            return None
        key, value_start = head
        field_name = names[key]
        if field_name in seen:
            return None
        seen.add(field_name)
        sign_end = value_start
        while value_start < len(text) and text[value_start] in FIELD_KEY_PADDING:
            value_start += 1
        # A quoted value may start on the line after its key.
        quote_at = _quote_opening(text, value_start)
        value: Optional[str]
        if (
            value_start > sign_end
            and field_pair_head(text, value_start, names) is not None
        ):
            # "path= offset=0": the padding after the sign is a separator and
            # the value is empty.
            value, position = "", value_start
        elif quote_at < len(text) and text[quote_at] in ("'", '"'):
            quoted = _read_quoted(text, quote_at)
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
            raw = raw.rstrip(_WHITESPACE)
            if _starts_after_a_blank_line(raw) or _continues_outside_its_key(
                raw[_one_line_break(raw, 0) :], key_indent
            ):
                return None
            laid_out = _without_layout(raw)
            if laid_out is None or _is_block_indicator(laid_out):
                return None
            value = _unquoted_value(laid_out, key)
        read[wire_keys[field_name]] = value
        position = _skip_separators(text, position)
    required = {
        name for name, field in schema.model_fields.items() if field.is_required()
    }
    if not required <= seen and len(read) < 2:
        return None
    return read
