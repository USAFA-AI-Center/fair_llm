"""Render a Pydantic tool-input schema into model-readable text, and read it back.

The prompt catalog and the executor's validation-error observation both use
these functions, so the model is coached from the same field grammar the
executor enforces. Every rendering names a field by its wire key
(schema_wire_keys), the key the schema validates by. The inverse half reads
tool_input text against a schema: read_tool_input_text is the one
classifier the executor and the text planners share, and the field-pair
grammar below it is the one the planners' field reader uses.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import types
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union, cast, get_args, get_origin

from pydantic import AliasChoices, BaseModel, RootModel
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.tools import (
    accepts_undeclared_keys,
    is_payload_schema,
    is_root_schema,
)
from fairlib.core.json_utils import MIXED_ESCAPES_MESSAGE, read_json_value
from fairlib.core.limits import exception_text

__all__ = [
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "render_text_input_hint",
    "FIELD_KEY_PADDING",
    "FIELD_PAIR_SIGNS",
    "schema_key_names",
    "schema_wire_keys",
    "ToolInputShape",
    "ToolInputText",
    "read_tool_input_text",
    "KeyRefusals",
    "input_key_refusals",
    "identifier_end",
    "field_pair_head",
]

# The indent of every hint line under a catalog entry's summary line.
_HINT_INDENT = "    "


_PRIMITIVE_TYPE_LABELS = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    set: "array",
    frozenset: "array",
    dict: "object",
}

# Container origins that read as "array of <element>".
_SEQUENCE_ORIGINS = (list, tuple, set, frozenset)


def _type_label(annotation: object, _depth: int = 0) -> str:
    """A short, model-readable name for a field's type annotation.

    Optional and Union unwrap to their non-None members, Literal and Enum
    list their allowed values, list[str] reads as "array of string", and a
    nested model expands one level into "object {field (type), ...}".
    Anything else falls back to the type's own name.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _type_label(members[0], _depth)
        if members:
            return " or ".join(_type_label(arg, _depth) for arg in members)
    if origin is Literal:
        return "one of " + ", ".join(
            _format_default(value) for value in get_args(annotation)
        )
    if origin is not None:
        container = _PRIMITIVE_TYPE_LABELS.get(
            origin, getattr(origin, "__name__", str(origin))
        )
        if origin in _SEQUENCE_ORIGINS:
            elements = [
                arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))
            ]
            if len(elements) == 1:
                return f"{container} of {_type_label(elements[0], _depth)}"
        return container
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return "one of " + ", ".join(
            _format_default(member.value) for member in annotation
        )
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and _depth == 0
    ):
        keys = schema_wire_keys(annotation)
        inner = ", ".join(
            f"{keys[field_name]} ({_type_label(field.annotation, _depth + 1)})"
            for field_name, field in annotation.model_fields.items()
        )
        return f"object {{{inner}}}" if inner else "object"
    return _PRIMITIVE_TYPE_LABELS.get(
        annotation, getattr(annotation, "__name__", str(annotation))
    )


def _format_default(value: object) -> str:
    """Render a field default the way the model should read it."""
    if isinstance(value, enum.Enum):
        # Show the value the model must emit, not the member name.
        return _format_default(value.value)
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _field_qualifier(field: FieldInfo) -> str:
    """The type-and-requiredness clause for one field: required, a concrete default, or optional."""
    label = _type_label(field.annotation)
    if field.is_required():
        return f"{label}, required"
    if field.default_factory is not None or field.default is None:
        return f"{label}, optional"
    return f"{label}, default {_format_default(field.default)}"


def render_schema_fields(schema: type[BaseModel]) -> str:
    """Render one indented "key (type, requiredness): description" line per schema field.

    Each field is named by its wire key. A schema with no fields renders a
    single "(no input)" line, and a RootModel one line naming the type of
    the value that is its whole input.
    """
    if is_root_schema(schema):
        root = schema.model_fields["root"]
        description = root.description or schema.__doc__ or "no description"
        return (
            f"{_HINT_INDENT}(the input is one {_type_label(root.annotation)} "
            f"value, not fields): {description.strip()}"
        )
    fields = schema.model_fields
    if not fields:
        return f"{_HINT_INDENT}(no input)"
    keys = schema_wire_keys(schema)
    lines = []
    for field_name, field in fields.items():
        description = field.description or "no description"
        lines.append(
            f"{_HINT_INDENT}{keys[field_name]} ({_field_qualifier(field)}): "
            f"{description}"
        )
    return "\n".join(lines)


def _numeric_example(annotation: object, field: FieldInfo | None) -> object:
    """A placeholder number that meets the field's ge, gt, le and lt bounds.

    Zero when it fits; otherwise one step inside the lower bound, then one
    step inside the upper bound, then the midpoint of the range.
    """
    lower: float | None = None
    upper: float | None = None
    lower_open = upper_open = False
    for bound in field.metadata if field is not None else ():
        for attr in ("ge", "gt", "le", "lt"):
            value = getattr(bound, attr, None)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if attr in ("ge", "gt"):
                lower, lower_open = value, attr == "gt"
            else:
                upper, upper_open = value, attr == "lt"

    def fits(candidate: float) -> bool:
        if lower is not None and (
            candidate < lower or (lower_open and candidate == lower)
        ):
            return False
        return upper is None or not (
            candidate > upper or (upper_open and candidate == upper)
        )

    step = 1 if annotation is int else 1.0
    candidates: list[float] = [0]
    if lower is not None:
        candidates.append(lower + step if lower_open else lower)
    if upper is not None:
        candidates.append(upper - step if upper_open else upper)
    if lower is not None and upper is not None:
        candidates.append((lower + upper) / 2)
    chosen = next((c for c in candidates if fits(c)), candidates[0])
    return int(chosen) if annotation is int else float(chosen)


def _example_value(
    annotation: object, slot: str, field: FieldInfo | None = None, _depth: int = 0
) -> object:
    """A structurally valid placeholder value for a field annotation.

    Mirrors _type_label: first Union member, first Literal or Enum choice, a
    one-element array, or a nested example object one level deep. A string
    reads as its field's name in brackets, the slot the model fills in, and a
    number meets the field's bounds. Keys and slots are wire keys.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if members:
            return _example_value(members[0], slot, field, _depth)
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else f"[{slot}]"
    if origin in _SEQUENCE_ORIGINS:
        elements = [
            arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))
        ]
        if len(elements) == 1:
            return [_example_value(elements[0], slot, None, _depth)]
        return []
    if origin is not None:
        # dict and other generics
        return {}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        members = list(annotation)
        return members[0].value if members else f"[{slot}]"
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and _depth < 1
    ):
        keys = schema_wire_keys(annotation)
        return {
            keys[field_name]: _example_value(
                inner.annotation, keys[field_name], inner, _depth + 1
            )
            for field_name, inner in annotation.model_fields.items()
        }
    if annotation is bool:
        return True
    if annotation is int or annotation is float:
        return _numeric_example(annotation, field)
    return f"[{slot}]"


def _has_concrete_default(field: FieldInfo) -> bool:
    """Whether an optional field has a default value the example can show."""
    return (
        not field.is_required()
        and field.default_factory is None
        and field.default is not None
    )


def _default_example(value: object) -> object:
    """A field default as the JSON value the model would send for it."""
    return to_jsonable_python(value, fallback=str)


def render_schema_example(schema: type[BaseModel]) -> str:
    """Render a minimal example tool_input JSON object so a weak model sees the exact shape to emit.

    Every required field appears with a placeholder, and every optional field
    with a concrete default appears at that default, so copying the example
    changes nothing the tool would otherwise do. An optional field with no
    concrete default is left out: any value there would be invented. Each
    field is keyed by its wire key, so the schema accepts the example as
    written. A RootModel's example is a value of its root type.
    """
    if is_root_schema(schema):
        root = schema.model_fields["root"]
        return json.dumps(_example_value(root.annotation, "value", root))
    keys = schema_wire_keys(schema)
    example = {}
    for field_name, field in schema.model_fields.items():
        key = keys[field_name]
        if field.is_required():
            example[key] = _example_value(field.annotation, key, field)
        elif _has_concrete_default(field):
            example[key] = _default_example(field.default)
    return json.dumps(example)


def render_schema_hint(schema: type[BaseModel]) -> str:
    """The field lines plus an example call, as the tool catalog and the validation-error observation both show them."""
    if not schema.model_fields and not is_root_schema(schema):
        return render_schema_fields(schema)
    return (
        f"{render_schema_fields(schema)}\n"
        f"{_HINT_INDENT}Example call: {render_schema_example(schema)}"
    )


def render_text_input_hint(shape: str) -> str:
    """The hint line for an entry whose tool_input is a text value, not a JSON object.

    A schema entry's hint lists fields and a JSON example call; an entry
    that takes plain text states that shape on one line in the same indent,
    with no example call, so the model is never shown an object to copy.
    """
    return f"{_HINT_INDENT}tool_input: {shape}"


# The inverse of the renderings above: recognizing a schema's fields written
# as text. The executor refuses such text and the text planners read it, so
# both answer from this one grammar.

# Characters allowed between a field name and its = or : sign.
FIELD_KEY_PADDING = frozenset(" \t")
FIELD_PAIR_SIGNS = frozenset("=:")


def _alias_spellings(field: FieldInfo) -> list[str]:
    """The string aliases a field validates by, validation_alias first."""
    spellings: list[str] = []
    validation_alias = field.validation_alias
    if isinstance(validation_alias, str) and validation_alias:
        spellings.append(validation_alias)
    elif isinstance(validation_alias, AliasChoices):
        spellings.extend(
            choice for choice in validation_alias.choices if isinstance(choice, str)
        )
    if isinstance(field.alias, str) and field.alias and field.alias not in spellings:
        spellings.append(field.alias)
    return [spelling for spelling in spellings if spelling]


def _validates_by(schema: type[BaseModel]) -> tuple[bool, bool]:
    """Whether the schema validates an aliased field by its name, and by its alias.

    Pydantic refuses a config that turns both off, so a schema that does not
    validate by alias validates by name.
    """
    config = schema.model_config
    by_name = bool(config.get("populate_by_name") or config.get("validate_by_name"))
    by_alias = config.get("validate_by_alias", True) is not False
    return by_name, by_alias


def schema_key_names(schema: type[BaseModel]) -> dict[str, str]:
    """Map every key the schema validates a field by to the field name.

    A field without an alias is written under its name. An aliased field is
    written under its alias spellings (its alias, its validation alias,
    each string of an AliasChoices) when the schema validates by alias, and
    under its name when the schema validates by name. The
    reader, the classifier and the executor's undeclared-key check all use
    these keys, so no text is read under a spelling validation refuses. A
    RootModel has no keys: its input is its root value.
    """
    by_name, by_alias = _validates_by(schema)
    names: dict[str, str] = {}
    if is_root_schema(schema):
        return names
    for field_name, field in schema.model_fields.items():
        spellings = _alias_spellings(field)
        if not spellings or by_name:
            names[field_name] = field_name
        if by_alias:
            for spelling in spellings:
                names.setdefault(spelling, field_name)
    return names


def schema_wire_keys(schema: type[BaseModel]) -> dict[str, str]:
    """Map each field name to its wire key: the key the schema validates it by.

    That is the field's first alias spelling (its string validation alias,
    the first string of an AliasChoices, or its string alias) when the
    schema does not validate by name (so it validates by alias), and the
    field name otherwise. Every rendering of the schema and the field reader use this
    key, so text the model copies from the prompt validates as written.
    """
    by_name, _by_alias = _validates_by(schema)
    keys: dict[str, str] = {}
    if is_root_schema(schema):
        return keys
    for field_name, field in schema.model_fields.items():
        spellings = _alias_spellings(field)
        keys[field_name] = spellings[0] if spellings and not by_name else field_name
    return keys


def identifier_end(text: str, start: int) -> int:
    """End of the ASCII identifier starting at start, or start when there is none."""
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


def _declared_name_end(text: str, start: int, names: Collection[str]) -> int:
    """The end of the longest name from names written exactly at start, or start when none is."""
    for name in sorted(names, key=len, reverse=True):
        if name and text.startswith(name, start):
            return start + len(name)
    return start


def field_pair_head(
    text: str, start: int, names: Collection[str]
) -> Optional[tuple[str, int]]:
    """Read "NAME [spaces] SIGN" at start: the name as written and the index after the sign.

    NAME is one of names written exactly (case included) at start, the
    longest when several are, so a declared key that is not an identifier
    (an MCP property such as file-path) reads like any other; only spaces
    or tabs may sit between it and the = or : sign. None when text at start
    is not such a head.
    """
    for name in sorted(names, key=len, reverse=True):
        if not name or not text.startswith(name, start):
            continue
        position = start + len(name)
        while position < len(text) and text[position] in FIELD_KEY_PADDING:
            position += 1
        if position < len(text) and text[position] in FIELD_PAIR_SIGNS:
            return name, position + 1
    return None


def _starts_with_field_rendering(text: str, names: Collection[str]) -> bool:
    """Whether text begins with a name from names and = or :, the name in any case.

    A rendering in the declared case is read by the field reader; one in
    another case (Pattern: for pattern) is the same call written loosely,
    so it is recognized, and refused, the same way.
    """
    if field_pair_head(text, 0, names) is not None:
        return True
    folded = {name.casefold(): name for name in names}
    return field_pair_head(text.casefold(), 0, folded) is not None


def _opens_as_json_call(
    text: str, names: Collection[str], *, any_quoted_key: bool
) -> bool:
    """Whether text, which starts with a brace and holds more, opens as a JSON object of a call.

    Read in one pass: an opening brace, then a key and a colon with only
    whitespace between. A quoted key (' or ") counts whatever it is when
    any_quoted_key is set, since such an object is a JSON call however it
    is spelled; otherwise, and for an unquoted key always, the key must be
    one of names written exactly, so a shell group such as "{ ls; }" does
    not open a call.
    """
    stripped = text.strip()
    # stripped starts with the brace and ends with something that is not
    # whitespace after it, so a character follows the skipped space.
    position = _skip_json_space(stripped, 1)
    quote = stripped[position]
    if quote in "\"'":
        close = stripped.find(quote, position + 1)
        if close == -1:
            return False
        if not any_quoted_key and stripped[position + 1 : close] not in names:
            return False
        position = close + 1
    else:
        end = _declared_name_end(stripped, position, names)
        if end == position:
            return False
        position = end
    position = _skip_json_space(stripped, position)
    return position < len(stripped) and stripped[position] == ":"


def _opens_with_quoted_declared_key(text: str, names: Collection[str]) -> bool:
    """Whether text starts with a declared key in quotes and a colon: a JSON object's fields without its braces."""
    quote = text[:1]
    if quote not in ('"', "'"):
        return False
    close = text.find(quote, 1)
    if close == -1 or text[1:close] not in names:
        return False
    position = _skip_json_space(text, close + 1)
    return position < len(text) and text[position] == ":"


def _opens_as_array_of_calls(text: str, names: Collection[str]) -> bool:
    """Whether text is a JSON array opening with an object keyed by a declared field."""
    if not text.startswith("["):
        return False
    position = _skip_json_space(text, 1)
    if position >= len(text) - 1 or text[position] != "{":
        return False
    return _opens_as_json_call(text[position:], names, any_quoted_key=False)


def _skip_json_space(text: str, start: int) -> int:
    position = start
    while position < len(text) and text[position] in " \t\r\n":
        position += 1
    return position


class ToolInputShape(enum.Enum):
    """What tool_input text is, read against the tool's schema.

    OBJECT is one JSON object and nothing else. BROKEN_OBJECT opens as a
    JSON object of the tool's fields but is not one JSON object with
    nothing after it, or is one the decoder refuses. FIELD_TEXT is the
    schema's fields written as field=value or field: value text. FREE_TEXT
    is anything else, a value in its own right.
    """

    OBJECT = "object"
    BROKEN_OBJECT = "broken_object"
    FIELD_TEXT = "field_text"
    FREE_TEXT = "free_text"


@dataclass(frozen=True)
class ToolInputText:
    """The classification of tool_input text.

    obj is the decoded object for OBJECT. reason says, in words the model
    reads, why a BROKEN_OBJECT is not one JSON object the tool can read:
    text follows the object, the text is not valid JSON, or the decoder
    refused the value (a repeated key, nesting too deep, a number too long,
    or literal backslashes mixed with escapes).
    """

    shape: ToolInputShape
    obj: Optional[dict[str, Any]] = None
    reason: str = ""


def read_tool_input_text(text: str, schema: Optional[type[BaseModel]]) -> ToolInputText:
    """Classify tool_input text against the tool's input schema.

    Text that starts with an opening brace (edge whitespace aside) is read
    by the core JSON decoder (read_json_value): one JSON object with only
    whitespace after it is OBJECT. It is BROKEN_OBJECT when the decoder
    refuses it (a repeated key, nesting too deep, a number too long, or
    invalid escapes beside letter escapes such as \\b, which the lenient
    read would decode while keeping the others literal), or when it does not
    decode whole and opens as a JSON call: a quoted key of any name and a
    colon (for a payload schema, StringInput, only its declared key, since
    any other object is its payload), or an unquoted declared key and a
    colon. A lone opening brace is an object that never closes, and text
    that starts with a quoted declared key and a colon (the fields without
    the braces) or a JSON array opening with an object keyed by a declared
    field are BROKEN_OBJECT too. Text that begins with a declared key, in
    any case, and = or : is FIELD_TEXT. Everything else is FREE_TEXT,
    including a brace that opens no call, such as "{ ls; }". schema None
    declares no keys.
    """
    stripped = text.strip()
    names: Collection[str] = () if schema is None else schema_key_names(schema)
    if stripped == "{":
        return ToolInputText(
            ToolInputShape.BROKEN_OBJECT,
            reason="not valid JSON: the object opens and never closes",
        )
    if stripped.startswith("{"):
        try:
            value, escapes = read_json_value(stripped)
            if escapes.mixed_within():
                raise PlannerParseError(MIXED_ESCAPES_MESSAGE, raw_output=stripped)
        except PlannerParseError as exc:
            return ToolInputText(
                ToolInputShape.BROKEN_OBJECT, reason=str(exc).rstrip(".")
            )
        except json.JSONDecodeError as exc:
            if _opens_as_json_call(
                stripped, names, any_quoted_key=not is_payload_schema(schema)
            ):
                return ToolInputText(
                    ToolInputShape.BROKEN_OBJECT, reason=_decode_error_reason(exc)
                )
        else:
            if isinstance(value, dict):
                return ToolInputText(ToolInputShape.OBJECT, obj=value)
    if _opens_with_quoted_declared_key(stripped, names):
        return ToolInputText(
            ToolInputShape.BROKEN_OBJECT,
            reason="the fields are written without the JSON object's braces",
        )
    if _opens_as_array_of_calls(stripped, names):
        return ToolInputText(
            ToolInputShape.BROKEN_OBJECT,
            reason="it is a JSON array, not one JSON object",
        )
    if _starts_with_field_rendering(stripped, names):
        return ToolInputText(ToolInputShape.FIELD_TEXT)
    return ToolInputText(ToolInputShape.FREE_TEXT)


def _decode_error_reason(exc: json.JSONDecodeError) -> str:
    """The refusal reason for a JSON call that does not decode whole."""
    if exc.msg == "Extra data":
        return "text follows the JSON object"
    return f"not valid JSON: {exception_text(exc)}"


@dataclass(frozen=True)
class KeyRefusals:
    """The keys of a tool input that its validation dropped or chose between.

    undeclared holds the dotted path of each key no model at its level
    validates by; repeated holds each pair of paths that give one field
    under two of its spellings. Both empty means every key the input holds
    reached the validated value.
    """

    undeclared: tuple[str, ...] = ()
    repeated: tuple[tuple[str, str], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.undeclared or self.repeated)


# A parent chain for a key path: (parent, key). The dotted string is built
# only for a refused key.
_Where = Optional[tuple[Any, Any]]


def _dotted(where: _Where, key: object) -> str:
    parts = [str(key)]
    while where is not None:
        where, part = where
        parts.append(str(part))
    return ".".join(reversed(parts))


def input_key_refusals(value: object, validated: object) -> KeyRefusals:
    """Compare a tool input with what validation made of it: the keys it dropped or chose between.

    value is the input as the model wrote it (dicts and lists) and
    validated the result of validating it. The two are walked side by side,
    so every dict that validated into a model is compared with the class
    validation actually chose - a nested model, a list, tuple or dict
    value's model, the member of a Union or a discriminated union, an
    Optional or Annotated one - by that class's key spellings
    (schema_key_names). A key the class does not validate by is undeclared
    unless the class accepts undeclared keys (accepts_undeclared_keys); a
    field written under two spellings is repeated. A dict validated into a
    dict (a Dict[str, X], a TypedDict) is paired key by key, and a key the
    validated dict lacks was dropped by validation, so it is undeclared
    too; a dataclass is compared with its fields. A RootModel is compared
    through its root. A set's or a lazily validated iterable's members have
    no order to pair and are not compared. The walk keeps its own stack, so
    no depth recurses, and a key's dotted path is built only when the key
    is refused.
    """
    undeclared: list[str] = []
    repeated: list[tuple[str, str]] = []
    stack: list[tuple[object, object, _Where]] = [(value, validated, None)]
    while stack:
        given, result, where = stack.pop()
        if isinstance(result, RootModel):
            stack.append((given, result.root, where))
            continue
        if isinstance(result, BaseModel) or dataclasses.is_dataclass(result):
            if not isinstance(given, dict):
                continue
            names, open_bag, attribute = _validated_keys(result)
            spelled: dict[str, object] = {}
            for key, item in given.items():
                field_name = names.get(key) if isinstance(key, str) else None
                if field_name is None:
                    if not open_bag:
                        undeclared.append(_dotted(where, key))
                    continue
                if field_name in spelled:
                    repeated.append(
                        (_dotted(where, spelled[field_name]), _dotted(where, key))
                    )
                    continue
                spelled[field_name] = key
                stack.append((item, attribute(field_name), (where, key)))
        elif isinstance(result, dict) and isinstance(given, dict):
            if len(result) == len(given):
                # Keys may be coerced (a JSON "1" to an int key); order holds.
                for (key, item), kept in zip(given.items(), result.values()):
                    stack.append((item, kept, (where, key)))
            else:
                for key, item in given.items():
                    if key in result:
                        stack.append((item, result[key], (where, key)))
                    else:
                        undeclared.append(_dotted(where, key))
        elif isinstance(result, (list, tuple)) and isinstance(given, (list, tuple)):
            if len(result) == len(given):
                for index, (item, kept) in enumerate(zip(given, result)):
                    stack.append((item, kept, (where, index)))
    return KeyRefusals(tuple(undeclared), tuple(repeated))


def _validated_keys(result: object) -> tuple[dict[str, str], bool, Any]:
    """The key spellings of a validated model or dataclass, whether it takes other keys, and its field reader."""
    if isinstance(result, BaseModel):
        model_class = type(result)
        return (
            schema_key_names(model_class),
            accepts_undeclared_keys(model_class),
            lambda name: getattr(result, name, None),
        )
    pydantic_fields = getattr(type(result), "__pydantic_fields__", None)
    names: dict[str, str] = {}
    if isinstance(pydantic_fields, dict):
        for field_name, field in pydantic_fields.items():
            names[field_name] = field_name
            for spelling in _alias_spellings(field):
                names.setdefault(spelling, field_name)
    else:
        for field in dataclasses.fields(cast(Any, result)):
            names[field.name] = field.name
    return names, False, lambda name: getattr(result, name, None)
