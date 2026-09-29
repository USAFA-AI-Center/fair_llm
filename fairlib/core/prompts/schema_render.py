"""Render a Pydantic tool-input schema into model-readable text.

The prompt catalog and the executor's validation-error observation both use
these functions, so the model is coached from the same field grammar the
executor enforces.
"""

from __future__ import annotations

import enum
import json
import types
from collections.abc import Collection
from typing import Literal, Optional, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

__all__ = [
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "render_text_input_hint",
    "FIELD_KEY_PADDING",
    "FIELD_PAIR_SIGNS",
    "schema_key_names",
    "identifier_end",
    "field_pair_head",
    "starts_with_field_rendering",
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
        inner = ", ".join(
            f"{field_name} ({_type_label(field.annotation, _depth + 1)})"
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
    """Render one indented "name (type, requiredness): description" line per schema field.

    A schema with no fields renders a single "(no input)" line.
    """
    fields = schema.model_fields
    if not fields:
        return f"{_HINT_INDENT}(no input)"
    lines = []
    for field_name, field in fields.items():
        description = field.description or "no description"
        lines.append(
            f"{_HINT_INDENT}{field_name} ({_field_qualifier(field)}): {description}"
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
    number meets the field's bounds.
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
        return {
            field_name: _example_value(inner.annotation, field_name, inner, _depth + 1)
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
    concrete default is left out: any value there would be invented.
    """
    example = {}
    for field_name, field in schema.model_fields.items():
        if field.is_required():
            example[field_name] = _example_value(field.annotation, field_name, field)
        elif _has_concrete_default(field):
            example[field_name] = _default_example(field.default)
    return json.dumps(example)


def render_schema_hint(schema: type[BaseModel]) -> str:
    """The field lines plus an example call, as the tool catalog and the validation-error observation both show them."""
    if not schema.model_fields:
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


def schema_key_names(schema: type[BaseModel]) -> dict[str, str]:
    """Map every name a field can be written under (its name and its alias) to the field name."""
    names: dict[str, str] = {}
    for field_name, field in schema.model_fields.items():
        names[field_name] = field_name
        if isinstance(field.alias, str) and field.alias:
            names[field.alias] = field_name
    return names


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


def field_pair_head(
    text: str, start: int, names: Collection[str]
) -> Optional[tuple[str, int]]:
    """Read "NAME [spaces] SIGN" at start: the name as written and the index after the sign.

    NAME is an ASCII identifier matched exactly (case included) against
    names; only spaces or tabs may sit between it and the = or : sign.
    None when text at start is not such a head.
    """
    end = identifier_end(text, start)
    if end == start:
        return None
    key = text[start:end]
    if key not in names:
        return None
    position = end
    while position < len(text) and text[position] in FIELD_KEY_PADDING:
        position += 1
    if position >= len(text) or text[position] not in FIELD_PAIR_SIGNS:
        return None
    return key, position + 1


def starts_with_field_rendering(text: str, names: Collection[str]) -> bool:
    """Whether text begins, at its first character, with a name from names and = or :."""
    return field_pair_head(text, 0, names) is not None
