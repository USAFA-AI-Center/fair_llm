"""Render a Pydantic tool-input schema into model-readable text.

The prompt catalog and the executor's validation-error observation both use
these functions, so the model is coached from the same field grammar the
executor enforces.
"""

from __future__ import annotations

import enum
import json
import types
from typing import Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

__all__ = [
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
]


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
        return "    (no input)"
    lines = []
    for field_name, field in fields.items():
        description = field.description or "no description"
        lines.append(f"    {field_name} ({_field_qualifier(field)}): {description}")
    return "\n".join(lines)


def _example_value(annotation: object, _depth: int = 0) -> object:
    """A structurally valid placeholder value for a field annotation.

    Mirrors _type_label: first Union member, first Literal or Enum choice, a
    one-element array, or a nested example object one level deep.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if members:
            return _example_value(members[0], _depth)
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else "value"
    if origin in _SEQUENCE_ORIGINS:
        elements = [
            arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))
        ]
        return [_example_value(elements[0], _depth)] if len(elements) == 1 else []
    if origin is not None:
        # dict and other generics
        return {}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        members = list(annotation)
        return members[0].value if members else "value"
    if (
        isinstance(annotation, type)
        and issubclass(annotation, BaseModel)
        and _depth < 1
    ):
        return {
            field_name: _example_value(field.annotation, _depth + 1)
            for field_name, field in annotation.model_fields.items()
        }
    if annotation is bool:
        return True
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    return "text" if annotation is str else "value"


def render_schema_example(schema: type[BaseModel]) -> str:
    """Render a minimal example tool_input JSON object so a weak model sees the exact shape to emit."""
    example = {
        field_name: _example_value(field.annotation)
        for field_name, field in schema.model_fields.items()
    }
    return json.dumps(example)


def render_schema_hint(schema: type[BaseModel]) -> str:
    """The correction block echoed back on a validation error: the field lines plus an example call."""
    if not schema.model_fields:
        return render_schema_fields(schema)
    return f"{render_schema_fields(schema)}\n    Example call: {render_schema_example(schema)}"
