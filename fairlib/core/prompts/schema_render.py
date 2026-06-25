"""
Render a Pydantic tool-input schema into model-readable text.

This is the one place that turns a tool's input_schema into prose the model
can read, and it has two consumers that must agree: the prompt catalog
(ToolCatalogEntry) shows the field grammar up front, and the tool executor
echoes the same grammar - plus a concrete example - back into the observation
when it rejects a malformed call. Keeping both on these functions means the
prompt the model sees and the schema the executor enforces cannot drift apart.

The functions are pure (schema in, string out) and hold no state, so they live
at module scope rather than on a class. The render_* names are the public
surface; the leading-underscore helpers are the type-to-text machinery they
share.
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

# Container origins whose single element type is worth unwrapping into the label.
# JSON has only arrays, so all of these read as "array of <element>".
_SEQUENCE_ORIGINS = (list, tuple, set, frozenset)


def _type_label(annotation: object, _depth: int = 0) -> str:
    """A short, model-readable name for a field's type annotation.

    Optional and Union annotations (both Optional[str] and the str or None form)
    are unwrapped to their non-None members, so an optional field reads as its
    underlying type. A Literal or an Enum enumerates its allowed values, so the
    model sees the legal choices. A homogeneous sequence such as list[str] reads
    as "array of string", so the element type - and any Literal or Enum choices
    on it - reach the model instead of collapsing to a bare "array". A nested
    model is expanded one level into "object {field (type), ...}" so the model
    can see the shape it must build; deeper nesting and self-referential models
    stop at the type name to keep the line bounded. Anything else falls back to
    the type's own name.
    """
    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, types.UnionType):
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _type_label(members[0], _depth)
        if members:
            return " or ".join(_type_label(arg, _depth) for arg in members)
    if origin is Literal:
        return "one of " + ", ".join(_format_default(value) for value in get_args(annotation))
    if origin is not None:
        container = _PRIMITIVE_TYPE_LABELS.get(origin, getattr(origin, "__name__", str(origin)))
        if origin in _SEQUENCE_ORIGINS:
            elements = [arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))]
            if len(elements) == 1:
                return f"{container} of {_type_label(elements[0], _depth)}"
        return container
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return "one of " + ", ".join(_format_default(member.value) for member in annotation)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and _depth == 0:
        inner = ", ".join(
            f"{field_name} ({_type_label(field.annotation, _depth + 1)})"
            for field_name, field in annotation.model_fields.items()
        )
        return f"object {{{inner}}}" if inner else "object"
    return _PRIMITIVE_TYPE_LABELS.get(annotation, getattr(annotation, "__name__", str(annotation)))


def _format_default(value: object) -> str:
    """Render a field default the way the model should read it."""
    if isinstance(value, enum.Enum):
        # Show the value the model must emit ('normal'), not the member (Priority.NORMAL),
        # so a default reads the same way the enum's choices do.
        return _format_default(value.value)
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _field_qualifier(field: FieldInfo) -> str:
    """The type-and-requiredness clause for one schema field.

    Required fields say so; optional fields show a concrete default when they
    have one, or read as optional when the default is None or a factory.
    """
    label = _type_label(field.annotation)
    if field.is_required():
        return f"{label}, required"
    if field.default_factory is not None or field.default is None:
        return f"{label}, optional"
    return f"{label}, default {_format_default(field.default)}"


def render_schema_fields(schema: type[BaseModel]) -> str:
    """Render one indented line per input field of a Pydantic schema.

    Each line is "name (type, requiredness): description" - the type and
    requiredness from the field annotation, the description from the field. A
    schema with no fields renders a single "(no input)" line. This is the one
    description of a tool's input shape: the prompt catalog shows it up front,
    and the executor echoes it back when it rejects a malformed call, so the
    model is coached from the same source it was given.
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
    """A minimal placeholder value for a field annotation, for an example call.

    Mirrors _type_label's structure: Optional/Union picks the first concrete
    member, a Literal or Enum uses its first legal choice, a sequence becomes a
    one-element array, and a nested model becomes an example object one level
    deep. Deeper nesting collapses to a string placeholder so a self-referential
    schema cannot recurse forever. The result is structurally valid, not
    necessarily semantically meaningful.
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
        elements = [arg for arg in get_args(annotation) if arg not in (Ellipsis, type(None))]
        return [_example_value(elements[0], _depth)] if len(elements) == 1 else []
    if origin is not None:
        # dict and other generics: an empty object is the safe placeholder.
        return {}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        members = list(annotation)
        return members[0].value if members else "value"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel) and _depth < 1:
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
    """Render a minimal example tool_input JSON object for a schema.

    A weak model often does not infer from the field grammar alone that it must
    emit a JSON object; a concrete example makes the shape unambiguous. Each
    value is a placeholder - a Literal or Enum uses its first legal choice, a
    nested model becomes a nested object - so the example is structurally valid.
    """
    example = {
        field_name: _example_value(field.annotation)
        for field_name, field in schema.model_fields.items()
    }
    return json.dumps(example)


def render_schema_hint(schema: type[BaseModel]) -> str:
    """The correction block for a rejected tool call: field spec plus an example.

    The field lines say what each field is; the example line says the literal
    JSON shape to emit. A capable model needs only the fields; a weak one that
    did not realize it must produce JSON is shown the shape outright. This is
    what the agent loop echoes back into the observation on a validation error.
    """
    if not schema.model_fields:
        return render_schema_fields(schema)
    return f"{render_schema_fields(schema)}\n    Example call: {render_schema_example(schema)}"
