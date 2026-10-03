"""Render a tool's input schema into model-readable text, and read it back.

The prompt catalog and the executor's validation-error observation both use
these functions, so the model is coached from the same field grammar the
executor enforces. Every rendering is read from the tool's input JSON
Schema (fairlib.core.tool_input_schema.input_json_schema), the schema the
executor compares a tool input's keys with, so a field is always named by
its wire key, the key validation reads. The inverse half reads tool_input
text against a schema: read_tool_input_text is the one classifier the
executor and the text planners share, and the field-pair grammar below it
is the one the planners' field reader uses. A batching planner's catalog
also states each tool's declared side effect and the schedule it implies,
rendered here from SideEffect.parallel_safe.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.interfaces.tools import SideEffect, is_payload_schema
from fairlib.core.json_utils import (
    MAX_QUOTED_KEY_CHARS,
    MIXED_ESCAPES_MESSAGE,
    json_string_literal_text,
    read_json_value,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    type_name,
)
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    is_json_text,
    resolve_ref,
)

__all__ = [
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "render_side_effect_hint",
    "render_scheduling_rule",
    "undeclared_keys_message",
    "input_errors_message",
    "example_placeholder",
    "FIELD_KEY_PADDING",
    "FIELD_PAIR_SIGNS",
    "ToolInputShape",
    "ToolInputText",
    "read_tool_input_text",
    "identifier_end",
    "field_pair_head",
]

# The indent of every hint line under a catalog entry's summary line.
_HINT_INDENT = "    "

# The deepest nested object an example call spells out below the fields a
# tool's input names directly; a deeper one (a recursive model's) is left
# out of the example or shown empty.
_EXAMPLE_DEPTH = 8

# A markdown code fence: three backticks.
_FENCE = "`" * 3


class _Schema:
    """A tool's input JSON Schema with its definitions, for the renderers."""

    def __init__(self, schema: object) -> None:
        root = input_json_schema(schema)
        defs = root.get("$defs")
        self.defs: Mapping[str, Any] = defs if isinstance(defs, dict) else {}
        properties = root.get("properties")
        self.properties: Mapping[str, Any] = (
            properties if isinstance(properties, dict) else {}
        )
        self.required: frozenset[str] = frozenset(input_schema_required(schema))

    def resolve(self, node: object) -> tuple[dict[str, Any], Optional[str]]:
        """node with its $ref followed, and the definition's name; a schema that is not an object reads as {} (any value)."""
        resolved, name = resolve_ref(node, self.defs)
        return (resolved if isinstance(resolved, dict) else {}), name

    def members(self, node: Mapping[str, Any]) -> Optional[list[object]]:
        """A union's members other than null, unresolved, or None when node is no union."""
        union = node.get("anyOf", node.get("oneOf"))
        if not isinstance(union, list):
            return None
        return [
            member for member in union if self.resolve(member)[0].get("type") != "null"
        ]


def _json_type(node: Mapping[str, Any]) -> Optional[str]:
    declared = node.get("type")
    return declared if isinstance(declared, str) else None


def _choices(node: Mapping[str, Any]) -> Optional[list[object]]:
    """The values a node allows when it fixes them (const or enum), else None."""
    if "const" in node:
        return [node["const"]]
    values = node.get("enum")
    return list(values) if isinstance(values, list) else None


def _type_label(
    schema: _Schema, raw: object, depth: int = 0, on_path: frozenset[str] = frozenset()
) -> str:
    """A short, model-readable name for a property's type.

    A union reads as its members other than null joined by "or", a fixed set
    of values (a Literal or an Enum) lists them, an array of one item type
    reads as "array of <item>", and an object with named properties expands
    one level into "object {key (type), ...}"; deeper it reads as its
    title. A map reads as "object", a JSON string field as "string", and a
    schema that allows any value as "any". A definition met again inside
    itself (a recursive type) reads as its title, or its name.
    """
    node, name = schema.resolve(raw)
    if name is not None:
        if name in on_path:
            title = node.get("title")
            return title if isinstance(title, str) and title else name
        on_path = on_path | {name}
    members = schema.members(node)
    if members is not None:
        if members:
            return " or ".join(
                _type_label(schema, member, depth, on_path) for member in members
            )
        return "null"
    choices = _choices(node)
    if choices is not None:
        return "one of " + ", ".join(_format_default(value) for value in choices)
    kind = _json_type(node)
    if is_json_text(node):
        return "string"
    if kind == "array":
        items = node.get("items")
        if "prefixItems" not in node and isinstance(items, dict) and items:
            return f"array of {_type_label(schema, items, depth, on_path)}"
        return "array"
    properties = node.get("properties")
    if isinstance(properties, dict):
        if depth > 0:
            title = node.get("title")
            return title if isinstance(title, str) and title else "object"
        inner = ", ".join(
            f"{key} ({_type_label(schema, value, depth + 1, on_path)})"
            for key, value in properties.items()
        )
        return f"object {{{inner}}}" if inner else "object"
    if kind is not None:
        return kind
    return "any"


def _format_default(value: object) -> str:
    """Render a JSON default or allowed value the way the model should read it."""
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _field_qualifier(schema: _Schema, key: str, raw: Mapping[str, Any]) -> str:
    """The type-and-requiredness clause for one property: required, a concrete default, or optional."""
    label = _type_label(schema, raw)
    if key in schema.required:
        return f"{label}, required"
    if raw.get("default") is None:
        return f"{label}, optional"
    return f"{label}, default {_format_default(raw['default'])}"


def render_schema_fields(schema: object) -> str:
    """Render one indented "key (type, requiredness): description" line per input property.

    Each line names the property by its wire key, in declaration order. A
    schema with no properties renders a single "(no input)" line.

    Raises:
        ConfigurationError: when the schema has no input JSON Schema
            (input_json_schema).
    """
    read = _Schema(schema)
    if not read.properties:
        return f"{_HINT_INDENT}(no input)"
    lines = []
    for key, value in read.properties.items():
        raw = value if isinstance(value, dict) else {}
        described = raw.get("description")
        description = described if isinstance(described, str) and described else None
        lines.append(
            f"{_HINT_INDENT}{key} ({_field_qualifier(read, key, raw)}): "
            f"{description or 'no description'}"
        )
    return "\n".join(lines)


def _numeric_example(node: Mapping[str, Any], integer: bool) -> object:
    """A placeholder number that meets the node's minimum and maximum bounds.

    Zero when it fits; otherwise one step inside the lower bound, then one
    step inside the upper bound, then the midpoint of the range.
    """
    lower: float | None = None
    upper: float | None = None
    lower_open = upper_open = False
    for keyword in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"):
        value = node.get(keyword)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if keyword in ("minimum", "exclusiveMinimum"):
            lower, lower_open = value, keyword == "exclusiveMinimum"
        else:
            upper, upper_open = value, keyword == "exclusiveMaximum"

    def fits(candidate: float) -> bool:
        if lower is not None and (
            candidate < lower or (lower_open and candidate == lower)
        ):
            return False
        return upper is None or not (
            candidate > upper or (upper_open and candidate == upper)
        )

    step = 1 if integer else 1.0
    candidates: list[float] = [0]
    if lower is not None:
        candidates.append(lower + step if lower_open else lower)
    if upper is not None:
        candidates.append(upper - step if upper_open else upper)
    if lower is not None and upper is not None:
        candidates.append((lower + upper) / 2)
    chosen = next((c for c in candidates if fits(c)), candidates[0])
    return int(chosen) if integer else float(chosen)


def _example_value(
    schema: _Schema,
    raw: object,
    slot: str,
    depth: int = 0,
    on_path: frozenset[str] = frozenset(),
) -> object:
    """A structurally valid placeholder value for a property's schema.

    Mirrors _type_label: the first union member, the first allowed value, a
    one-item array (one item per position for a fixed tuple), and an object
    one level down with every property; deeper, an object shows its required
    properties. A string reads as its property's key in brackets, the slot
    the model fills in, a number meets its bounds, and a JSON string field
    holds its content's example as JSON text. A definition met again inside
    itself (a recursive type) is an empty array or object, by its type or
    its first union member's, or the slot.
    """
    node, name = schema.resolve(raw)
    if name is not None:
        if name in on_path:
            members = schema.members(node)
            shown = schema.resolve(members[0])[0] if members else node
            kind = _json_type(shown)
            if kind == "array":
                return []
            if kind == "object":
                return {}
            return example_placeholder(slot)
        on_path = on_path | {name}
    members = schema.members(node)
    if members is not None:
        return (
            _example_value(schema, members[0], slot, depth, on_path)
            if members
            else None
        )
    choices = _choices(node)
    if choices is not None:
        return choices[0] if choices else example_placeholder(slot)
    if is_json_text(node):
        content = node.get("contentSchema")
        if content is None:
            return example_placeholder(slot)
        return json.dumps(_example_value(schema, content, slot, depth, on_path))
    kind = _json_type(node)
    if kind == "array":
        leading = node.get("prefixItems")
        if isinstance(leading, list):
            return [
                _example_value(schema, item, slot, depth, on_path) for item in leading
            ]
        items = node.get("items")
        if isinstance(items, dict) and items:
            return [_example_value(schema, items, slot, depth, on_path)]
        return []
    properties = node.get("properties")
    if isinstance(properties, dict):
        if depth > _EXAMPLE_DEPTH:
            return {}
        required = node.get("required")
        shown = (
            properties
            if depth < 1
            else {
                key: value
                for key, value in properties.items()
                if isinstance(required, list) and key in required
            }
        )
        return {
            key: _example_value(schema, value, key, depth + 1, on_path)
            for key, value in shown.items()
        }
    if kind == "object":
        return {}
    if kind == "boolean":
        return True
    if kind in ("integer", "number"):
        return _numeric_example(node, kind == "integer")
    if kind == "null":
        return None
    return example_placeholder(slot)


def example_placeholder(slot: str) -> str:
    """The text an Example call writes for a value the model fills in: the slot's key in brackets."""
    return f"[{slot}]"


def render_schema_example(schema: object) -> str:
    """Render a minimal example tool_input JSON object so a weak model sees the exact shape to emit.

    Every required property appears with a placeholder, and every optional
    property with a concrete default appears at that default, so copying the
    example changes nothing the tool would otherwise do. An optional
    property with no concrete default is left out: any value there would be
    invented. Each property is keyed by its wire key, so the schema accepts
    the example as written.

    Raises:
        ConfigurationError: as render_schema_fields.
    """
    read = _Schema(schema)
    example: dict[str, object] = {}
    for key, raw in read.properties.items():
        if key in read.required:
            example[key] = _example_value(read, raw, key)
        elif isinstance(raw, dict) and raw.get("default") is not None:
            example[key] = raw["default"]
    return json.dumps(example)


def render_schema_hint(schema: object) -> str:
    """The field lines plus an example call, as the tool catalog and the validation-error observation both show them.

    A schema with no fields shows the empty call {} when it is closed (its
    input JSON Schema states additionalProperties false), so every tool the
    model calls has an example to copy. A schema with no fields that allows
    any key shows no example call: {} would teach it to send nothing.

    Raises:
        ConfigurationError: as render_schema_fields.
    """
    if not input_schema_keys(schema):
        fields = render_schema_fields(schema)
        if input_json_schema(schema).get("additionalProperties") is False:
            return f"{fields}\n{_HINT_INDENT}Example call: {{}}"
        return fields
    return (
        f"{render_schema_fields(schema)}\n"
        f"{_HINT_INDENT}Example call: {render_schema_example(schema)}"
    )


def render_side_effect_hint(side_effect: SideEffect, parallel_read_only: bool) -> str:
    """The catalog line that states a tool's declared side effect and whether its calls run alongside others.

    A call may run at the same time as adjacent calls only when its side
    effect is parallel_safe and the setting tool_dispatch.parallel_read_only
    is on, the rule AbstractToolExecutor states; every other call runs alone.

    Raises:
        ConfigurationError: When side_effect is not a SideEffect member.
    """
    if not exact_isinstance(side_effect, SideEffect):
        raise ConfigurationError(
            f"A catalog effect line needs a SideEffect member, not {type_name(side_effect)}."
        )
    if side_effect.parallel_safe and parallel_read_only:
        schedule = "may run at the same time as adjacent calls."
    else:
        schedule = "runs alone."
    return f"{_HINT_INDENT}Effect: {side_effect.value}; {schedule}"


def render_scheduling_rule(parallel_read_only: bool) -> str:
    """The one sentence a batching planner's catalog opens with: which calls of a turn run together.

    The side effects it names are exactly the parallel_safe members, so the
    sentence follows the enum; with tool_dispatch.parallel_read_only off
    every call runs alone.
    """
    if not parallel_read_only:
        return "Calls run one at a time, in the order you list them."
    names = [member.value for member in SideEffect if member.parallel_safe]
    together = (
        names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"
    )
    return (
        "Calls run in the order you list them; adjacent calls to tools whose "
        f"effect is {together} run at the same time, and every other call runs "
        "alone."
    )


# How many refused keys a refusal names before it counts the rest.
_KEYS_NAMED = 8


def undeclared_keys_message(
    tool_name: str, paths: Sequence[str], *, unread: bool = False
) -> str:
    """The refusal of a tool input holding keys its schema does not declare (pydantic's extra_forbidden).

    Each key path is the model's text, so it is quoted and bounded to
    MAX_QUOTED_KEY_CHARS; the first few are named and the rest counted.
    unread states that errors were left unread, so the count is a lower
    bound.
    """
    named = ", ".join(
        repr(bounded(path, MAX_QUOTED_KEY_CHARS)) for path in paths[:_KEYS_NAMED]
    )
    return (
        f"Input for tool '{tool_name}' has keys the tool does not declare: "
        f"{named}{_more(len(paths), unread, ' and')}; send only the fields "
        "below, each under the key shown."
    )


def _more(count: int, unread: bool, joiner: str) -> str:
    """The tail that counts what a refusal does not name; at least, when errors were left unread."""
    rest = count - _KEYS_NAMED
    if rest > 0:
        return f"{joiner} {'at least ' if unread else ''}{rest} more"
    return f"{joiner} more not read" if unread else ""


# The longest pydantic error message a refusal quotes for one error.
_ERROR_TEXT_CHARS = 200

# The most pydantic errors a refusal reads. Nested unions make pydantic
# report every member's errors at every level, so their count can grow with
# the depth of the input; the refusal is written from the first ones.
_ERRORS_READ = 10000

# The pydantic error types that mean a key the schema does not declare: a
# model or TypedDict level's, and a dataclass's.
_UNDECLARED_KEY_ERRORS = frozenset({"extra_forbidden", "unexpected_keyword_argument"})

# The pydantic error types whose message carries text read from the input
# (a parser's own error text, the tag the input named, an offset it held),
# pydantic_core's and those pydantic's own validators raise. A refusal
# writes each from its type and the schema's context alone.
_TYPE_MESSAGES = {
    "uuid_parsing": "Input should be a valid UUID",
    "url_parsing": "Input should be a valid URL",
    "url_syntax_violation": "Input should be a URL of strict syntax",
    "json_invalid": "Invalid JSON",
    "date_parsing": "Input should be a valid date",
    "date_from_datetime_parsing": "Input should be a valid date or datetime",
    "datetime_parsing": "Input should be a valid datetime",
    "datetime_from_date_parsing": "Input should be a valid datetime or date",
    "datetime_object_invalid": "Input should be a valid datetime object",
    "time_parsing": "Input should be in a valid time format",
    "time_delta_parsing": "Input should be a valid timedelta",
    "timezone_offset": "Input should have the timezone offset the schema requires",
    "bytes_invalid_encoding": "Input should be validly encoded data",
    "get_attribute_error": "An attribute of the input could not be read",
    "iteration_error": "The input could not be iterated",
    "mapping_type": "Input should be a valid mapping",
    "no_such_attribute": "The input names an attribute the object does not have",
    "zoneinfo_str": "Input should be a valid IANA time zone name",
    "import_error": "Input should be an importable Python path",
    "byte_size_unit": "Input should name a byte unit",
    "base64_decode": "Input should be valid base64 data",
}

# pydantic's email check raises the value_error type, which an adopter's own
# validator shares, with the email library's reason after this prefix; the
# reason can quote the address, so the refusal states the prefix alone.
_EMAIL_MESSAGE = "value is not a valid email address"


def input_errors_message(
    tool_name: str, schema: object, errors: Sequence[Mapping[str, Any]]
) -> str:
    """The refusal of a tool input pydantic refused, written from its errors with no input value in it.

    errors is pydantic's error list read without input values or URLs
    (ValidationError.errors(include_input=False, include_url=False)). The
    text names the paths and keys of the input, never a value it holds: a
    pydantic message whose text carries something read from the input (a
    parser's error, the tag a discriminated union read) is written from the
    error's type and the schema's context instead (_error_text). The message
    of an adopter's own validator (a value_error or assertion_error, or an
    error type pydantic does not define) is that validator's text, quoted
    as it wrote it. Each error's loc is read against the schema's input JSON
    Schema: a segment at a union position is the label of a member, not a
    key, and is dropped, so a path is the dotted keys and indexes the model
    wrote. Of a union's members, the one with the fewest errors is reported
    (each of them on a tie). At most the first _ERRORS_READ errors are read,
    and a count past them is stated as a lower bound. When any error is an
    undeclared key (extra_forbidden, or unexpected_keyword_argument for a
    dataclass), the refusal is undeclared_keys_message naming those paths;
    otherwise it names each error's path and message, bounded, the first
    few named and the rest counted.

    Raises:
        ConfigurationError: as input_json_schema.
    """
    root = input_json_schema(schema)
    defs = root.get("$defs")
    reader = _LocReader(defs if exact_isinstance(defs, dict) else {})
    unread = len(errors) > _ERRORS_READ
    numbered = [
        (_error_loc(error), (order, error))
        for order, error in enumerate(errors[:_ERRORS_READ])
    ]
    chosen = sorted(reader.select(numbered, [root], 0, ()), key=lambda item: item[1][0])
    # Ordered sets: each path or line once, in pydantic's order.
    undeclared: dict[str, None] = {}
    others: dict[str, None] = {}
    for path, (_, error) in chosen:
        dotted = ".".join(path)
        if error.get("type") in _UNDECLARED_KEY_ERRORS:
            undeclared[dotted] = None
        elif not undeclared:
            text = bounded(_error_text(error), _ERROR_TEXT_CHARS)
            quoted = repr(bounded(dotted, MAX_QUOTED_KEY_CHARS))
            others[f"{quoted}: {text}" if dotted else text] = None
    if undeclared:
        return undeclared_keys_message(tool_name, list(undeclared), unread=unread)
    lines = list(others)
    listed = "; ".join(lines[:_KEYS_NAMED]) + _more(len(lines), unread, "; and")
    name = _class_label(schema)
    return f"Input for tool '{tool_name}' did not match its schema {name}: {listed}"


def _error_text(error: Mapping[str, Any]) -> str:
    """One pydantic error's message, with nothing in it read from the input.

    A type whose message carries input text is written from _TYPE_MESSAGES;
    a discriminated union's tag error names the expected tags, not the one
    read; pydantic's email check is stated without its reason. An empty
    message is named by the error's type.
    """
    kind = error.get("type")
    kind_text = exact_str(kind) if exact_isinstance(kind, str) else type_name(kind)
    if kind_text == "union_tag_invalid":
        context = error.get("ctx")
        expected = (
            dict.get(context, "expected_tags")
            if exact_isinstance(context, dict)
            else None
        )
        if exact_isinstance(expected, str):
            return (
                "Input tag does not match any of the expected tags: "
                f"{exact_str(expected)}"
            )
        return "Input tag does not match any of the expected tags"
    fixed = _TYPE_MESSAGES.get(kind_text)
    if fixed is not None:
        return fixed
    message = error.get("msg")
    text = exact_str(message) if exact_isinstance(message, str) else ""
    if kind_text == "value_error" and text.startswith(_EMAIL_MESSAGE):
        return _EMAIL_MESSAGE
    return text or f"failed the check {kind_text!r}"


def _class_label(schema: object) -> str:
    """A schema class's name as exact text, or its type's name when it is no class."""
    if not exact_isinstance(schema, type):
        return type_name(schema)
    try:
        return exact_str(schema.__name__)
    except Exception:  # a class whose name cannot be read is named by its kind
        return "input_schema"


def _error_loc(error: Mapping[str, Any]) -> tuple[object, ...]:
    loc = error.get("loc")
    return tuple(loc) if exact_isinstance(loc, tuple) else ()


def _loc_segment(segment: object) -> str:
    """A loc segment as path text: a key as it is, an index as its digits."""
    if exact_isinstance(segment, str):
        return str.__str__(segment)
    if type(segment) is int:
        return str(segment)
    return type_name(segment)


def _segment_key(segment: object) -> object:
    """A loc segment as a key that tells a key from an index ("1" from 1)."""
    return (type(segment) is int, _loc_segment(segment))


def _distinct(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """nodes with each schema node once, in order."""
    seen: set[int] = set()
    kept: list[dict[str, Any]] = []
    for node in nodes:
        if id(node) not in seen:
            seen.add(id(node))
            kept.append(node)
    return kept


class _LocReader:
    """Reads pydantic error locs against an input JSON Schema, dropping union member labels."""

    def __init__(self, defs: Mapping[str, Any]) -> None:
        self._defs = defs
        # The union members of each node read so far, by the node's id (the
        # schema is held for the whole read, so an id is never reused).
        self._unions: dict[int, Optional[list[dict[str, Any]]]] = {}
        self._steps: dict[tuple[tuple[int, ...], object], list[dict[str, Any]]] = {}

    def _resolved(self, node: object) -> Optional[dict[str, Any]]:
        """node with its references followed, a JSON text field read as its content, and an optional read as the one schema it makes optional."""
        for _ in range(len(self._defs) + 2):
            resolved, _ = resolve_ref(node, self._defs)
            if not exact_isinstance(resolved, dict):
                return None
            content = resolved.get("contentSchema")
            if is_json_text(resolved) and exact_isinstance(content, dict):
                # A JSON text field's errors are located inside its content.
                node = content
                continue
            choices = resolved.get("anyOf", resolved.get("oneOf"))
            if exact_isinstance(choices, list):
                kept = [
                    choice
                    for choice in choices
                    if not (
                        exact_isinstance(choice, dict) and choice.get("type") == "null"
                    )
                ]
                if len(kept) == 1:
                    # An optional is validated as its one schema, with no
                    # member label in its errors' locs.
                    node = kept[0]
                    continue
            return resolved
        return None

    def _members(
        self, nodes: Sequence[dict[str, Any]]
    ) -> Optional[list[dict[str, Any]]]:
        """The non-null members of the unions at this position, or None when no node is a union of two or more."""
        found: list[dict[str, Any]] = []
        union = False
        for node in nodes:
            members = self._union_of(node)
            if members is not None:
                union = True
                found.extend(members)
        return _distinct(found) if union else None

    def _union_of(self, node: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
        """A node's non-null union members when it has two or more, else None."""
        if id(node) in self._unions:
            return self._unions[id(node)]
        choices = node.get("anyOf", node.get("oneOf"))
        members: Optional[list[dict[str, Any]]] = None
        if exact_isinstance(choices, list):
            listed = [
                member
                for member in (self._resolved(choice) for choice in choices)
                if member is not None and member.get("type") != "null"
            ]
            members = listed if len(listed) > 1 else None
        self._unions[id(node)] = members
        return members

    def _children(
        self, nodes: Sequence[dict[str, Any]], segment: object
    ) -> list[dict[str, Any]]:
        """The schema nodes a loc segment leads to from nodes."""
        step = (tuple(id(node) for node in nodes), _segment_key(segment))
        known = self._steps.get(step)
        if known is not None:
            return known
        found: list[dict[str, Any]] = []
        for node in nodes:
            for target in self._union_of(node) or [node]:
                child: object = None
                properties = target.get("properties")
                if exact_isinstance(segment, str) and exact_isinstance(
                    properties, dict
                ):
                    child = properties.get(segment)
                if child is None and exact_isinstance(segment, int):
                    prefix = target.get("prefixItems")
                    if exact_isinstance(prefix, list) and 0 <= segment < len(prefix):
                        child = prefix[segment]
                    else:
                        child = target.get("items")
                if child is None and exact_isinstance(segment, str):
                    child = target.get("additionalProperties")
                resolved = self._resolved(child)
                if resolved is not None:
                    found.append(resolved)
        found = _distinct(found)
        self._steps[step] = found
        return found

    def select(
        self,
        errors: list[tuple[tuple[object, ...], Any]],
        nodes: list[dict[str, Any]],
        index: int,
        path: tuple[str, ...],
    ) -> list[tuple[tuple[str, ...], Any]]:
        """Each error with its label-free path, keeping at every union the member whose errors, so chosen, are fewest.

        errors pairs each loc with what the caller wants back for it; the
        result pairs that with the path, in no particular order. A member's
        errors are counted after the unions inside it are chosen, so a
        member is judged by what it would report. The read keeps its own
        stack, so a deep loc never recurses.
        """
        root = _LocStep(errors, [self._resolved(node) for node in nodes], index, path)
        stack = [root]
        while stack:
            step = stack[-1]
            if step.children is None:
                self._expand(step)
                stack.extend(step.children or ())
                continue
            stack.pop()
            kept = step.children
            if step.union and kept:
                fewest = min(len(child.result) for child in kept)
                kept = [child for child in kept if len(child.result) == fewest]
            step.result = step.direct + [
                item for child in kept for item in child.result
            ]
        return root.result

    def _expand(self, step: "_LocStep") -> None:
        """Split a step's errors by their next loc segment into the steps under it."""
        current = [node for node in step.nodes if node is not None]
        members = self._members(current)
        groups: dict[object, list[tuple[tuple[object, ...], Any]]] = {}
        for loc, error in step.errors:
            if len(loc) <= step.position:
                step.direct.append((step.path, error))
            else:
                groups.setdefault(loc[step.position], []).append((loc, error))
        if members is not None:
            step.union = True
            step.children = [
                _LocStep(items, list(members), step.position + 1, step.path)
                for items in groups.values()
            ]
            return
        step.children = [
            _LocStep(
                items,
                list(self._children(current, segment)),
                step.position + 1,
                step.path + (_loc_segment(segment),),
            )
            for segment, items in groups.items()
        ]


class _LocStep:
    """One position of the loc read: the errors that reach it, the schema nodes there, and what it reports."""

    def __init__(
        self,
        errors: list[tuple[tuple[object, ...], Any]],
        nodes: list[Optional[dict[str, Any]]],
        position: int,
        path: tuple[str, ...],
    ) -> None:
        self.errors = errors
        self.nodes = nodes
        self.position = position
        self.path = path
        self.union = False
        self.children: Optional[list["_LocStep"]] = None
        self.direct: list[tuple[tuple[str, ...], Any]] = []
        self.result: list[tuple[tuple[str, ...], Any]] = []


# The inverse of the renderings above: recognizing a schema's fields written
# as text. The executor refuses such text and the text planners read it, so
# both answer from this one grammar.

# Characters allowed between a field name and its = or : sign.
FIELD_KEY_PADDING = frozenset(" \t")
FIELD_PAIR_SIGNS = frozenset("=:")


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
    nothing after it, or is one the decoder refuses. FENCED is wrapped in a
    markdown code fence. TEXT_LITERAL is exactly one JSON string literal.
    FIELD_TEXT is the schema's fields written as field=value or field:
    value text. FREE_TEXT is anything else, a value in its own right.
    """

    OBJECT = "object"
    BROKEN_OBJECT = "broken_object"
    FENCED = "fenced"
    TEXT_LITERAL = "text_literal"
    FIELD_TEXT = "field_text"
    FREE_TEXT = "free_text"


@dataclass(frozen=True)
class ToolInputText:
    """The classification of tool_input text.

    obj is the decoded object for OBJECT, and text the decoded string for
    TEXT_LITERAL. reason says, in words the model reads, why a
    BROKEN_OBJECT is not one JSON object the tool can read: text follows
    the object, the text is not valid JSON, or the decoder refused the
    value (a repeated key, nesting too deep, a number too long, or literal
    backslashes mixed with escapes).
    """

    shape: ToolInputShape
    obj: Optional[dict[str, Any]] = None
    reason: str = ""
    text: str = ""


def read_tool_input_text(text: str, schema: Optional[object]) -> ToolInputText:
    """Classify tool_input text against the tool's input schema.

    Text that starts with three backticks (edge whitespace aside) is FENCED,
    whatever follows them: the fence is the model's layout, never a value's.
    Text that starts with an opening brace is read by the core JSON decoder
    (read_json_value): one JSON object with only whitespace after it is
    OBJECT. It is BROKEN_OBJECT when the decoder refuses it (a repeated
    key, nesting too deep, a number too long, or invalid escapes beside
    letter escapes such as \\b, which the lenient read would decode while
    keeping the others literal), or when it does not decode whole and opens
    as a JSON call: a quoted key of any name and a colon (for a payload
    schema, StringInput, only its declared key, since any other object is
    its payload), or an unquoted declared key and a colon. A lone opening
    brace is an object that never closes, and text that starts with a
    quoted declared key and a colon (the fields without the braces) or a
    JSON array opening with an object keyed by a declared field are
    BROKEN_OBJECT too. Text that is exactly one JSON string literal
    (json_string_literal_text) is TEXT_LITERAL, its decoded value in text.
    Text that begins with a declared key, in any case, and = or : is
    FIELD_TEXT. Everything else is FREE_TEXT, including a brace that opens
    no call, such as "{ ls; }". The declared keys are the schema's wire
    keys (input_schema_keys); schema None declares none.
    """
    stripped = text.strip()
    if stripped.startswith(_FENCE):
        return ToolInputText(ToolInputShape.FENCED)
    names: Collection[str] = () if schema is None else input_schema_keys(schema)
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
            if exact_isinstance(value, dict):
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
    literal = json_string_literal_text(stripped)
    if literal is not None:
        return ToolInputText(ToolInputShape.TEXT_LITERAL, text=literal)
    if _starts_with_field_rendering(stripped, names):
        return ToolInputText(ToolInputShape.FIELD_TEXT)
    return ToolInputText(ToolInputShape.FREE_TEXT)


def _decode_error_reason(exc: json.JSONDecodeError) -> str:
    """The refusal reason for a JSON call that does not decode whole."""
    if exc.msg == "Extra data":
        return "text follows the JSON object"
    return f"not valid JSON: {exception_text(exc)}"
