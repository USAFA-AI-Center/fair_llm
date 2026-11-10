# <NOT_REVIEWED>
# fairlib/core/prompts/schema_render.py
"""Render a tool's input schema into model-readable text.

The prompt catalog and the executor's validation-error observation both use
these functions, so the model is coached from the same field grammar the
executor enforces. Every rendering is read from the tool's input JSON
Schema (fairlib.core.tool_input_schema.input_json_schema), the schema the
executor compares a tool input's keys with, so a field is always named by
its wire key, the key validation reads. A batching planner's catalog
also states each tool's declared side effect and the schedule it implies,
rendered here from SideEffect.parallel_safe.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Callable, Optional

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.json_utils import (
    MAX_QUOTED_KEY_CHARS,
)
from fairlib.core.limits import (
    bounded,
    checked,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.tool_input_schema import (
    UnlistedKeysInput,
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    is_json_text,
    resolve_ref,
)
from fairlib.core.types import SideEffect

__all__ = [
    "render_schema_fields",
    "render_schema_example",
    "render_schema_hint",
    "render_side_effect_hint",
    "render_scheduling_rule",
    "undeclared_keys_message",
    "input_errors_message",
    "example_placeholder",
    "NO_FIELDS_CLOSED_LINE",
]

# The indent of every hint line under a catalog entry's summary line.
_HINT_INDENT = "    "

# The field line of a schema with no fields. Closed: the tool takes exactly
# the empty object. Open: the schema allows other keys and defines none.
# Unlisted: the input model is an UnlistedKeysInput, so the tool declared
# keys the model does not list.
NO_FIELDS_CLOSED_LINE = (
    f"{_HINT_INDENT}Input: none; send the empty object {{}} as its tool_input."
)
NO_FIELDS_OPEN_LINE = f"{_HINT_INDENT}Input: the tool did not define fields."
NO_FIELDS_UNLISTED_LINE = (
    f"{_HINT_INDENT}Input: the tool declared fields that are not listed here."
)

# The deepest nested object an example spells out below the fields a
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
        self.closed: bool = root.get("additionalProperties") is False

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
    schema: _Schema, raw: object, on_path: frozenset[str] = frozenset()
) -> tuple[str, list[tuple[Optional[str], dict[str, Any], frozenset[str]]]]:
    """A short, model-readable name for a property's type, and the objects whose fields it lists below it.

    A union reads as its members other than null joined by "or", a fixed set
    of values (a Literal or an Enum) lists them, an array of one item type
    reads as "array of <item>", and an object with named properties reads
    as its title, or "object". A map reads as "object", a JSON string field
    as "string", and a schema that allows any value as "any". A definition
    met again inside itself (a recursive type) reads as its title, or its
    name, and lists no fields, so a recursive type lists its fields once.

    The objects listed are its own, its union members', or its array item's,
    each with the heading its fields sit under: the member's name for a
    union of more than one member, None otherwise.
    """
    node, name = schema.resolve(raw)
    if name is not None:
        if name in on_path:
            title = node.get("title")
            return (title if isinstance(title, str) and title else name), []
        on_path = on_path | {name}
    members = schema.members(node)
    if members is not None:
        walked = [_type_label(schema, member, on_path) for member in members]
        if len(walked) == 1:
            return walked[0]
        label = " or ".join(label for label, _ in walked) if walked else "null"
        return label, [
            (heading, found, path)
            for heading, nested in walked
            for _, found, path in nested
        ]
    choices = _choices(node)
    if choices is not None:
        return "one of " + ", ".join(_format_default(value) for value in choices), []
    if is_json_text(node):
        return "string", []
    kind = _json_type(node)
    if kind == "array":
        items = node.get("items")
        if "prefixItems" not in node and isinstance(items, dict) and items:
            label, nested = _type_label(schema, items, on_path)
            return f"array of {label}", nested
        return "array", []
    properties = node.get("properties")
    if isinstance(properties, dict):
        title = node.get("title")
        label = title if isinstance(title, str) and title else "object"
        return label, [(None, node, on_path)] if properties else []
    return kind or "any", []


def _format_default(value: object) -> str:
    """Render a JSON default or allowed value the way the model should read it."""
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _field_qualifier(label: str, required: bool, raw: Mapping[str, Any]) -> str:
    """The type-and-requiredness clause for one property: required, a concrete default, or optional."""
    if required:
        return f"{label}, required"
    if raw.get("default") is None:
        return f"{label}, optional"
    return f"{label}, default {_format_default(raw['default'])}"


def render_schema_fields(schema: object) -> str:
    """Render one indented "key (type, requiredness): description" line per input property.

    Each line names the property by its wire key, in declaration order; the
    description follows only when the field has one. A property holding an
    object with named properties (directly, as a union member, or as its
    array item) is followed by that object's lines, one indent deeper, in the
    same form; under a union of more than one member, each object member's
    lines follow a line naming the member. A schema with no
    properties renders one directive line instead: the closed line (send
    the empty object) when its input JSON Schema states additionalProperties
    false, the unlisted line when it is an UnlistedKeysInput, and the open
    line (the tool did not define fields) for any other schema that allows
    other keys.

    Raises:
        ConfigurationError: when the schema has no input JSON Schema
            (input_json_schema).
    """
    read = _Schema(schema)
    if not read.properties:
        if read.closed:
            return NO_FIELDS_CLOSED_LINE
        if exact_isinstance(schema, type) and issubclass(schema, UnlistedKeysInput):
            return NO_FIELDS_UNLISTED_LINE
        return NO_FIELDS_OPEN_LINE
    return "\n".join(
        _field_lines(read, read.properties, read.required, _HINT_INDENT, frozenset())
    )


def _field_lines(
    schema: _Schema,
    properties: Mapping[str, Any],
    required: Collection[object],
    indent: str,
    on_path: frozenset[str],
) -> list[str]:
    """One line per property, each followed by the lines of its nested object's fields, one indent deeper."""
    lines = []
    for key, value in properties.items():
        raw = value if isinstance(value, dict) else {}
        described = raw.get("description")
        tail = f": {described}" if isinstance(described, str) and described else ""
        label, nested = _type_label(schema, raw, on_path)
        lines.append(
            f"{indent}{key} ({_field_qualifier(label, key in required, raw)}){tail}"
        )
        for heading, node, path in nested:
            inner = node.get("required")
            deeper = indent + "  "
            if heading is not None:
                lines.append(f"{deeper}{heading}:")
                deeper += "  "
            lines += _field_lines(
                schema,
                node["properties"],
                inner if isinstance(inner, list) else (),
                deeper,
                path,
            )
    return lines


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
    """The text an example writes for a value the model fills in: the slot's key in brackets."""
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


def render_schema_hint(
    schema: object,
    *,
    tool_name: Optional[str] = None,
    example_call: Optional[Callable[[str, str], str]] = None,
) -> str:
    """The field lines plus an example, as the tool catalog and the validation-error observation both show them.

    The example's tool_input text is render_schema_example's: the empty
    object {} for a closed schema with no fields, so every tool the model
    calls has an example to copy. A schema with no fields that allows other
    keys shows no example: {} would teach it to send nothing.

    With no example_call the example is the tool_input object alone,
    labelled "Example input:", the form the executor's refusal shows.
    example_call, given with tool_name, writes the example in a planner's
    own call syntax: it is called with the tool name and the tool_input text
    and returns the call's text only, which is checked to be an exact str
    that contains the tool_input text. The hint labels it "Example call:", a
    whole call: a call of one line follows the label on its line, and each
    line of a longer call is indented under it. It is never called for a
    schema that shows no example.

    Raises:
        ConfigurationError: as render_schema_fields; when only one of
            tool_name and example_call is given, tool_name is not a str, or
            example_call is not callable; when example_call returns
            anything but an exact str that contains the tool_input text,
            or raises an exception that is not a fairlib error (chained).
            A fairlib error example_call raises passes through unchanged.
    """
    name = _checked_renderer(tool_name, example_call)
    fields = render_schema_fields(schema)
    if input_schema_keys(schema):
        input_text = render_schema_example(schema)
    elif input_json_schema(schema).get("additionalProperties") is False:
        input_text = "{}"
    else:
        return fields
    if name is None or example_call is None:
        return f"{fields}\n{_HINT_INDENT}Example input: {input_text}"
    shown = _rendered_example(name, example_call, input_text).split("\n")
    if len(shown) == 1:
        return f"{fields}\n{_HINT_INDENT}Example call: {shown[0]}"
    under = _HINT_INDENT + "    "
    return "\n".join(
        [fields, f"{_HINT_INDENT}Example call:"] + [under + line for line in shown]
    )


def _quoted_tool(name: str) -> str:
    """A tool name quoted and bounded for a refusal."""
    return repr(bounded(name, MAX_QUOTED_KEY_CHARS))


def _checked_renderer(tool_name: object, example_call: object) -> Optional[str]:
    """tool_name as an exact str when an example renderer is given with it, None when neither is.

    Raises:
        ConfigurationError: as render_schema_hint, for the arguments.
    """
    if tool_name is None and example_call is None:
        return None
    if tool_name is None:
        raise ConfigurationError(
            "An example renderer needs the tool name it renders; pass "
            "tool_name with example_call."
        )
    if not exact_isinstance(tool_name, str):
        raise ConfigurationError(
            f"A tool name must be a str; got {type_name(tool_name)}."
        )
    name = exact_str(tool_name)
    if example_call is None:
        raise ConfigurationError(
            f"The tool name {_quoted_tool(name)} was given with no example "
            "renderer; pass example_call with tool_name."
        )
    if not callable(example_call):
        raise ConfigurationError(
            f"The example renderer of {_quoted_tool(name)} must be callable; "
            f"got {type_name(example_call)}."
        )
    return name


def _rendered_example(
    name: str, example_call: Callable[[str, str], str], input_text: str
) -> str:
    """The text example_call returns for name and input_text, checked.

    Raises:
        ConfigurationError: as render_schema_hint, for the renderer's result.
    """
    try:
        shown = example_call(name, input_text)
    except Exception as exc:  # noqa: BLE001 - a renderer is caller code
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"The example renderer of {_quoted_tool(name)} raised "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if type(shown) is not str:
        raise ConfigurationError(
            f"The example renderer of {_quoted_tool(name)} must return a str; "
            f"got {type_name(shown)}."
        )
    if input_text not in shown:
        raise ConfigurationError(
            f"The example of {_quoted_tool(name)} must hold its tool_input "
            "text verbatim."
        )
    return shown


def render_side_effect_hint(side_effect: SideEffect, parallel_read_only: bool) -> str:
    """The catalog line that states a tool's declared side effect and whether its calls run alongside others.

    A call may run at the same time as adjacent calls only when its side
    effect is parallel_safe and the setting tool_dispatch.parallel_read_only
    is on, the rule ToolExecutor states; every other call runs by itself,
    after the calls before it in the turn, still in that turn.

    Raises:
        ConfigurationError: When side_effect is not a SideEffect member.
    """
    checked(side_effect, SideEffect, "render_side_effect_hint")
    if side_effect.parallel_safe and parallel_read_only:
        schedule = "may run at the same time as adjacent calls."
    else:
        schedule = (
            "runs by itself, after the calls before it in the turn, still in that turn."
        )
    return f"{_HINT_INDENT}Effect: {side_effect.value}; {schedule}"


def render_scheduling_rule(parallel_read_only: bool) -> str:
    """The one sentence a batching planner's catalog opens with: which calls of a turn run together.

    The side effects it names are exactly the parallel_safe members, so the
    sentence follows the enum, and every other call runs by itself, after
    the calls before it, still in that turn; with
    tool_dispatch.parallel_read_only off every call runs one at a time, in
    the order listed.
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
        "by itself, after the calls before it, still in that turn."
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
