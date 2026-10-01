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
from fairlib.core.limits import bounded, exact_isinstance, exception_text, type_name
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
    "render_text_input_hint",
    "render_side_effect_hint",
    "render_scheduling_rule",
    "undeclared_keys_message",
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
            return f"[{slot}]"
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
        return choices[0] if choices else f"[{slot}]"
    if is_json_text(node):
        content = node.get("contentSchema")
        if content is None:
            return f"[{slot}]"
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


def render_text_input_hint(shape: str) -> str:
    """The hint line for an entry whose tool_input is a text value, not a JSON object.

    A schema entry's hint lists fields and a JSON example call; an entry
    that takes plain text states that shape on one line in the same indent,
    with no example call, so the model is never shown an object to copy.
    """
    return f"{_HINT_INDENT}tool_input: {shape}"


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


def undeclared_keys_message(tool_name: str, paths: Sequence[str]) -> str:
    """The refusal of a tool input holding keys its schema does not declare (undeclared_input_keys).

    Each key path is the model's text, so it is quoted and bounded to
    MAX_QUOTED_KEY_CHARS; the first few are named and the rest counted.
    """
    named = ", ".join(
        repr(bounded(path, MAX_QUOTED_KEY_CHARS)) for path in paths[:_KEYS_NAMED]
    )
    rest = len(paths) - _KEYS_NAMED
    listed = named if rest <= 0 else f"{named} and {rest} more"
    return (
        f"Input for tool '{tool_name}' has keys the tool does not declare: "
        f"{listed}; send only the fields below, each under the key shown."
    )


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
