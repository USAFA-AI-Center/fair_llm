# <NOT_REVIEWED>
"""The keys a tool's input takes, read from its input JSON Schema, and the one validation of a tool's input.

A tool's input_schema is declared once, as a pydantic model. Its JSON
Schema, built here by input_json_schema, is the one description of the
keys the tool takes: the tool catalog renders it and an MCP server
publishes it. validate_tool_input is the one validation every dispatch
runs (ToolExecutor, the bounded child, the tool conformance suite): the
input read as its wire dump (input_wire_dump) and validated once by
pydantic with validation-time extra="forbid", so pydantic itself refuses
an undeclared key at any depth.

The schema says what validation reads only for the shapes validation and
the schema agree on, so a model is accepted only when every part of it
that can hold keys is one of them (checked on pydantic's core schema, the
object validation runs): models, TypedDicts, stdlib and pydantic
dataclasses; lists, tuples, sets, frozensets and deques; maps keyed by
plain text or integers (str, int, a str or int Literal or Enum); JSON text
fields, optionals, defaults, unions, tagged unions with a field
discriminator, Any; after-validators anywhere. A field is read under one
key: its alias (alias=, or one AliasChoices choice of one key) or its
name. Anything else is refused with ConfigurationError naming the class,
the field and the construct: a NamedTuple, an Iterable or Sequence, a
before, wrap or plain validator around a container (or a plain validator
anywhere), a map key with a pattern, a case or space rewrite or a
validator, an AliasPath or several AliasChoices, an alias under
populate_by_name or validate_by_alias=False, an aliased TypedDict field, a
level that reads object attributes (from_attributes=True), a custom
__init__, a callable discriminator, and a custom JSON Schema hook
(WithJsonSchema, SkipJsonSchema, a custom __get_pydantic_json_schema__, or
a json_schema_extra that is callable or sets a structural keyword). A
schema that declares extra="allow" at any level is validated with its
declared configuration, so it declares extra (forbid or allow) at every
model, TypedDict and dataclass level, or the level that declares none is
refused by name. A leaf value (text, a number, a date, a path, an enum) is
accepted with any validators but a plain one. Three shapes no model input
satisfies are refused too: an undiscriminated union of models on a
recursive definition (its validation time grows exponentially with
nesting), and, since an Enum member is read as its value, an Enum field
validated strictly and a Literal or union tag holding a member of a plain
Enum or Flag.

The published schema is standard JSON Schema: every object level states
additionalProperties (false unless it declares extra="allow"), and an
integer-keyed map names its keys by the pattern of a plain integer.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import ipaddress
import json
import weakref
from collections import deque
from typing import Any, Iterable, Mapping, Optional, Sequence, TypeVar

from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, model_json_schema
from pydantic_core import to_jsonable_python

from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    PlannerParseError,
    ToolInputValidationError,
)
from fairlib.core.json_utils import MAX_JSON_DEPTH, read_json_strict
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.message import FINAL_ANSWER_TOOL

__all__ = [
    "FinalAnswerInput",
    "UnlistedKeysInput",
    "action_json_schema",
    "input_json_schema",
    "input_schema_keys",
    "input_schema_required",
    "input_wire_dump",
    "is_json_text",
    "resolve_ref",
    "validate_tool_input",
]

# The input schema validate_tool_input validates against, and returns an instance of.
_InputModel = TypeVar("_InputModel", bound=BaseModel)

# The JSON Schema of each input_schema class, built once per class.
_SCHEMAS: "weakref.WeakKeyDictionary[type, dict[str, Any]]" = (
    weakref.WeakKeyDictionary()
)

# Whether each input_schema class declares extra="allow" at any level,
# found by the grammar check when its JSON Schema is built.
_ALLOWS: "weakref.WeakKeyDictionary[type, bool]" = weakref.WeakKeyDictionary()

# The propertyNames of an integer-keyed map: a plain integer, no sign but a
# leading minus, no leading zero, no space.
_INTEGER_KEY_NAMES: Mapping[str, str] = {"pattern": "^-?(0|[1-9][0-9]*)$"}

_LOCAL_REF = "#/$defs/"

# The array types of the input language; a subclass is read through its base.
_ARRAY_TYPES = (list, tuple, deque, set, frozenset)

# The core schema kinds a tool input may use where keys can occur, and the
# kinds of map key it may use. A test ties both sets to the generated
# grammar of tests/core/test_tool_input_closure.py.
_ACCEPTED_NODE_KINDS = frozenset(
    {
        "any",
        "dataclass",
        "dataclass-args",
        "default",
        "definition-ref",
        "definitions",
        "deque",
        "dict",
        "frozenset",
        "function-after",
        "json",
        "list",
        "model",
        "model-fields",
        "nullable",
        "set",
        "tagged-union",
        "tuple",
        "typed-dict",
        "union",
    }
)
_KEY_KINDS = frozenset({"any", "int", "int-enum", "str", "str-enum", "str-literal"})
_INTEGER_KEY_KINDS = frozenset({"int", "int-enum"})

# Core schema kinds that hold keys, or may hold a value with keys.
_KEY_BEARING_KINDS = frozenset(
    {
        "any",
        "arguments",
        "call",
        "counter",
        "dataclass",
        "dataclass-args",
        "deque",
        "dict",
        "frozenset",
        "generator",
        "json",
        "list",
        "model",
        "model-fields",
        "named-tuple",
        "ordered-dict",
        "set",
        "tuple",
        "typed-dict",
    }
)

# Keys of a core schema node that hold values, functions or settings rather
# than schemas; the grammar walk does not descend into them.
_VALUE_KEYS = frozenset(
    {
        "cls",
        "cls_repr",
        "computed_fields",
        "config",
        "custom_error_context",
        "default",
        "default_factory",
        "expected",
        "function",
        "generic_origin",
        "members",
        "metadata",
        "ref",
        "schema_ref",
        "serialization",
    }
)

# JSON Schema keywords that change which keys or values a schema takes. A
# json_schema_extra that sets one would make the published schema say
# something validation does not read.
_STRUCTURAL_KEYWORDS = frozenset(
    {
        "$defs",
        "$ref",
        "additionalProperties",
        "allOf",
        "anyOf",
        "const",
        "contentMediaType",
        "contentSchema",
        "discriminator",
        "else",
        "enum",
        "if",
        "items",
        "not",
        "oneOf",
        "patternProperties",
        "prefixItems",
        "properties",
        "propertyNames",
        "required",
        "then",
        "type",
        "unevaluatedProperties",
    }
)

# What each refused core schema kind is, in the adopter's words, and what to
# declare instead.
_REFUSED_KINDS = {
    "arguments": "is a NamedTuple or a validated call; declare a model or a Tuple",
    "call": "is a NamedTuple or a validated call; declare a model or a Tuple",
    "chain": (
        "is an abstract or custom collection (Sequence, OrderedDict, "
        "DefaultDict, Counter); declare a List or a Dict"
    ),
    "counter": (
        "is an abstract or custom collection (Sequence, OrderedDict, "
        "DefaultDict, Counter); declare a List or a Dict"
    ),
    "custom-error": "wraps a container in a custom error; declare the container plainly",
    "function-before": (
        "has a validator that runs before validation of a value with keys or "
        "items (mode='before'); use an after validator"
    ),
    "function-plain": "has a plain validator; use an after validator",
    "function-wrap": (
        "has a validator that runs around validation of a value with keys or "
        "items (mode='wrap'); use an after validator"
    ),
    "generator": "is an Iterable, Iterator or Generator; declare a List",
    "is-instance": "takes an arbitrary Python class; declare a model",
    "is-subclass": "takes a Python class; declare a model",
    "json-or-python": (
        "is an abstract or custom collection (Sequence, OrderedDict, "
        "DefaultDict, Counter); declare a List or a Dict"
    ),
    "lax-or-strict": (
        "is an abstract or custom collection (Sequence, OrderedDict, "
        "DefaultDict, Counter); declare a List or a Dict"
    ),
    "named-tuple": "is a NamedTuple or a validated call; declare a model or a Tuple",
    "ordered-dict": (
        "is an abstract or custom collection (Sequence, OrderedDict, "
        "DefaultDict, Counter); declare a List or a Dict"
    ),
}


# The refusals of shapes no model input satisfies in bounded time or at all.
_RECURSIVE_UNION = (
    "is a union of models with no discriminator on a recursive definition, "
    "whose validation time grows exponentially with its nesting; tag each "
    "such union with Field(discriminator=...)"
)
_STRICT_ENUM = (
    "is a strict Enum field, which no model JSON satisfies: JSON carries "
    "the member's value, which strict validation refuses; drop strict on "
    "the field"
)
_MEMBER_LITERAL = (
    "is a Literal or union tag holding a member of a plain Enum or Flag, "
    "which no model JSON satisfies: JSON carries the member's value, not "
    "the member; write the value itself, such as Literal['abc'], or use "
    "the Enum type"
)


def _unscalar_member(value: object) -> bool:
    """Whether value is an Enum member that is neither a str nor an int."""
    return exact_isinstance(value, enum.Enum) and not (
        exact_isinstance(value, str) or exact_isinstance(value, int)
    )


def input_json_schema(schema: object) -> dict[str, Any]:
    """The JSON Schema of a tool's input_schema: the keys the tool takes, named as validation reads them.

    schema must be a pydantic BaseModel subclass with named fields, not a
    RootModel, whose shapes the module docstring lists. The result is a
    copy the caller may change, in standard JSON Schema. Property names are
    wire keys: a field's alias, or its name when it has none. Every object
    level states additionalProperties: false, or true (or a schema for the
    other keys' values) when it declares extra="allow". A map states its
    values' schema in additionalProperties, and an integer-keyed map names
    its keys by the pattern of a plain integer in propertyNames.

    Raises:
        ConfigurationError: when schema is not such a model, uses a shape
            the tool input grammar refuses (naming the class, field and
            construct), or pydantic cannot generate its JSON Schema.
    """
    return copy.deepcopy(_key_schema(schema))


# The input of the final_answer action: the answer's text. The text planners
# render the final_answer catalog entry from this schema like any tool's, and
# action_json_schema adds the final_answer member with its input JSON Schema,
# so the prompt and the constraint state one shape. It carries no docstring:
# pydantic would publish one as the schema's description.
class FinalAnswerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="The complete answer for the user.")


class UnlistedKeysInput(BaseModel):
    """The input model of a tool that declared input keys this model does not list.

    It has no fields and allows extra keys, so validation accepts any keys
    and passes them to the tool, which checks them against its own
    declaration and refuses the rest. A tool's input_schema is this class
    or a subclass that adds no fields of its own, and the tool catalog says
    the tool declared fields that are not listed. The MCP adapter gives one
    to a tool whose server schema declares more properties than
    max_tool_schema_properties, and to one whose schema it cannot turn into
    a model with fields.

    Raises:
        ConfigurationError: When a subclass is defined with an extra setting
            other than "allow", so the declared line never sits over a model
            that drops keys.
    """

    model_config = ConfigDict(extra="allow")

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        extra = cls.model_config.get("extra")
        if extra != "allow":
            raise ConfigurationError(
                f"{cls.__name__} subclasses UnlistedKeysInput with "
                f"extra={extra!r}; an UnlistedKeysInput passes every key to its "
                "tool, so its extra stays 'allow'."
            )


# Keywords whose value is one subschema, a name -> subschema map, or a list
# of subschemas; an action schema's annotations are removed only there, so a
# property named title or default keeps its schema.
_ONE_SUBSCHEMA = frozenset(
    {
        "additionalProperties",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedProperties",
    }
)
_NAMED_SUBSCHEMAS = frozenset(
    {"$defs", "dependentSchemas", "patternProperties", "properties"}
)
_LISTED_SUBSCHEMAS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})


def _escaped(name: str) -> str:
    """name as one segment of a JSON pointer (RFC 6901)."""
    return name.replace("~", "~0").replace("/", "~1")


def _for_action(node: object, renamed: Mapping[str, str]) -> object:
    """A tool's schema node as an action schema carries it.

    Local references are renamed to the hoisted definitions, title and
    examples are removed, and a default is removed unless it is null: a null
    default tells a provider dialect that null and absence mean the same
    for that field, and a default of any other value is the tool's own
    business. A schema node is rebuilt, never changed in place.
    """
    if not exact_isinstance(node, dict):
        return node
    rebuilt: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("title", "examples"):
            continue
        if key == "default" and value is not None:
            continue
        if key == "$ref" and exact_isinstance(value, str):
            rebuilt[key] = _renamed_ref(exact_str(value), renamed)
        elif key in _ONE_SUBSCHEMA:
            rebuilt[key] = _for_action(value, renamed)
        elif key in _NAMED_SUBSCHEMAS and exact_isinstance(value, dict):
            rebuilt[key] = {
                name: _for_action(sub, renamed) for name, sub in value.items()
            }
        elif key in _LISTED_SUBSCHEMAS and exact_isinstance(value, list):
            rebuilt[key] = [_for_action(sub, renamed) for sub in value]
        elif key == "discriminator" and exact_isinstance(value, dict):
            mapping = value.get("mapping")
            rebuilt[key] = dict(value)
            if exact_isinstance(mapping, dict):
                rebuilt[key]["mapping"] = {
                    tag: _renamed_ref(ref, renamed)
                    if exact_isinstance(ref, str)
                    else ref
                    for tag, ref in mapping.items()
                }
        else:
            rebuilt[key] = copy.deepcopy(value)
    return rebuilt


def _renamed_ref(ref: str, renamed: Mapping[str, str]) -> str:
    """A tool schema's local reference pointed at its hoisted definition."""
    if ref == "#":
        return _LOCAL_REF + _escaped(renamed["#"])
    if ref.startswith(_LOCAL_REF) and ref[len(_LOCAL_REF) :] in renamed:
        return _LOCAL_REF + _escaped(renamed[ref[len(_LOCAL_REF) :]])
    return ref


def _action_member(name: str, tool_input: object) -> dict[str, Any]:
    """One action: the tool's name, tagged by a single-value enum, and its input."""
    return {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string", "enum": [name]},
            "tool_input": tool_input,
        },
        "required": ["tool_name", "tool_input"],
        "additionalProperties": False,
    }


def action_json_schema(
    tools: Mapping[str, type[BaseModel]], *, max_actions: Optional[int]
) -> dict[str, Any]:
    """The JSON Schema of a planner's action object over a tool catalog.

    Each tool's member names the tool by a single-value enum and takes the
    tool's input_json_schema as its tool_input; the final_answer member,
    whose input is {"text": string}, is added here, so no caller can leave
    it out. With max_actions None the object is one action, {"thought",
    "action"}; with an int it is a batch, {"thought", "actions"}, whose
    actions are either one to max_actions tool actions or the final_answer
    action alone. Each tool's definitions are hoisted into one $defs under
    the tool's name (its input schema under the name itself, each of its
    own definitions as "<tool>__<definition>"), and title, examples and any
    default other than null are left out; descriptions are kept as the
    catalog shows them.

    Raises:
        ConfigurationError: When a tool is named final_answer, two hoisted
            definitions take one name, max_actions is not None or an int of
            at least 1, or a tool's input schema is refused (input_json_schema).
    """
    if max_actions is not None and (type(max_actions) is not int or max_actions < 1):
        raise ConfigurationError(
            f"max_actions must be None or an int of at least 1, got {type_name(max_actions)}."
        )
    definitions: dict[str, Any] = {}
    members: list[dict[str, Any]] = []
    for name, schema in tools.items():
        name = exact_str(name)
        if name == FINAL_ANSWER_TOOL:
            raise ConfigurationError(
                f"a tool may not be named {FINAL_ANSWER_TOOL}: the action schema "
                "adds that action itself."
            )
        published = input_json_schema(schema)
        own = published.pop("$defs", {})
        renamed = {"#": name, **{key: f"{name}__{key}" for key in own}}
        hoisted = {name: published, **{renamed[key]: own[key] for key in own}}
        for key, body in hoisted.items():
            if key in definitions:
                raise ConfigurationError(
                    f"the action schema's definition {_quoted_text(key)} is taken "
                    "twice; rename the tool or the model."
                )
            definitions[key] = _for_action(body, renamed)
        members.append(_action_member(name, {"$ref": _LOCAL_REF + _escaped(name)}))
    final = _action_member(
        FINAL_ANSWER_TOOL, _for_action(input_json_schema(FinalAnswerInput), {})
    )
    if max_actions is None:
        key = "action"
        value: dict[str, Any] = {"anyOf": [*members, final]}
    else:
        key = "actions"
        batches: list[dict[str, Any]] = []
        if members:
            batches.append(
                {
                    "type": "array",
                    "items": {"anyOf": members} if len(members) > 1 else members[0],
                    "minItems": 1,
                    "maxItems": max_actions,
                }
            )
        batches.append({"type": "array", "items": final, "minItems": 1, "maxItems": 1})
        value = {"anyOf": batches}
    action: dict[str, Any] = {
        "type": "object",
        "properties": {"thought": {"type": "string"}, key: value},
        "required": ["thought", key],
        "additionalProperties": False,
    }
    if definitions:
        action["$defs"] = definitions
    return action


def input_schema_keys(schema: object) -> tuple[str, ...]:
    """The top-level keys of a tool's input, in declaration order (the property names of input_json_schema).

    Raises:
        ConfigurationError: as input_json_schema.
    """
    properties = _key_schema(schema).get("properties")
    return tuple(properties) if exact_isinstance(properties, dict) else ()


def input_schema_required(schema: object) -> tuple[str, ...]:
    """The top-level keys a tool's input must hold (the required list of input_json_schema).

    Raises:
        ConfigurationError: as input_json_schema.
    """
    required = _key_schema(schema).get("required")
    if not exact_isinstance(required, list):
        return ()
    return tuple(exact_str(key) for key in required if exact_isinstance(key, str))


def resolve_ref(node: object, defs: Mapping[str, Any]) -> tuple[object, Optional[str]]:
    """node with its $ref followed to the definition it names, and that definition's name.

    A reference is local ("#/$defs/<name>"); one that names no definition
    resolves to None. A chain of references is followed up to one hop per
    definition. The name is the last definition followed, or None when node
    holds no reference.
    """
    name: Optional[str] = None
    for _ in range(len(defs) + 1):
        if not exact_isinstance(node, dict):
            return node, name
        ref = node.get("$ref")
        if not exact_isinstance(ref, str):
            return node, name
        text = exact_str(ref)
        if not text.startswith(_LOCAL_REF):
            return None, name
        name = text[len(_LOCAL_REF) :]
        node = defs.get(name)
    return node, name


def is_json_text(node: Mapping[str, Any]) -> bool:
    """Whether a JSON Schema node is a string holding JSON text (a Json field)."""
    return node.get("contentMediaType") == "application/json"


def input_wire_dump(instance: object) -> Any:
    """A tool input as the JSON data a model would write for it: every key its wire key, every value read by its real type.

    The input language is what this reads. Text (a str, bytes or bytearray,
    subclasses included) is a leaf; a str that is not valid UTF-8 text (a
    lone surrogate) is refused. A dict, list, tuple, set, frozenset or
    deque, subclasses included, is read through the base type and written
    as a dict or a list; a dict key must be a JSON scalar (an Enum key as
    its value, a str subclass as its text) and any other key is refused. A
    model or a dataclass (stdlib or pydantic) is written as its fields, each
    under its wire key (its alias, or its name), a model with its extra keys
    and a RootModel as its root; its stored fields are read without calling
    its own methods. An enum member is written as its value, as model JSON
    carries it, unless its Enum mixes in a container, a model, a dataclass
    or iteration of its own, when it is read like any value of its real
    type. IPv4Network and IPv6Network
    (ITERABLE_SCALARS) are written as their text. Any other value that
    defines iteration (__iter__ or __getitem__) is refused by its type
    without calling it, and any other value is a leaf for validation to
    judge. A JSON text field (Json) of a validated instance gives its value
    as JSON text again; JSON text a caller wrote for one is read with
    read_json_strict and written again. The input nests at most MAX_JSON_DEPTH containers
    (models, dataclasses, dicts and arrays, the outermost counted as 1).

    Raises:
        ConfigurationError: for a value outside the input language, a
            value nested deeper than MAX_JSON_DEPTH or referring to itself.
    """
    return _WireDump().dump(instance, None, {}, 0)


def _key_schema(schema: object) -> dict[str, Any]:
    """The cached input JSON Schema of schema, built on first use."""
    if not exact_isinstance(schema, type) or not issubclass(schema, BaseModel):
        given = (
            f"class {_class_name(schema)}"
            if exact_isinstance(schema, type)
            else f"a {type_name(schema)}"
        )
        raise ConfigurationError(
            "input_schema must be a pydantic BaseModel subclass with named "
            f"fields, got {given}"
        )
    if issubclass(schema, RootModel):
        raise ConfigurationError(
            f"input_schema {exact_str(schema.__name__)} is a RootModel; declare "
            "a BaseModel with named fields"
        )
    cached = _SCHEMAS.get(schema)
    if cached is not None:
        return cached
    name = exact_str(schema.__name__)
    check = _GrammarCheck(_core_schema(schema), name)
    check.run()
    try:
        built = model_json_schema(
            schema,
            by_alias=True,
            schema_generator=_InputSchemaGenerator,
            mode="validation",
        )
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"input_schema {name} has no JSON Schema pydantic can "
            f"generate: {exception_text(exc)}"
        ) from exc
    _check_refs(built, name)
    top, _ = resolve_ref(built, _definitions(built))
    if top is not built and exact_isinstance(top, dict):
        # A model that refers to itself is generated as a bare $ref; its
        # properties are brought to the top, where every reader (and an MCP
        # client) looks for them.
        built = {**top, "$defs": built["$defs"]}
    _check_published(built, name)
    _ALLOWS[schema] = check.allows
    _SCHEMAS[schema] = built
    return built


def _core_schema(schema: type[BaseModel]) -> Mapping[str, Any]:
    """The core schema pydantic validates schema by, built first when the class is not complete."""
    name = exact_str(schema.__name__)
    try:
        if not schema.__pydantic_complete__:
            schema.model_rebuild()
        core = schema.__pydantic_core_schema__
        if not exact_isinstance(core, dict):
            core = dict(core)
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"input_schema {name} has no JSON Schema pydantic can "
            f"generate: {exception_text(exc)}"
        ) from exc
    return core


def _definitions(root: Mapping[str, Any]) -> Mapping[str, Any]:
    defs = root.get("$defs")
    return defs if exact_isinstance(defs, dict) else {}


def _published_nodes(root: object) -> Iterable[dict[str, Any]]:
    """Every schema object in a JSON Schema, found with an explicit stack; values (default, const, enum, examples) are not read."""
    stack = [root]
    while stack:
        node = stack.pop()
        if exact_isinstance(node, dict):
            yield node
            stack.extend(
                value
                for key, value in node.items()
                if key not in ("default", "const", "enum", "examples")
            )
        elif exact_isinstance(node, list):
            stack.extend(node)


def _check_refs(root: dict[str, Any], name: str) -> None:
    """Refuse a $ref that is not local to the schema or names no definition."""
    defs = _definitions(root)
    for node in _published_nodes(root):
        refs = [node.get("$ref")]
        discriminator = node.get("discriminator")
        if exact_isinstance(discriminator, dict):
            mapping = discriminator.get("mapping")
            if exact_isinstance(mapping, dict):
                refs.extend(mapping.values())
        for ref in refs:
            if ref is None or (
                exact_isinstance(ref, str)
                and ref.startswith(_LOCAL_REF)
                and ref[len(_LOCAL_REF) :] in defs
            ):
                continue
            raise ConfigurationError(
                f"input_schema {name} has a JSON Schema reference that does not "
                f"resolve inside it: {_quoted_text(ref)}"
            )


def _check_published(root: dict[str, Any], name: str) -> None:
    """The published schema's invariants: each object level with properties states additionalProperties, no patternProperties, and propertyNames never names a non-text type."""
    for node in _published_nodes(root):
        broken = ""
        if "properties" in node and "additionalProperties" not in node:
            broken = "an object level does not state additionalProperties"
        elif "patternProperties" in node:
            broken = "an object level has patternProperties"
        else:
            names = node.get("propertyNames")
            if exact_isinstance(names, dict) and "type" in names:
                broken = "a map's propertyNames names a type"
        if broken:
            raise ConfigurationError(
                f"input_schema {name} generated a JSON Schema fairlib cannot "
                f"publish: {broken}"
            )


def _quoted_text(value: object) -> str:
    """A short quoted rendering of schema text for a refusal."""
    text = exact_str(value) if exact_isinstance(value, str) else type_name(value)
    return repr(text[:80])


def _class_name(cls: object) -> str:
    if exact_isinstance(cls, type):
        return exact_str(cls.__name__)
    return "(unnamed)"


def _core_kind(node: object) -> Optional[str]:
    if not exact_isinstance(node, dict):
        return None
    kind = node.get("type")
    return exact_str(kind) if exact_isinstance(kind, str) else None


def _core_children(node: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The core schema nodes directly under node, found through the lists and maps that hold them."""
    found: list[dict[str, Any]] = []
    stack: list[object] = [
        value for key, value in node.items() if key not in _VALUE_KEYS
    ]
    while stack:
        item = stack.pop()
        if exact_isinstance(item, dict):
            if _core_kind(item) is not None:
                found.append(item)
            else:
                stack.extend(item.values())
        elif exact_isinstance(item, list) or exact_isinstance(item, tuple):
            stack.extend(item)
    return found


def _function_of(node: Mapping[str, Any]) -> object:
    """The callable a validator node runs."""
    holder = node.get("function")
    return holder.get("function") if exact_isinstance(holder, dict) else None


def _is_pydantic_function(function: object) -> bool:
    """Whether a callable is defined in pydantic itself (a bound method by its function)."""
    target = getattr(function, "__func__", function)
    target = getattr(target, "func", target)
    module = getattr(target, "__module__", None)
    if not exact_isinstance(module, str):
        return False
    return module == "pydantic" or module.startswith(("pydantic.", "pydantic_core"))


def _class_config(cls: object) -> Mapping[str, Any]:
    """The pydantic config a class declares (model_config or __pydantic_config__)."""
    if exact_isinstance(cls, type) and issubclass(cls, BaseModel):
        config = cls.model_config
    else:
        config = getattr(cls, "__pydantic_config__", None)
    return config if exact_isinstance(config, dict) else {}


def _structural_extra(extra: object) -> bool:
    """Whether a json_schema_extra is callable or sets a keyword that changes the schema's keys or values."""
    if extra is None:
        return False
    if not exact_isinstance(extra, dict):
        return True
    return any(key in _STRUCTURAL_KEYWORDS for key in extra)


class _GrammarCheck:
    """The tool input grammar (module docstring), checked over a model's core schema.

    The walk first reads every node for the JSON Schema hooks and plain
    validators refused anywhere, for a level that reads object attributes,
    and for the extra setting each model, TypedDict and dataclass level
    declares; when any level declares extra="allow", a level that declares
    none is refused. Then it reads every node that can hold keys against
    the accepted kinds. kinds and key_kinds are the accepted core kinds and
    map key kinds it met; allows is whether a level declares extra="allow".
    """

    def __init__(self, core: Mapping[str, Any], name: str) -> None:
        self._core = core
        self._name = name
        self._refs: dict[str, dict[str, Any]] = {}
        self._key_bearing: dict[int, bool] = {}
        self.kinds: set[str] = set()
        self.key_kinds: set[str] = set()
        self.allows = False

    def run(self) -> None:
        self._collect()
        self._check_enum_shapes()
        self._walk()

    def _refuse(self, where: str, what: str) -> ConfigurationError:
        return ConfigurationError(f"{where} {what}")

    def _collect(self) -> None:
        """Index every definition, refuse the hooks and settings refused anywhere, and hold an allow schema to declaring every level."""
        root = self._core
        if _core_kind(root) == "definitions":
            for definition in root.get("definitions") or ():
                if exact_isinstance(definition, dict):
                    ref = definition.get("ref")
                    if exact_isinstance(ref, str):
                        self._refs.setdefault(exact_str(ref), definition)
        # Each model, TypedDict and dataclass level met, in order, by class.
        undeclared: list[str] = []
        levels: set[int] = set()
        stack: list[tuple[Mapping[str, Any], str]] = [(root, self._name)]
        seen: set[int] = set()
        while stack:
            node, where = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            kind = _core_kind(node)
            ref = node.get("ref")
            if exact_isinstance(ref, str):
                self._refs.setdefault(exact_str(ref), node)  # type: ignore[arg-type]
            if kind in ("model", "typed-dict", "dataclass"):
                cls = node.get("cls")
                where = _class_name(cls)
                declared = _class_config(cls)
                if _structural_extra(declared.get("json_schema_extra")):
                    raise self._refuse(
                        where,
                        "has a json_schema_extra that is callable or sets a "
                        "structural keyword; describe fields with Field(description=...)",
                    )
                if declared.get("from_attributes") or _core_config(node).get(
                    "from_attributes"
                ):
                    raise self._refuse(
                        where,
                        "reads object attributes (from_attributes=True), so "
                        "validation would pass what an object's own properties "
                        "return; declare it without from_attributes",
                    )
                if (
                    not (kind == "model" and node.get("root_model"))
                    and id(cls) not in levels
                ):
                    levels.add(id(cls))
                    extra = declared.get("extra")
                    if extra == "allow":
                        self.allows = True
                    if extra not in ("allow", "forbid"):
                        undeclared.append(where)
            self._check_hooks(node, where)
            for child, child_where in self._children_at(node, kind, where):
                stack.append((child, child_where))
        if self.allows and undeclared:
            raise self._refuse(
                undeclared[0],
                "declares no extra setting of its own (forbid or allow) in a "
                "schema that declares extra='allow', so it would be validated "
                "under another level's setting; give it its own "
                "model_config or __pydantic_config__ with extra",
            )

    def _children_at(
        self, node: Mapping[str, Any], kind: Optional[str], where: str
    ) -> list[tuple[dict[str, Any], str]]:
        """node's child nodes, each with the Class.field it belongs to."""
        fields = node.get("fields")
        if kind in ("model-fields", "typed-dict") and exact_isinstance(fields, dict):
            named = [
                (field, f"{where}.{exact_str(name)}")
                for name, field in fields.items()
                if exact_isinstance(field, dict) and exact_isinstance(name, str)
            ]
            rest = {key: value for key, value in node.items() if key != "fields"}
            return named + [(child, where) for child in _core_children(rest)]
        if kind == "dataclass-args" and exact_isinstance(fields, list):
            named = [
                (field, f"{where}.{exact_str(field.get('name', ''))}")
                for field in fields
                if exact_isinstance(field, dict)
            ]
            rest = {key: value for key, value in node.items() if key != "fields"}
            return named + [(child, where) for child in _core_children(rest)]
        return [(child, where) for child in _core_children(node)]

    def _check_hooks(self, node: Mapping[str, Any], where: str) -> None:
        metadata = node.get("metadata")
        if exact_isinstance(metadata, dict):
            if metadata.get("pydantic_js_annotation_functions"):
                raise self._refuse(
                    where,
                    "has a custom JSON Schema annotation (WithJsonSchema, "
                    "SkipJsonSchema or Examples); the schema is generated "
                    "from the fields",
                )
            for function in metadata.get("pydantic_js_functions") or ():
                if not _is_pydantic_function(function):
                    raise self._refuse(
                        where,
                        "has a custom JSON Schema hook "
                        "(__get_pydantic_json_schema__); the schema is "
                        "generated from the fields",
                    )
            if _structural_extra(metadata.get("pydantic_js_extra")):
                raise self._refuse(
                    where,
                    "has a json_schema_extra that is callable or sets a "
                    "structural keyword; describe fields with Field(description=...)",
                )
        kind = _core_kind(node)
        if kind == "function-plain" and not _is_pydantic_function(_function_of(node)):
            raise self._refuse(where, _REFUSED_KINDS["function-plain"])
        if kind in ("function-before", "function-wrap", "function-plain") and (
            "json_schema_input_schema" in node
        ):
            raise self._refuse(
                where,
                "has a validator that declares its own JSON Schema input "
                "(json_schema_input_type); use an after validator",
            )

    def _resolve(self, node: object) -> object:
        """A definition-ref node's definition; any other node as it is."""
        for _ in range(len(self._refs) + 1):
            if _core_kind(node) != "definition-ref":
                return node
            ref = node.get("schema_ref")  # type: ignore[union-attr]
            node = (
                self._refs.get(exact_str(ref)) if exact_isinstance(ref, str) else None
            )
        return node

    def _holds_keys(self, node: Mapping[str, Any]) -> bool:
        """Whether a node, or any node under it, is of a kind that can hold keys."""
        memo = self._key_bearing.get(id(node))
        if memo is not None:
            return memo
        found = False
        stack: list[object] = [node]
        seen: set[int] = set()
        while stack and not found:
            item = stack.pop()
            if id(item) in seen:
                continue
            seen.add(id(item))
            kind = _core_kind(item)
            if kind == "definition-ref":
                target = self._resolve(item)
                if target is None:
                    found = True
                else:
                    stack.append(target)
                continue
            if kind in _KEY_BEARING_KINDS:
                found = True
            elif kind is not None:
                stack.extend(_core_children(item))  # type: ignore[arg-type]
        self._key_bearing[id(node)] = found
        return found

    def _walk(self) -> None:
        stack: list[tuple[Mapping[str, Any], str, Mapping[str, Any]]] = [
            (self._core, self._name, {})
        ]
        done: set[int] = set()
        while stack:
            node, where, config = stack.pop()
            if id(node) in done:
                continue
            done.add(id(node))
            if not self._holds_keys(node):
                continue
            stack.extend(self._read(node, where, config))

    def _read(
        self, node: Mapping[str, Any], where: str, config: Mapping[str, Any]
    ) -> list[tuple[Mapping[str, Any], str, Mapping[str, Any]]]:
        """Check one node that can hold keys; the nodes under it to check next."""
        kind = _core_kind(node) or ""
        after: list[tuple[Mapping[str, Any], str, Mapping[str, Any]]] = []

        def then(
            child: object, at: str = where, cfg: Mapping[str, Any] = config
        ) -> None:
            if exact_isinstance(child, dict):
                after.append((child, at, cfg))

        if kind == "definition-ref":
            target = self._resolve(node)
            if not exact_isinstance(target, dict):
                raise self._refuse(
                    where, "refers to a definition pydantic did not build"
                )
            self.kinds.add(kind)
            then(target)
        elif kind in ("definitions", "function-after", "nullable", "default", "json"):
            self.kinds.add(kind)
            then(node.get("schema"))
        elif kind == "any":
            self.kinds.add(kind)
        elif kind in ("deque", "list", "set", "frozenset"):
            self.kinds.add(kind)
            then(node.get("items_schema"))
        elif kind == "tuple":
            self.kinds.add(kind)
            for item in node.get("items_schema") or ():
                then(item)
        elif kind == "lax-or-strict" and self._deque_items(node) is not None:
            self.kinds.add("deque")
            then(self._deque_items(node))
        elif kind == "dict":
            self.kinds.add(kind)
            self.key_kinds.add(self._key_kind(node.get("keys_schema"), config, where))
            then(node.get("values_schema"))
        elif kind == "union":
            mode = node.get("mode")
            if mode not in (None, "smart", "left_to_right"):
                raise self._refuse(where, f"is a union in mode {_quoted_text(mode)}")
            self.kinds.add(kind)
            choices = [
                choice[0] if exact_isinstance(choice, (list, tuple)) else choice
                for choice in node.get("choices") or ()
            ]
            if self._recursive_untagged(node, choices):
                raise self._refuse(where, _RECURSIVE_UNION)
            for choice in choices:
                then(choice)
        elif kind == "tagged-union":
            self._check_discriminator(node.get("discriminator"), where)
            self.kinds.add(kind)
            choices = node.get("choices")
            for choice in choices.values() if exact_isinstance(choices, dict) else ():
                then(choice)
        elif kind == "model":
            self._read_model(node, config, then)
        elif kind == "typed-dict":
            self._read_typed_dict(node, then)
        elif kind == "dataclass":
            self._read_dataclass(node, then)
        else:
            raise self._refuse(
                where,
                _REFUSED_KINDS.get(
                    kind,
                    f"is a {kind or 'nameless'} schema a tool input cannot declare",
                ),
            )
        return after

    def _recursive_untagged(
        self, node: Mapping[str, Any], choices: Sequence[object]
    ) -> bool:
        """Whether an untagged union holds two members with keys and lies on a definition cycle.

        Validation tries each member in turn at every level, so such a union
        takes time exponential in its nesting. A union with None is a
        nullable node, not a union, and is never refused.
        """
        bearing = 0
        for choice in choices:
            target = self._resolve(choice)
            if exact_isinstance(target, dict) and self._holds_keys(target):
                bearing += 1
        if bearing < 2:
            return False
        stack: list[object] = list(_core_children(node))
        seen: set[int] = set()
        while stack:
            item = stack.pop()
            if item is node:
                return True
            if id(item) in seen or not exact_isinstance(item, dict):
                continue
            seen.add(id(item))
            if _core_kind(item) == "definition-ref":
                stack.append(self._resolve(item))
            else:
                stack.extend(_core_children(item))
        return False

    def _check_enum_shapes(self) -> None:
        """Refuse an Enum field or a Literal no model JSON satisfies, at any position.

        Model JSON carries an Enum member as its value, and validation is
        handed that value: a strict Enum field refuses it, and so does a
        Literal or union tag whose expected value is a member that is
        neither a str nor an int (a plain Enum or a Flag member). A strict
        field is strict on its own node or by the config of the model,
        TypedDict or dataclass that holds it; a strict container does not
        make its items strict.
        """
        stack: list[tuple[object, str, bool]] = [(self._core, self._name, False)]
        seen: set[tuple[int, bool]] = set()
        while stack:
            node, where, strict = stack.pop()
            if not exact_isinstance(node, dict) or (id(node), strict) in seen:
                continue
            seen.add((id(node), strict))
            kind = _core_kind(node)
            if kind in ("model", "typed-dict", "dataclass"):
                where = _class_name(node.get("cls"))
                strict = (
                    _class_config(node.get("cls")).get("strict") is True
                    or _core_config(node).get("strict") is True
                )
            if kind == "enum" and (strict or node.get("strict") is True):
                raise self._refuse(where, _STRICT_ENUM)
            if kind == "literal":
                for value in node.get("expected") or ():
                    if _unscalar_member(value):
                        raise self._refuse(where, _MEMBER_LITERAL)
            if kind == "tagged-union":
                tags = node.get("choices")
                for tag in tags if exact_isinstance(tags, dict) else ():
                    if _unscalar_member(tag):
                        raise self._refuse(where, _MEMBER_LITERAL)
            if kind == "definition-ref":
                stack.append((self._resolve(node), where, strict))
                continue
            for child, child_where in self._children_at(node, kind, where):
                stack.append((child, child_where, strict))

    def _through_after(self, node: object, target: str, where: str) -> dict[str, Any]:
        """The node of kind target under node, reached through after-validators only."""
        for _ in range(64):
            kind = _core_kind(node)
            if kind == target:
                return node  # type: ignore[return-value]
            if kind != "function-after":
                raise self._refuse(
                    where,
                    "has a class validator that runs before or around its "
                    "fields' validation (mode='before', 'wrap' or 'plain'); "
                    "use mode='after'",
                )
            self.kinds.add(kind)
            node = node.get("schema")  # type: ignore[union-attr]
        raise self._refuse(where, "nests more validators than a tool input takes")

    def _read_model(
        self, node: Mapping[str, Any], config: Mapping[str, Any], then: Any
    ) -> None:
        owner = _class_name(node.get("cls"))
        if node.get("custom_init"):
            raise self._refuse(owner, "defines its own __init__; declare fields only")
        own = node.get("config")
        own = own if exact_isinstance(own, dict) else {}
        self.kinds.add("model")
        if node.get("root_model"):
            then(node.get("schema"), owner, own)
            return
        fields_node = self._through_after(node.get("schema"), "model-fields", owner)
        self.kinds.add("model-fields")
        fields = fields_node.get("fields")
        self._read_fields(
            owner,
            own,
            [
                (exact_str(name), field)
                for name, field in (
                    fields.items() if exact_isinstance(fields, dict) else ()
                )
            ],
            then,
        )
        then(fields_node.get("extras_schema"), f"{owner}.(extra keys)", own)
        if fields_node.get("extras_keys_schema") is not None:
            self.key_kinds.add(
                self._key_kind(fields_node.get("extras_keys_schema"), own, owner)
            )

    def _read_typed_dict(self, node: Mapping[str, Any], then: Any) -> None:
        owner = _class_name(node.get("cls"))
        own = node.get("config")
        own = own if exact_isinstance(own, dict) else {}
        self.kinds.add("typed-dict")
        fields = node.get("fields")
        for name, field in fields.items() if exact_isinstance(fields, dict) else ():
            if (
                exact_isinstance(field, dict)
                and field.get("validation_alias") is not None
            ):
                raise self._refuse(
                    f"{owner}.{exact_str(name)}",
                    "is a TypedDict field with an alias; name the key itself, "
                    "or declare a model",
                )
        self._read_fields(
            owner,
            own,
            [
                (exact_str(name), field)
                for name, field in (
                    fields.items() if exact_isinstance(fields, dict) else ()
                )
            ],
            then,
        )
        then(node.get("extras_schema"), f"{owner}.(extra keys)", own)

    def _read_dataclass(self, node: Mapping[str, Any], then: Any) -> None:
        owner = _class_name(node.get("cls"))
        own = node.get("config")
        own = own if exact_isinstance(own, dict) else {}
        self.kinds.add("dataclass")
        args = self._through_after(node.get("schema"), "dataclass-args", owner)
        self.kinds.add("dataclass-args")
        fields = args.get("fields")
        self._read_fields(
            owner,
            own,
            [
                (exact_str(field.get("name", "")), field)
                for field in (fields if exact_isinstance(fields, list) else ())
                if exact_isinstance(field, dict) and field.get("init") is not False
            ],
            then,
        )

    def _read_fields(
        self,
        owner: str,
        config: Mapping[str, Any],
        fields: Sequence[tuple[str, object]],
        then: Any,
    ) -> None:
        """Check each field's one key, and that no two fields read one key."""
        reader: dict[str, str] = {}
        for name, field in fields:
            if not exact_isinstance(field, dict):
                continue
            where = f"{owner}.{name}"
            key = _field_key(name, field, config, where)
            other = reader.setdefault(key, name)
            if other != name:
                raise ConfigurationError(
                    f"{owner}: the key {key!r} is read by two fields, "
                    f"{other} and {name}"
                )
            then(field.get("schema"), where, config)

    def _check_discriminator(self, discriminator: object, where: str) -> None:
        if exact_isinstance(discriminator, str):
            return
        if (
            exact_isinstance(discriminator, list)
            and len(discriminator) == 1
            and exact_isinstance(discriminator[0], list)
            and len(discriminator[0]) == 1
            and exact_isinstance(discriminator[0][0], str)
        ):
            return
        raise self._refuse(
            where,
            "has a discriminator that is not a field (a callable "
            "Discriminator or a path); discriminate by a field",
        )

    def _deque_items(self, node: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """The items schema of a deque below pydantic 2.14 (a lax list wrapped by its deque validator), else None."""
        lax = node.get("lax_schema")
        if _core_kind(lax) != "function-wrap":
            return None
        if not _is_pydantic_function(_function_of(lax)):  # type: ignore[arg-type]
            return None
        inner = lax.get("schema")  # type: ignore[union-attr]
        if _core_kind(inner) != "list":
            return None
        items = inner.get("items_schema")
        return items if exact_isinstance(items, dict) else {"type": "any"}

    def _key_kind(self, keys: object, config: Mapping[str, Any], where: str) -> str:
        """The kind of a map's key schema (_KEY_KINDS), or a refusal."""
        kind = _classify_key(self._resolve(keys))
        if kind is None:
            raise self._refuse(
                where,
                "is a map whose keys are not plain text or integers (a validator "
                "on the key, or a float, bool, date, UUID or tuple key); key it "
                "by str or int",
            )
        if kind == "int-literal":
            raise self._refuse(
                where,
                "is a map keyed by a Literal of integers, which validation "
                "never matches with a JSON key (JSON keys are text); key it by "
                "int or an IntEnum",
            )
        node = self._resolve(keys)
        rewrites = kind == "str" and (
            any(node.get(flag) for flag in _KEY_REWRITES)  # type: ignore[union-attr]
            or any(config.get(flag) for flag in _CONFIG_KEY_REWRITES)
        )
        if rewrites:
            raise self._refuse(
                where,
                "is a map whose keys validation matches by a pattern or "
                "rewrites (lower or upper case, stripped space, numbers made "
                "text); key it by plain str and normalize in the tool",
            )
        return kind


# Settings on a str key schema, and in the config, under which validation
# matches a key by a pattern or rewrites it, so two keys the model wrote
# could become one.
_KEY_REWRITES = (
    "pattern",
    "to_lower",
    "to_upper",
    "strip_whitespace",
    "coerce_numbers_to_str",
)
_CONFIG_KEY_REWRITES = (
    "str_to_lower",
    "str_to_upper",
    "str_strip_whitespace",
    "coerce_numbers_to_str",
)


def _classify_key(node: object) -> Optional[str]:
    """The _KEY_KINDS kind of a resolved map key schema, or None when it is not one."""
    if node is None:
        return "any"
    kind = _core_kind(node)
    if kind in ("any", "str", "int"):
        return kind
    if kind == "literal":
        expected = node.get("expected")  # type: ignore[union-attr]
        if not exact_isinstance(expected, list) or not expected:
            return None
        if all(type(item) is str for item in expected):
            return "str-literal"
        if all(type(item) is int for item in expected):
            return "int-literal"
        return None
    if kind == "enum":
        sub_type = node.get("sub_type")  # type: ignore[union-attr]
        if sub_type == "str":
            return "str-enum"
        if sub_type == "int":
            return "int-enum"
    return None


def _field_key(
    name: str, field: Mapping[str, Any], config: Mapping[str, Any], where: str
) -> str:
    """The one key validation reads a field by: its alias, or its name; a refusal for any other spelling."""
    alias = field.get("validation_alias")
    if alias is None:
        return name
    if exact_isinstance(alias, str):
        key = exact_str(alias)
    elif (
        exact_isinstance(alias, list)
        and len(alias) == 1
        and exact_isinstance(alias[0], list)
        and len(alias[0]) == 1
        and exact_isinstance(alias[0][0], str)
    ):
        key = exact_str(alias[0][0])
    elif (
        exact_isinstance(alias, list)
        and len(alias) > 1
        and all(exact_isinstance(path, list) for path in alias)
    ):
        raise ConfigurationError(
            f"{where} reads its value under several spellings (AliasChoices "
            "with more than one choice); declare one alias="
        )
    else:
        raise ConfigurationError(
            f"{where} reads its value from a path (AliasPath); declare a "
            "field with alias= for each key the input has"
        )
    if config.get("validate_by_alias", True) is False or config.get("validate_by_name"):
        raise ConfigurationError(
            f"{where} has an alias but its class also validates by name "
            "(populate_by_name or validate_by_name) or not by alias "
            "(validate_by_alias=False); a field is read under one key, so "
            "declare one alias= and neither setting"
        )
    return key


class _InputSchemaGenerator(GenerateJsonSchema):
    """pydantic's JSON Schema generator, with every object level closed or open by the extra setting validation applies.

    The grammar check has already made each property name the key
    validation reads. Each class-level hook (model, TypedDict, dataclass)
    states additionalProperties from the config the core schema carries
    for that class, a TypedDict or stdlib dataclass with no config of its
    own taking its parent's. A dataclass field with no init argument is
    left out, and an integer-keyed map names its keys by the plain-integer
    pattern.
    """

    def generate(
        self, schema: Any, mode: JsonSchemaMode = "validation"
    ) -> dict[str, Any]:
        self._core_refs: dict[str, Mapping[str, Any]] = {}
        stack: list[object] = [schema]
        while stack:
            node = stack.pop()
            if exact_isinstance(node, dict):
                ref = node.get("ref")
                if exact_isinstance(ref, str):
                    self._core_refs.setdefault(ref, node)
                stack.extend(node.values())
            elif exact_isinstance(node, list) or exact_isinstance(node, tuple):
                stack.extend(node)
        return super().generate(schema, mode)

    def model_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().model_schema(schema)
        if not schema.get("root_model"):
            # A RootModel field is its root value; it has no level of its own.
            _close_level(json_schema, _core_config(schema))
        return json_schema

    def typed_dict_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().typed_dict_schema(schema)
        _close_level(json_schema, _core_config(schema))
        return json_schema

    def dataclass_args_schema(self, schema: Any) -> dict[str, Any]:
        # Validation never reads a field that takes no init argument.
        kept: Any = {
            **schema,
            "fields": [
                field for field in schema["fields"] if field.get("init") is not False
            ],
        }
        return super().dataclass_args_schema(kept)

    def dataclass_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().dataclass_schema(schema)
        _close_level(json_schema, _core_config(schema))
        return json_schema

    def dict_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().dict_schema(schema)
        keys: Any = schema.get("keys_schema")
        for _ in range(len(self._core_refs) + 1):
            if _core_kind(keys) != "definition-ref":
                break
            ref = keys.get("schema_ref")
            keys = self._core_refs.get(ref) if exact_isinstance(ref, str) else None
        if _classify_key(keys) in _INTEGER_KEY_KINDS:
            json_schema["propertyNames"] = dict(_INTEGER_KEY_NAMES)
        return json_schema


def _core_config(node: Mapping[str, Any]) -> Mapping[str, Any]:
    """The validation config a core schema class node carries."""
    config = node.get("config")
    return config if exact_isinstance(config, dict) else {}


def _close_level(json_schema: dict[str, Any], config: Mapping[str, Any]) -> None:
    """State which other keys an object level takes: none, unless validation keeps them (extra="allow")."""
    if config.get("extra_fields_behavior") == "allow":
        if not exact_isinstance(json_schema.get("additionalProperties"), dict):
            json_schema["additionalProperties"] = True
    else:
        json_schema["additionalProperties"] = False


def _members(given: object) -> list[object]:
    """The members of an array value, read through the base type so no override runs."""
    for base in _ARRAY_TYPES:
        if exact_isinstance(given, base):
            iterate: Any = base.__iter__
            return list(iterate(given))
    return []


# The values a JSON key, and a plain enum member's value that stands for
# the member, may be, by exact type.
_JSON_SCALARS = (str, int, float, bool, type(None))

# The iterable values pydantic validates as scalars. Of pydantic's standard
# leaf types (the list tests/core/test_tool_input_normalize.py keeps beside
# its specification test), these are the only ones that register as a tool
# input field and whose validated value is an iterable that is not text.
# The wire dump writes them as their text, so no validator iterates one.
ITERABLE_SCALARS: tuple[type, ...] = (ipaddress.IPv4Network, ipaddress.IPv6Network)

_TOO_DEEP = f"the value nests deeper than {MAX_JSON_DEPTH} levels or refers to itself"


def _defines_iteration(kind: type) -> bool:
    """Whether a class, or a class it derives from, defines __iter__ or __getitem__ in its own dict.

    Those are the methods iter() and pydantic's array validators call, so
    such a value is iterable; it is read by the class dicts alone, never by
    an attribute lookup that could run the value's own code.
    """
    try:
        return any(
            "__iter__" in vars(cls) or "__getitem__" in vars(cls)
            for cls in kind.__mro__
        )
    except Exception:  # a class whose dicts cannot be read is refused, never read
        return True


def _class_dict_has(kind: type, name: str) -> bool:
    """Whether name is in the own dict of kind or a class it derives from."""
    try:
        return any(name in vars(cls) for cls in kind.__mro__)
    except Exception:  # a class whose dicts cannot be read declares nothing
        return False


def _enum_carries_items(kind: type) -> bool:
    """Whether an Enum class mixes in a container, a model, a dataclass or iteration of its own.

    Such a member is read like any other value of its real type; a member
    of any other Enum is a leaf. The enum module's own classes (Flag
    defines __iter__) are not mixins.
    """
    try:
        for cls in kind.__mro__:
            if cls is object or cls.__module__ == "enum":
                continue
            if issubclass(cls, _ARRAY_TYPES + (dict, BaseModel)):
                return True
            names = vars(cls)
            if "__dataclass_fields__" in names:
                return True
            if "__iter__" in names or "__getitem__" in names:
                return True
    except Exception:  # an Enum whose classes cannot be read is not a leaf
        return True
    return False


def _check_utf8(text: str) -> None:
    """Refuse text that is not valid UTF-8 (a lone surrogate), which no JSON writer can carry."""
    try:
        str.encode(text, "utf-8")
    except UnicodeEncodeError as exc:
        raise ConfigurationError(
            "a text value or key is not valid UTF-8 text (it holds a lone surrogate)"
        ) from exc


def _json_key(key: object) -> object:
    """A dict key as JSON writes it: a JSON scalar by exact type, an Enum key as its value, a str subclass as its text; any other key is refused by its type."""
    kind = type(key)
    if kind in _JSON_SCALARS:
        if kind is str:
            _check_utf8(key)  # type: ignore[arg-type]
        return key
    if issubclass(kind, enum.Enum):
        try:
            held = object.__getattribute__(key, "_value_")
        except AttributeError:
            held = key
        if type(held) in _JSON_SCALARS:
            if type(held) is str:
                _check_utf8(held)
            return held
        if issubclass(type(held), str):
            return _json_key(exact_str(held))
    elif issubclass(kind, str):
        return _json_key(exact_str(key))
    raise ConfigurationError(
        f"a {type_name(key)} dict key is not a JSON key; send text keys"
    )


class _WireDump:
    """input_wire_dump: a value read by its real type in the input language, dumped under wire keys.

    core is the core schema the value stands at (None where it is not
    known), so a field is written under its wire key and a JSON text field
    is told apart. validated says the value is held by a model or a pydantic
    dataclass instance, whose JSON text fields hold the decoded value; a
    JSON text field anywhere else holds the text the caller wrote.
    """

    def __init__(self) -> None:
        # The RootModel instances being dumped, so one that holds itself is
        # refused instead of followed.
        self._roots: set[int] = set()

    def dump(
        self,
        value: object,
        core: object,
        defs: Mapping[str, Any],
        depth: int,
        validated: bool = False,
    ) -> Any:
        if value is None:
            return None
        core, defs = _through_wrappers(core, defs)
        if _core_kind(core) == "model" and core.get("root_model"):  # type: ignore[union-attr]
            # A RootModel position reads its value as the root's.
            core, defs = _through_wrappers(core.get("schema"), defs)  # type: ignore[union-attr]
        if _core_kind(core) == "json":
            content_core = core.get("schema")  # type: ignore[union-attr]
            if validated:
                inner = self.dump(value, content_core, defs, depth, True)
                return json.dumps(to_jsonable_python(inner))
            if exact_isinstance(value, str):
                # The text the caller wrote is read like any JSON text of a
                # tool input (read_json_strict), so a repeated key in it is
                # refused, and written again from what was read.
                text = exact_str(value)
                _check_utf8(text)
                content = self.dump(read_json_strict(text), content_core, defs, depth)
                return json.dumps(content)
        kind = type(value)
        if issubclass(kind, str):
            _check_utf8(value)  # type: ignore[arg-type]
            return value
        if issubclass(kind, (bytes, bytearray)):
            return value
        if issubclass(kind, enum.Enum) and not _enum_carries_items(kind):
            # A member is written as its value, as model JSON carries it, so
            # validation checks the value against the field: an int field
            # refuses a member whose value is text.
            held = object.__getattribute__(value, "_value_")
            return self.dump(held, core, defs, depth, validated)
        if issubclass(kind, ITERABLE_SCALARS):
            network: Any = (
                ipaddress.IPv4Network
                if issubclass(kind, ipaddress.IPv4Network)
                else ipaddress.IPv6Network
            )
            return network.__str__(value)
        if issubclass(kind, RootModel):
            return self._root(value, depth)  # type: ignore[arg-type]
        model = issubclass(kind, BaseModel)
        dataclass_instance = not model and _class_dict_has(kind, "__dataclass_fields__")
        mapping = issubclass(kind, dict)
        array = issubclass(kind, _ARRAY_TYPES)
        if not (model or dataclass_instance or mapping or array):
            if _defines_iteration(kind):
                raise ConfigurationError(
                    f"a {type_name(value)} value is not a JSON container; "
                    "send a dict or a list"
                )
            return value
        if depth + 1 > MAX_JSON_DEPTH:
            raise ConfigurationError(_TOO_DEEP)
        if model:
            return self._model(value, depth)  # type: ignore[arg-type]
        if dataclass_instance:
            return self._dataclass(value, core, defs, depth, validated)
        if mapping:
            return self._dict(value, core, defs, depth, validated)  # type: ignore[arg-type]
        return self._items(value, core, defs, depth, validated)

    def _root(self, value: BaseModel, depth: int) -> Any:
        """A RootModel instance as its root, at its own position (a root is not a level)."""
        marker = id(value)
        if marker in self._roots:
            raise ConfigurationError(_TOO_DEEP)
        self._roots.add(marker)
        try:
            node, defs = _through_wrappers(_core_of_class(type(value)), {})
            stored = _stored_fields(value)
            root_core = node.get("schema") if exact_isinstance(node, dict) else None
            return self.dump(dict.get(stored, "root"), root_core, defs, depth, True)
        finally:
            self._roots.discard(marker)

    def _model(self, value: BaseModel, depth: int) -> Any:
        cls = type(value)
        node, defs = _through_wrappers(_core_of_class(cls), {})
        fields_node, config = _fields_of(node, "model-fields")
        stored = _stored_fields(value)
        core_fields = fields_node.get("fields") if fields_node is not None else None
        dumped: dict[Any, Any] = {}
        for name in cls.model_fields:
            if not dict.__contains__(stored, name):
                continue
            field = (
                core_fields.get(name) if exact_isinstance(core_fields, dict) else None
            )
            dumped[_wire_key(name, field, config)] = self.dump(
                dict.__getitem__(stored, name),
                field.get("schema") if exact_isinstance(field, dict) else None,
                defs,
                depth + 1,
                True,
            )
        try:
            extras = object.__getattribute__(value, "__pydantic_extra__")
        except AttributeError:
            extras = None
        if extras is None:
            return dumped
        if not exact_isinstance(extras, dict):
            raise ConfigurationError(
                f"a {type_name(value)} instance holds extra keys that are not a dict"
            )
        extras_core = (
            fields_node.get("extras_schema") if fields_node is not None else None
        )
        for key, item in dict.items(extras):
            dumped[_json_key(key)] = self.dump(item, extras_core, defs, depth + 1, True)
        return dumped

    def _dataclass(
        self,
        value: object,
        core: object,
        defs: Mapping[str, Any],
        depth: int,
        validated: bool,
    ) -> Any:
        kind = type(value)
        own = _core_of_class(kind)
        if own is not None:
            core, defs = _through_wrappers(own, {})
            # A pydantic dataclass instance was validated when it was built.
            validated = validated or _class_dict_has(kind, "__pydantic_validator__")
        args, config = _fields_of(core, "dataclass-args")
        dumped: dict[Any, Any] = {}
        if args is None:
            for item in dataclasses.fields(kind):  # type: ignore[arg-type]
                if not item.init:
                    continue
                try:
                    held = object.__getattribute__(value, item.name)
                except AttributeError:
                    continue
                dumped[item.name] = self.dump(held, None, defs, depth + 1, validated)
            return dumped
        for field in args.get("fields") or ():
            if not exact_isinstance(field, dict) or field.get("init") is False:
                continue
            name = exact_str(field.get("name", ""))
            try:
                held = object.__getattribute__(value, name)
            except AttributeError:
                continue
            dumped[_wire_key(name, field, config)] = self.dump(
                held, field.get("schema"), defs, depth + 1, validated
            )
        return dumped

    def _dict(
        self,
        value: dict[Any, Any],
        core: object,
        defs: Mapping[str, Any],
        depth: int,
        validated: bool,
    ) -> Any:
        kind = _core_kind(core)
        node: Mapping[str, Any] = core if exact_isinstance(core, dict) else {}
        fields = node.get("fields") if kind == "typed-dict" else None
        values_core = node.get("values_schema") if kind == "dict" else None
        extras_core = node.get("extras_schema") if kind == "typed-dict" else None
        if kind in ("model", "dataclass"):
            # A dict given where a model or a dataclass stands: each key is
            # read as the field validation reads under it.
            fields, extras_core = _fields_by_wire_key(node, kind)
        integer_keys = False
        if kind == "dict":
            keys_node, _ = _through_wrappers(node.get("keys_schema"), defs)
            integer_keys = _classify_key(keys_node) in _INTEGER_KEY_KINDS
        numbers: set[int] = set()
        dumped: dict[Any, Any] = {}
        for key, item in dict.items(value):
            out_key = _json_key(key)
            if integer_keys:
                # Validation reads "01", "+1" and " 1" as 1, so two keys the
                # model wrote could name one entry; the published schema
                # takes each integer once, in plain form, and so does this.
                number = _plain_integer(out_key)
                if number is None or number in numbers:
                    shown = repr(bounded(out_key, _QUOTED_KEY_CHARS))
                    raise ConfigurationError(
                        f"the integer-keyed map key {shown} is not an integer "
                        "in plain form (1, never 01 or +1) or names an integer "
                        "another key names"
                    )
                numbers.add(number)
            if exact_isinstance(fields, dict):
                field = fields.get(out_key)
                item_core = (
                    field.get("schema")
                    if exact_isinstance(field, dict)
                    else extras_core
                )
            else:
                item_core = values_core
            dumped[out_key] = self.dump(item, item_core, defs, depth + 1, validated)
        return dumped

    def _items(
        self,
        value: object,
        core: object,
        defs: Mapping[str, Any],
        depth: int,
        validated: bool,
    ) -> list[Any]:
        kind = _core_kind(core)
        node: Mapping[str, Any] = core if exact_isinstance(core, dict) else {}
        positional: Sequence[object] = ()
        variadic: Optional[int] = None
        every: object = None
        if kind in ("deque", "list", "set", "frozenset"):
            every = node.get("items_schema")
        elif kind == "tuple":
            items = node.get("items_schema")
            positional = items if exact_isinstance(items, list) else ()
            index = node.get("variadic_item_index")
            variadic = index if exact_isinstance(index, int) else None
        elif kind == "lax-or-strict":
            lax = node.get("lax_schema")
            inner = lax.get("schema") if exact_isinstance(lax, dict) else None
            every = inner.get("items_schema") if exact_isinstance(inner, dict) else None
        dumped: list[Any] = []
        for index, item in enumerate(_members(value)):
            if not positional:
                item_core = every
            elif variadic is not None and index >= variadic:
                item_core = positional[variadic]
            else:
                item_core = positional[index] if index < len(positional) else None
            dumped.append(self.dump(item, item_core, defs, depth + 1, validated))
        return dumped


# The longest map key a refusal quotes.
_QUOTED_KEY_CHARS = 80


def _plain_integer(key: object) -> Optional[int]:
    """The integer a map key names: an int, or text in plain integer form; else None."""
    if type(key) is int:
        return key
    if type(key) is not str:
        return None
    digits = key[1:] if key.startswith("-") else key
    if not digits or not digits.isascii() or not digits.isdigit():
        return None
    if len(digits) > 1 and digits[0] == "0":
        return None
    try:
        return int(key)
    except ValueError:
        # More digits than the interpreter converts.
        return None


def _fields_by_wire_key(
    node: Mapping[str, Any], kind: str
) -> tuple[dict[str, Any], object]:
    """A model or dataclass core node's fields by the key validation reads each under, and its extra keys' schema."""
    target = "model-fields" if kind == "model" else "dataclass-args"
    fields_node, config = _fields_of(node, target)
    if fields_node is None:
        return {}, None
    listed = fields_node.get("fields")
    if exact_isinstance(listed, dict):
        named = list(listed.items())
    elif exact_isinstance(listed, list):
        named = [
            (field.get("name"), field)
            for field in listed
            if exact_isinstance(field, dict) and field.get("init") is not False
        ]
    else:
        named = []
    by_key = {
        _wire_key(exact_str(name), field, config): field
        for name, field in named
        if exact_isinstance(name, str)
    }
    return by_key, fields_node.get("extras_schema")


def _stored_fields(value: object) -> dict[Any, Any]:
    """A model instance's stored fields, read as a dict without calling the instance's own methods."""
    stored = object.__getattribute__(value, "__dict__")
    if not exact_isinstance(stored, dict):
        raise ConfigurationError(
            f"a {type_name(value)} instance stores its fields in something other than a dict"
        )
    return stored


def validate_tool_input(
    schema: type[_InputModel], value: object, *, tool_name: str
) -> _InputModel:
    """The one validation of a tool's input: value read as its wire dump, then validated once by pydantic.

    value is what a caller hands a tool: a dict, a model instance (of the
    tool's input_schema or any other class) or JSON text, read by
    read_json_strict (exactly one JSON value, nothing repaired). It is read
    as input_wire_dump writes it, in the input language that function
    states, and that dump is validated once with pydantic's validation-time
    extra="forbid", so an undeclared key is refused at any depth; a schema
    that declares extra="allow" at a level validates with its declared
    configuration instead (the grammar makes every level of it declare
    extra). An Enum member is read as its value, as model JSON carries it,
    so an Any field receives the value, not the member. The tool receives
    the validated instance, never the caller's object, except a
    non-container value inside an Any field.

    Every refusal is a ToolInputValidationError carrying the tool name and
    the schema hint. Pydantic's errors are written by input_errors_message,
    whose text names the input's paths and keys and quotes none of its
    values; a value outside the input language, text that is not one JSON
    value and any other failure inside are refused the same way. The one
    text fairlib quotes as written is an adopter validator's own message:
    what that validator puts in its message is its own.

    Raises:
        ToolInputValidationError: when the input is refused.
        ConfigurationError: when schema is not a tool input schema (as
            input_json_schema), which is a declaration defect, not an input.
    """
    # The renderers live in fairlib.core.prompts, which reads this module's
    # schemas, so they are imported where the refusal is written.
    from fairlib.core.prompts.schema_render import (
        input_errors_message,
        render_schema_hint,
    )

    allow = _declares_allow(schema)
    text: Optional[str] = exact_str(value) if exact_isinstance(value, str) else None
    wire: Any = None
    try:
        given = read_json_strict(text) if text is not None else value
        wire = _WireDump().dump(given, _core_of_class(schema), {}, 0)
        return schema.model_validate(wire, extra=None if allow else "forbid")
    except ValidationError as exc:
        failure: Exception = exc
        message = input_errors_message(
            tool_name, schema, exc.errors(include_input=False, include_url=False)
        )
    except PlannerParseError as exc:
        failure = exc
        message = (
            f"Input for tool '{tool_name}' is not one JSON object the tool can "
            f"read: {bounded(exception_text(exc), _REASON_CHARS)}"
        )
    except ConfigurationError as exc:
        failure = exc
        message = (
            f"Input for tool '{tool_name}' cannot be read as a tool input: "
            f"{bounded(exception_text(exc), _REASON_CHARS)}"
        )
    except RecursionError as exc:
        failure = exc
        message = (
            f"Input for tool '{tool_name}' cannot be read as a tool input: {_TOO_DEEP}"
        )
    # A validator or a value raising its own error is refused typed.
    except Exception as exc:
        failure = exc
        message = (
            f"Input for tool '{tool_name}' did not match its schema "
            f"{exact_str(schema.__name__)}: {exception_type_name(exc)}: "
            f"{bounded(exception_text(exc), _REASON_CHARS)}"
        )
    raise ToolInputValidationError(
        message,
        tool_name=tool_name,
        raw_output=text if text is not None else _raw_text(wire),
        schema_hint=render_schema_hint(schema),
    ) from failure


# The longest reason a refusal quotes from the failure inside it.
_REASON_CHARS = 300


def _raw_text(wire: object) -> Optional[str]:
    """The wire dump as JSON text for a refusal's raw_output, a value JSON cannot write named by its type; None when there is no dump."""
    if wire is None:
        return None
    try:
        return json.dumps(wire, default=lambda item: f"<{type_name(item)}>")
    # An integer too long to write, say; the type still says what it was.
    except Exception:
        return f"<{type_name(wire)}>"


def _declares_allow(schema: object) -> bool:
    """Whether a tool input schema declares extra="allow" at any level (built and checked on first use)."""
    _key_schema(schema)
    return bool(_ALLOWS.get(schema))  # type: ignore[call-overload]


def _core_of_class(cls: type) -> object:
    """The core schema a pydantic class carries, read from the class dicts so no lookup hook runs; None for any other class."""
    try:
        for klass in cls.__mro__:
            core = vars(klass).get("__pydantic_core_schema__")
            if core is not None:
                return core if exact_isinstance(core, dict) else None
    except Exception:  # a class whose dicts cannot be read carries no schema
        return None
    return None


def _through_wrappers(
    core: object, defs: Mapping[str, Any]
) -> tuple[object, Mapping[str, Any]]:
    """core with its definitions, references, defaults, optionals and after-validators passed through, and the definitions in scope."""
    for _ in range(64):
        kind = _core_kind(core)
        node: Mapping[str, Any] = core if exact_isinstance(core, dict) else {}
        if kind == "definitions":
            listed = {
                definition["ref"]: definition
                for definition in node.get("definitions") or ()
                if exact_isinstance(definition, dict)
                and exact_isinstance(definition.get("ref"), str)
            }
            defs = {**defs, **listed}
            core = node.get("schema")
        elif kind == "definition-ref":
            core = defs.get(node.get("schema_ref"))  # type: ignore[arg-type]
        elif kind in ("default", "nullable", "function-after"):
            core = node.get("schema")
        else:
            return core, defs
    return core, defs


def _fields_of(
    core: object, target: str
) -> tuple[Optional[dict[str, Any]], Mapping[str, Any]]:
    """The model-fields or dataclass-args node under a class node, and the class's config."""
    config = _core_config(core) if exact_isinstance(core, dict) else {}
    node = core
    for _ in range(64):
        kind = _core_kind(node)
        if kind == target:
            return node, config  # type: ignore[return-value]
        if kind is None:
            return None, config
        node = node.get("schema")  # type: ignore[union-attr]
    return None, config


def _wire_key(name: str, field: object, config: Mapping[str, Any]) -> str:
    """The key a field is written under: its one-key validation alias, else its name."""
    if (
        not exact_isinstance(field, dict)
        or config.get("validate_by_alias", True) is False
    ):
        return name
    alias = field.get("validation_alias")
    if exact_isinstance(alias, str):
        return exact_str(alias)
    if exact_isinstance(alias, list):
        for path in alias:
            if (
                exact_isinstance(path, list)
                and len(path) == 1
                and exact_isinstance(path[0], str)
            ):
                return exact_str(path[0])
    return name


def _grammar_nodes(schema: type[BaseModel]) -> tuple[frozenset[str], frozenset[str]]:
    """The accepted core kinds and map key kinds schema's grammar check met (a test hook)."""
    check = _GrammarCheck(_core_schema(schema), exact_str(schema.__name__))
    check.run()
    return frozenset(check.kinds), frozenset(check.key_kinds)
