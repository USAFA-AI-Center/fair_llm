"""The keys a tool's input takes, read from its input JSON Schema.

A tool's input_schema is declared once, as a pydantic model. Its JSON
Schema, built here by input_json_schema, is the one description of the
keys the tool takes: the tool catalog renders it, the executor compares a
tool input's keys with it before validation (undeclared_input_keys), and an
MCP server publishes it.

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
class validated under two extra settings, a custom __init__, a callable
discriminator, and a custom JSON Schema hook (WithJsonSchema,
SkipJsonSchema, a custom __get_pydantic_json_schema__, or a json_schema_extra
that is callable or sets a structural keyword). A leaf value (text, a
number, a date, a path, an enum) is accepted with any validators but a
plain one.

The published schema is standard JSON Schema: every object level states
additionalProperties (false unless it declares extra="allow"), and an
integer-keyed map names its keys by the pattern of a plain integer.
"""

from __future__ import annotations

import collections.abc
import copy
import dataclasses
import enum
import json
import weakref
from collections import deque
from typing import Any, Iterable, Mapping, Optional, Sequence

from pydantic import BaseModel, RootModel
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, model_json_schema
from pydantic_core import to_jsonable_python

from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.json_utils import MAX_JSON_DEPTH, read_json_value
from fairlib.core.limits import exact_isinstance, exact_str, exception_text, type_name

__all__ = [
    "input_json_schema",
    "input_schema_keys",
    "input_schema_required",
    "input_wire_dump",
    "is_json_text",
    "resolve_ref",
    "undeclared_input_keys",
]

# The JSON Schema of each input_schema class, built once per class.
_SCHEMAS: "weakref.WeakKeyDictionary[type, dict[str, Any]]" = (
    weakref.WeakKeyDictionary()
)

# The propertyNames of an integer-keyed map: a plain integer, no sign but a
# leading minus, no leading zero, no space. The walker reads a map as
# integer-keyed only when its propertyNames equals this exactly.
_INTEGER_KEY_NAMES: Mapping[str, str] = {"pattern": "^-?(0|[1-9][0-9]*)$"}

_LOCAL_REF = "#/$defs/"

# The JSON types a given value can be read as, by the real type of the value.
_ARRAY_TYPES = (list, tuple, deque, set, frozenset)
_CONTAINER_TYPES = (dict,) + _ARRAY_TYPES

# The core schema kinds a tool input may use where keys can occur, and the
# kinds of map key it may use. A test ties both sets to the generated
# grammar of tests/core/test_tool_input_keys_differential.py.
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
        "dataclass",
        "dataclass-args",
        "dict",
        "frozenset",
        "generator",
        "json",
        "list",
        "model",
        "model-fields",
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
}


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


def undeclared_input_keys(value: object, schema: object) -> tuple[str, ...]:
    """The dotted paths of the keys in value that the schema's input JSON Schema does not take.

    value is a tool input as the model wrote it: dicts, lists and scalars.
    It is compared, before validation, with input_json_schema(schema), at
    every depth, by the standard reading of the schema. An object level
    takes the keys its properties name and, unless additionalProperties is
    false, any other key (a schema there is read for each other key's
    value); a key that is not text is undeclared. A map takes any key; an
    integer-keyed map takes each integer once, written in plain form (1,
    never 01 or +1) or as an int. An array's members are read by position
    (prefixItems) and then as its items, whatever the container (a list,
    tuple, set or deque). A JSON string field's text (Json) is decoded and
    read as its content schema; text the decoder refuses (a repeated key,
    nesting too deep, literal backslashes mixed with letter escapes) is
    undeclared at the field's path. A union reads the member a
    discriminator tag names when there is one; otherwise every member the
    value could be read as (one of the value's JSON type, not missing one of
    its required keys, not holding a different constant under one of its
    keys) must take each key, so a key only some such members take is
    undeclared. When no member remains, every member of the value's JSON
    type is read.

    Where the schema takes no object (a text, number, boolean or null
    field, or a union with no object member), every key of an object given
    there is undeclared; where it takes no array, an array's members are
    read against the same schema. A container that is not a dict, list,
    tuple, set, frozenset or deque (a mapping proxy, a UserDict, a
    generator, a model instance) is undeclared at its path, never passed
    unread.

    A path joins keys and list indexes with dots; a key that is not text is
    named by its type. The walk keeps its own stack and reads each
    container once against each schema node, so neither depth nor nested
    unions recurse or repeat.

    Raises:
        ConfigurationError: as input_json_schema.
    """
    root = _key_schema(schema)
    return tuple(_Walk(_definitions(root)).run(value, root))


def input_wire_dump(instance: object) -> Any:
    """An input_schema instance as the tool input a model would write for it: every key its wire key.

    A model gives each field under its wire key (its alias, or its name)
    plus its extra keys as they are, a RootModel its root, a dataclass each
    field its constructor takes, a dict its keys (an Enum key as its value)
    with each value dumped, and a list, tuple, set, frozenset or deque a
    list. A JSON text field (Json) gives its value as JSON text again. Any
    other value is kept as it is. The result is compared with the tool's
    input JSON Schema like any tool input, so a dump the schema does not
    take is refused, never passed.

    Raises:
        ConfigurationError: when the value nests deeper than MAX_JSON_DEPTH.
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
    _GrammarCheck(_core_schema(schema), name).run()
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
    validators refused anywhere, and for a class validated under two extra
    settings; then it reads every node that can hold keys against the
    accepted kinds. kinds and key_kinds are the accepted core kinds and map
    key kinds it met.
    """

    def __init__(self, core: Mapping[str, Any], name: str) -> None:
        self._core = core
        self._name = name
        self._refs: dict[str, dict[str, Any]] = {}
        self._key_bearing: dict[int, bool] = {}
        self.kinds: set[str] = set()
        self.key_kinds: set[str] = set()

    def run(self) -> None:
        self._collect()
        self._walk()

    def _refuse(self, where: str, what: str) -> ConfigurationError:
        return ConfigurationError(f"{where} {what}")

    def _collect(self) -> None:
        """Index every definition, and refuse the hooks and settings refused anywhere."""
        root = self._core
        if _core_kind(root) == "definitions":
            for definition in root.get("definitions") or ():
                if exact_isinstance(definition, dict):
                    ref = definition.get("ref")
                    if exact_isinstance(ref, str):
                        self._refs.setdefault(exact_str(ref), definition)
        behaviors: dict[str, set[str]] = {}
        owners: dict[str, str] = {}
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
                where = _class_name(node.get("cls"))
                if _structural_extra(
                    _class_config(node.get("cls")).get("json_schema_extra")
                ):
                    raise self._refuse(
                        where,
                        "has a json_schema_extra that is callable or sets a "
                        "structural keyword; describe fields with Field(description=...)",
                    )
                if kind != "model" and exact_isinstance(ref, str):
                    config = node.get("config")
                    extra = (
                        config.get("extra_fields_behavior")
                        if exact_isinstance(config, dict)
                        else None
                    )
                    behaviors.setdefault(exact_str(ref), set()).add(
                        exact_str(extra) if exact_isinstance(extra, str) else "ignore"
                    )
                    owners[exact_str(ref)] = where
            self._check_hooks(node, where)
            for child, child_where in self._children_at(node, kind, where):
                stack.append((child, child_where))
        for ref, seen_behaviors in behaviors.items():
            if len(seen_behaviors) > 1:
                raise self._refuse(
                    owners[ref],
                    "is validated under two extra settings (it declares none "
                    "and its parents differ); give it its own "
                    "__pydantic_config__",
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
        elif kind in ("list", "set", "frozenset"):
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
            for choice in node.get("choices") or ():
                then(choice[0] if exact_isinstance(choice, (list, tuple)) else choice)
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
        """The items schema of pydantic's deque (a lax list wrapped by pydantic's deque validator), else None."""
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


# A parent chain for a key path: (parent, segment). The dotted text is built
# only for a refused key.
_Where = Optional[tuple[Any, str]]


def _dotted(where: _Where) -> str:
    parts: list[str] = []
    while where is not None:
        where, part = where
        parts.append(part)
    return ".".join(reversed(parts))


def _segment(key: object) -> str:
    if exact_isinstance(key, str):
        return exact_str(key)
    if type(key) is int:
        return str(key)
    return f"<{type_name(key)} key>"


def _json_types(node: Mapping[str, Any]) -> Optional[set[str]]:
    """The JSON types a node takes: its type keyword, else the types of its const or enum values; None when it names none."""
    declared = node.get("type")
    if exact_isinstance(declared, str):
        return {exact_str(declared)}
    if exact_isinstance(declared, list):
        return {exact_str(item) for item in declared if exact_isinstance(item, str)}
    if "const" in node:
        values: object = [node["const"]]
    else:
        values = node.get("enum")
    if not exact_isinstance(values, list):
        return None
    return {_json_type_of(value) for value in values}


def _json_type_of(value: object) -> str:
    if value is None:
        return "null"
    if exact_isinstance(value, bool):
        return "boolean"
    if exact_isinstance(value, int):
        return "integer"
    if exact_isinstance(value, float):
        return "number"
    if exact_isinstance(value, str):
        return "string"
    if exact_isinstance(value, dict):
        return "object"
    return "array"


def _foreign_container(given: object) -> bool:
    """Whether given holds keys or items but is not a dict, list, tuple, set, frozenset or deque."""
    if exact_isinstance(given, _CONTAINER_TYPES):
        return False
    kind = type(given)
    try:
        if issubclass(kind, (str, bytes, bytearray, memoryview)):
            return False
        return issubclass(kind, (collections.abc.Mapping, collections.abc.Iterable))
    except Exception:
        return True


def _members(given: object) -> list[object]:
    """The members of an array value, read through the base type so no override runs."""
    for base in _ARRAY_TYPES:
        if exact_isinstance(given, base):
            iterate: Any = base.__iter__
            return list(iterate(given))
    return []


def _constant(node: object) -> tuple[bool, object]:
    """Whether node fixes one value (const, or an enum of one), and that value."""
    if not exact_isinstance(node, dict):
        return False, None
    if "const" in node:
        return True, node["const"]
    enum_values = node.get("enum")
    if exact_isinstance(enum_values, list) and len(enum_values) == 1:
        return True, enum_values[0]
    return False, None


class _Walk:
    """One comparison of a tool input with its input JSON Schema (undeclared_input_keys)."""

    def __init__(self, defs: Mapping[str, Any]) -> None:
        self._defs = defs
        # Refused paths in the order found, each once.
        self._refused: dict[str, None] = {}
        self._stack: list[tuple[object, object, _Where]] = []
        # (id of the value, id of the schema node) already read. Each value
        # is kept alive for the walk (_keep), so an id is never reused.
        self._seen: set[tuple[int, int]] = set()
        self._keep: list[object] = []

    def run(self, value: object, root: object) -> list[str]:
        self._keep.append(value)
        self._stack.append((value, root, None))
        while self._stack:
            given, node, where = self._stack.pop()
            node, _ = resolve_ref(node, self._defs)
            if not exact_isinstance(node, dict):
                continue
            if _foreign_container(given):
                self._refuse(_dotted((where, f"<{type_name(given)} value>")))
                continue
            if exact_isinstance(given, _CONTAINER_TYPES):
                mark = (id(given), id(node))
                if mark in self._seen:
                    continue
                self._seen.add(mark)
            self._read(given, node, where)
        return list(self._refused)

    def _refuse(self, path: str) -> None:
        self._refused[path] = None

    def _push(self, given: object, node: object, where: _Where) -> None:
        self._stack.append((given, node, where))

    def _read(self, given: object, node: dict[str, Any], where: _Where) -> None:
        all_of = node.get("allOf")
        if exact_isinstance(all_of, list):
            for member in all_of:
                self._push(given, member, where)
        union = node.get("anyOf", node.get("oneOf"))
        if exact_isinstance(union, list):
            members = self._candidates(given, node, union)
            if members:
                for member in members:
                    self._push(given, member, where)
            elif not exact_isinstance(given, str):
                # No member takes a value of this JSON type.
                self._read_closed(given, node, where)
            return
        if exact_isinstance(given, str):
            self._read_json_text(given, node, where)
            return
        types = _json_types(node)
        if exact_isinstance(given, dict):
            if types is not None and "object" not in types:
                self._read_closed(given, node, where)
                return
            properties = node.get("properties")
            if exact_isinstance(properties, dict):
                self._read_object(given, node, properties, where)
            else:
                self._read_map(given, node, where)
        elif exact_isinstance(given, _ARRAY_TYPES):
            if types is not None and "array" not in types:
                self._read_closed(given, node, where)
                return
            self._read_array(given, node, where)

    def _read_closed(self, given: object, node: dict[str, Any], where: _Where) -> None:
        """A container where the schema takes none of its kind: every key of an object refused, an array's members read against the same node."""
        if exact_isinstance(given, dict):
            for key in dict.keys(given):
                self._refuse(_dotted((where, _segment(key))))
        else:
            for index, item in enumerate(_members(given)):
                self._push(item, node, (where, str(index)))

    def _read_json_text(self, given: str, node: dict[str, Any], where: _Where) -> None:
        content = node.get("contentSchema")
        if not is_json_text(node) or content is None:
            return
        try:
            decoded, escapes = read_json_value(exact_str(given))
        except PlannerParseError:
            self._refuse(_dotted(where))
            return
        except json.JSONDecodeError:
            # Not JSON at all: validation refuses the text itself.
            return
        if escapes.mixed_within():
            self._refuse(_dotted(where))
            return
        self._keep.append(decoded)
        self._push(decoded, content, where)

    @staticmethod
    def _other_keys(node: Mapping[str, Any]) -> tuple[bool, object]:
        """Whether a level takes keys beyond its properties (standard reading: yes unless additionalProperties is false), and the schema for their values."""
        extra = node.get("additionalProperties")
        if extra is False:
            return False, None
        if exact_isinstance(extra, dict):
            return True, extra if extra else None
        return True, None

    def _read_object(
        self,
        given: dict[Any, Any],
        node: dict[str, Any],
        properties: dict[str, Any],
        where: _Where,
    ) -> None:
        takes, schema = self._other_keys(node)
        for key, item in dict.items(given):
            if not exact_isinstance(key, str):
                self._refuse(_dotted((where, _segment(key))))
                continue
            text = exact_str(key)
            if text in properties:
                self._push(item, properties[text], (where, text))
            elif not takes:
                self._refuse(_dotted((where, text)))
            elif schema is not None:
                self._push(item, schema, (where, text))

    def _read_map(
        self, given: dict[Any, Any], node: dict[str, Any], where: _Where
    ) -> None:
        integer_keys = node.get("propertyNames") == _INTEGER_KEY_NAMES
        takes, schema = self._other_keys(node)
        numbers: set[int] = set()
        for key, item in dict.items(given):
            segment = _segment(key)
            if not takes:
                self._refuse(_dotted((where, segment)))
                continue
            if integer_keys:
                number = _map_integer(key)
                if number is None or number in numbers:
                    self._refuse(_dotted((where, segment)))
                    continue
                numbers.add(number)
            if schema is not None:
                self._push(item, schema, (where, segment))

    def _read_array(self, given: object, node: dict[str, Any], where: _Where) -> None:
        prefix = node.get("prefixItems")
        leading = prefix if exact_isinstance(prefix, list) else []
        rest = node.get("items")
        for index, item in enumerate(_members(given)):
            if index < len(leading):
                self._push(item, leading[index], (where, str(index)))
            elif exact_isinstance(rest, dict):
                self._push(item, rest, (where, str(index)))

    def _candidates(
        self, given: object, node: Mapping[str, Any], union: list[object]
    ) -> list[object]:
        """The members of a union the value could be read as (undeclared_input_keys states the rule)."""
        members = [resolve_ref(member, self._defs)[0] for member in union]
        if exact_isinstance(given, dict):
            tagged = self._tagged_member(given, node)
            if tagged is not None:
                return [tagged]
        typed = [member for member in members if self._admits(member, given)]
        if not exact_isinstance(given, dict):
            return typed
        possible = [member for member in typed if self._possible(member, given)]
        return possible or typed

    def _tagged_member(self, given: dict[Any, Any], node: Mapping[str, Any]) -> object:
        discriminator = node.get("discriminator")
        if not exact_isinstance(discriminator, dict):
            return None
        mapping = discriminator.get("mapping")
        tag_key = discriminator.get("propertyName")
        if not exact_isinstance(mapping, dict) or not exact_isinstance(tag_key, str):
            return None
        tag = dict.get(given, tag_key)
        if not exact_isinstance(tag, str) or exact_str(tag) not in mapping:
            return None
        return resolve_ref({"$ref": mapping[exact_str(tag)]}, self._defs)[0]

    def _admits(self, member: object, given: object) -> bool:
        """Whether a union member can hold a value of given's JSON type."""
        if not exact_isinstance(member, dict):
            return member is True
        if any(key in member for key in ("anyOf", "oneOf", "allOf")):
            return True
        types = _json_types(member)
        if exact_isinstance(given, str):
            return is_json_text(member)
        if exact_isinstance(given, dict):
            return types is None or "object" in types
        if exact_isinstance(given, _ARRAY_TYPES):
            return types is None or "array" in types
        return False

    def _possible(self, member: object, given: dict[Any, Any]) -> bool:
        """Whether a union member could validate given: none of its required keys missing, no constant differing."""
        if not exact_isinstance(member, dict):
            return True
        required = member.get("required")
        if exact_isinstance(required, list) and any(
            not dict.__contains__(given, key) for key in required
        ):
            return False
        properties = member.get("properties")
        if not exact_isinstance(properties, dict):
            return True
        for key, schema in properties.items():
            if not dict.__contains__(given, key):
                continue
            fixed, constant = _constant(resolve_ref(schema, self._defs)[0])
            value = dict.__getitem__(given, key)
            if fixed and type(value) is type(constant) and value != constant:
                return False
        return True


def _map_integer(key: object) -> Optional[int]:
    """The integer a map key names: an int, or text in plain integer form; else None."""
    if type(key) is int:
        return key
    if not exact_isinstance(key, str):
        return None
    text = exact_str(key)
    digits = text[1:] if text.startswith("-") else text
    if not digits or not digits.isascii() or not digits.isdigit():
        return None
    if len(digits) > 1 and digits[0] == "0":
        return None
    try:
        return int(text)
    except ValueError:
        # More digits than the interpreter converts.
        return None


class _WireDump:
    """input_wire_dump: a value and the core schema it was validated by, dumped under wire keys."""

    def dump(
        self, value: object, core: object, defs: Mapping[str, Any], depth: int
    ) -> Any:
        if depth > MAX_JSON_DEPTH:
            raise ConfigurationError(
                f"the value nests deeper than {MAX_JSON_DEPTH} levels"
            )
        if value is None:
            return None
        core, defs = _through_wrappers(core, defs)
        if _core_kind(core) == "json":
            inner = self.dump(value, core.get("schema"), defs, depth + 1)  # type: ignore[union-attr]
            return json.dumps(to_jsonable_python(inner))
        if exact_isinstance(value, BaseModel):
            return self._model(value, depth)
        if dataclasses.is_dataclass(value) and not exact_isinstance(value, type):
            return self._dataclass(value, core, defs, depth)
        if exact_isinstance(value, dict):
            return self._dict(value, core, defs, depth)
        if exact_isinstance(value, _ARRAY_TYPES):
            return self._items(value, core, defs, depth)
        return value

    def _model(self, value: BaseModel, depth: int) -> Any:
        cls = type(value)
        node, defs = _through_wrappers(_core_of_class(cls), {})
        if exact_isinstance(value, RootModel):
            root_core = node.get("schema") if exact_isinstance(node, dict) else None
            return self.dump(value.root, root_core, defs, depth + 1)
        fields_node, config = _fields_of(node, "model-fields")
        stored = object.__getattribute__(value, "__dict__")
        core_fields = fields_node.get("fields") if fields_node is not None else None
        dumped: dict[str, Any] = {}
        for name in cls.model_fields:
            if name not in stored:
                continue
            field = (
                core_fields.get(name) if exact_isinstance(core_fields, dict) else None
            )
            dumped[_wire_key(name, field, config)] = self.dump(
                stored[name],
                field.get("schema") if exact_isinstance(field, dict) else None,
                defs,
                depth + 1,
            )
        extras = object.__getattribute__(value, "__pydantic_extra__")
        extras_core = (
            fields_node.get("extras_schema") if fields_node is not None else None
        )
        for key, item in (extras or {}).items():
            dumped[key] = self.dump(item, extras_core, defs, depth + 1)
        return dumped

    def _dataclass(
        self, value: object, core: object, defs: Mapping[str, Any], depth: int
    ) -> Any:
        own = _core_of_class(type(value))
        if own is not None:
            core, defs = _through_wrappers(own, {})
        args, config = _fields_of(core, "dataclass-args")
        dumped: dict[str, Any] = {}
        if args is None:
            for item in dataclasses.fields(value):  # type: ignore[arg-type]
                if item.init:
                    dumped[item.name] = self.dump(
                        getattr(value, item.name), None, defs, depth + 1
                    )
            return dumped
        for field in args.get("fields") or ():
            if not exact_isinstance(field, dict) or field.get("init") is False:
                continue
            name = exact_str(field.get("name", ""))
            if not hasattr(value, name):
                continue
            dumped[_wire_key(name, field, config)] = self.dump(
                getattr(value, name), field.get("schema"), defs, depth + 1
            )
        return dumped

    def _dict(
        self,
        value: dict[Any, Any],
        core: object,
        defs: Mapping[str, Any],
        depth: int,
    ) -> Any:
        kind = _core_kind(core)
        node: Mapping[str, Any] = core if exact_isinstance(core, dict) else {}
        fields = node.get("fields") if kind == "typed-dict" else None
        values_core = node.get("values_schema") if kind == "dict" else None
        extras_core = node.get("extras_schema") if kind == "typed-dict" else None
        dumped: dict[Any, Any] = {}
        for key, item in dict.items(value):
            if exact_isinstance(fields, dict):
                field = fields.get(key)
                item_core = (
                    field.get("schema")
                    if exact_isinstance(field, dict)
                    else extras_core
                )
            else:
                item_core = values_core
            out_key = key.value if exact_isinstance(key, enum.Enum) else key
            dumped[out_key] = self.dump(item, item_core, defs, depth + 1)
        return dumped

    def _items(
        self, value: object, core: object, defs: Mapping[str, Any], depth: int
    ) -> list[Any]:
        kind = _core_kind(core)
        node: Mapping[str, Any] = core if exact_isinstance(core, dict) else {}
        positional: Sequence[object] = ()
        variadic: Optional[int] = None
        every: object = None
        if kind in ("list", "set", "frozenset"):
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
            dumped.append(self.dump(item, item_core, defs, depth + 1))
        return dumped


def _core_of_class(cls: type) -> object:
    core = getattr(cls, "__pydantic_core_schema__", None)
    return core if exact_isinstance(core, dict) else None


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
