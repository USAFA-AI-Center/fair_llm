"""The keys a tool's input takes, read from its input JSON Schema.

A tool's input_schema is declared once, as a pydantic model. Its JSON
Schema, built here by input_json_schema, is the one description of the
keys the tool takes: the tool catalog renders it, the executor compares a
tool input's keys with it before validation (undeclared_input_keys), and an
MCP server publishes it. Where pydantic's own schema would misstate what
validation reads, the schema built here corrects it or refuses the model,
so the three never disagree. A property is named by the key validation
reads: the field's first alias when the model validates by alias,
otherwise its name. A key that two fields would both read, a field read
from a nested path (AliasPath with more than one step), and a map keyed by
anything other than text or an integer are refused. A dataclass field that
takes no init argument is not a property, since validation never reads it.
An object level takes other keys (additionalProperties true) exactly when
validation keeps them, by the config validation applies to it: a TypedDict
or stdlib dataclass with no config of its own takes its parent model's. An
integer-keyed map is marked (propertyNames integer), so each key is written
once, in plain integer form.

A model the schema cannot describe (a RootModel, a type pydantic has no JSON
Schema for) is refused with ConfigurationError. What the schema still cannot
see is left to the tool's author: a before-validator that discards keys, or
a custom JSON Schema hook that rewrites the properties (the check and the
catalog both follow the rewritten schema).
"""

from __future__ import annotations

import copy
import json
import re
import weakref
from collections import deque
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from pydantic import BaseModel, RootModel
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, model_json_schema

from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.json_utils import read_json_value
from fairlib.core.limits import exact_isinstance, exact_str, exception_text, type_name

__all__ = [
    "input_json_schema",
    "input_schema_keys",
    "undeclared_input_keys",
]

# The JSON Schema of each input_schema class, built once per class.
_SCHEMAS: "weakref.WeakKeyDictionary[type, dict[str, Any]]" = (
    weakref.WeakKeyDictionary()
)

# An integer map key in plain form: no sign but a leading minus, no leading
# zero, no space.
_PLAIN_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")

_LOCAL_REF = "#/$defs/"

# The JSON types a given value can be read as, by the real type of the value.
_ARRAY_TYPES = (list, tuple, deque, set, frozenset)


def input_json_schema(schema: object) -> dict[str, Any]:
    """The JSON Schema of a tool's input_schema: the keys the tool takes, named as validation reads them.

    schema must be a pydantic BaseModel subclass with named fields, not a
    RootModel. The result is a copy the caller may change. Property names
    are wire keys: a field's first alias when the model validates by alias,
    otherwise its name. Every object level states which other keys it takes:
    none, unless it declares additionalProperties (true for any key, a
    schema for a map's values) or patternProperties.

    Raises:
        ConfigurationError: when schema is not such a model, pydantic cannot
            generate its JSON Schema, a key is read by two fields, a field
            is read from a nested path, a map is keyed by anything other
            than text or an integer, or a $ref does not resolve inside the
            schema.
    """
    return copy.deepcopy(_key_schema(schema))


def input_schema_keys(schema: object) -> tuple[str, ...]:
    """The top-level keys of a tool's input, in declaration order (the property names of input_json_schema).

    Raises:
        ConfigurationError: as input_json_schema.
    """
    root = _key_schema(schema)
    top = _resolved(root, _definitions(root))
    properties = top.get("properties") if exact_isinstance(top, dict) else None
    return tuple(properties) if exact_isinstance(properties, dict) else ()


def undeclared_input_keys(value: object, schema: object) -> tuple[str, ...]:
    """The dotted paths of the keys in value that the schema's input JSON Schema does not take.

    value is a tool input as the model wrote it: dicts, lists and scalars.
    It is compared, before validation, with input_json_schema(schema), at
    every depth. An object level takes the keys its properties name, a key
    matching one of its patternProperties, and any key when it declares
    additionalProperties (a schema there is read for each other key's
    value); every other key, and a key that is not text, is undeclared. A
    map takes any key; an integer-keyed map takes each integer once,
    written in plain form (1, never 01 or +1) or as an int. An array's
    members are read by position (prefixItems) and then as its items,
    whatever the container (a list, tuple, set or deque). A JSON string
    field's text (Json) is decoded and read as its content schema; text the
    decoder refuses (a repeated key, nesting too deep, literal backslashes
    mixed with letter escapes) is undeclared at the field's path. A union
    reads the member a discriminator tag names when there is one; otherwise
    every member the value could be read as (one of the value's JSON type,
    not missing one of its required keys, not holding a different constant
    under one of its keys) must take each key, so a key only some such
    members take is undeclared. When no member remains, every member of the
    value's JSON type is read.

    A path joins keys and list indexes with dots; a key that is not text is
    named by its type. The walk keeps its own stack and reads each
    container once against each schema node, so neither depth nor nested
    unions recurse or repeat.

    Raises:
        ConfigurationError: as input_json_schema.
    """
    root = _key_schema(schema)
    return tuple(_Walk(_definitions(root)).run(value, root))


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
            f"input_schema {exact_str(schema.__name__)} has no JSON Schema "
            f"pydantic can generate: {exception_text(exc)}"
        ) from exc
    _check_refs(built, exact_str(schema.__name__))
    top = _resolved(built, _definitions(built))
    if top is not built and exact_isinstance(top, dict):
        # A model that refers to itself is generated as a bare $ref; its
        # properties are brought to the top, where every reader (and an MCP
        # client) looks for them.
        built = {**top, "$defs": built["$defs"]}
    _SCHEMAS[schema] = built
    return built


def _definitions(root: Mapping[str, Any]) -> Mapping[str, Any]:
    defs = root.get("$defs")
    return defs if exact_isinstance(defs, dict) else {}


def _resolved(node: object, defs: Mapping[str, Any]) -> object:
    """node with its $ref followed to the definition it names.

    References were checked when the schema was built (_check_refs), so each
    one resolves and no chain of bare references loops; the hop bound is a
    second guard.
    """
    for _ in range(len(defs) + 1):
        if not exact_isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if not exact_isinstance(ref, str):
            return node
        node = defs.get(ref[len(_LOCAL_REF) :]) if ref.startswith(_LOCAL_REF) else None
    return node


def _schema_nodes(root: object) -> Iterator[dict[str, Any]]:
    """Every dict in a JSON Schema, found with an explicit stack."""
    stack = [root]
    while stack:
        node = stack.pop()
        if exact_isinstance(node, dict):
            yield node
            stack.extend(node.values())
        elif exact_isinstance(node, list):
            stack.extend(node)


def _check_refs(root: dict[str, Any], name: str) -> None:
    """Refuse a $ref that is not local to the schema, names no definition, or loops through bare references."""
    defs = _definitions(root)
    for node in _schema_nodes(root):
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
    for start in defs:
        seen = {start}
        node = defs[start]
        while exact_isinstance(node, dict) and exact_isinstance(node.get("$ref"), str):
            target = node["$ref"][len(_LOCAL_REF) :]
            if target in seen:
                raise ConfigurationError(
                    f"input_schema {name} has a JSON Schema definition that only "
                    f"refers to itself: {_quoted_text(start)}"
                )
            seen.add(target)
            node = defs[target]


def _quoted_text(value: object) -> str:
    """A short quoted rendering of schema text for a refusal."""
    text = exact_str(value) if exact_isinstance(value, str) else type_name(value)
    return repr(text[:80])


class _InputSchemaGenerator(GenerateJsonSchema):
    """pydantic's JSON Schema generator, with each property named by the key validation reads.

    Each class-level hook (model, TypedDict, dataclass) renames its
    properties to their wire keys and refuses a key two fields read or a
    field read from a nested path, using the validation config the core
    schema carries for that class. A dataclass field with no init argument
    is left out, and a map's keys are checked.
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
                    self._core_refs[ref] = node
                stack.extend(node.values())
            elif exact_isinstance(node, list) or exact_isinstance(node, tuple):
                stack.extend(node)
        return super().generate(schema, mode)

    def model_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().model_schema(schema)
        if schema.get("root_model"):
            # A RootModel field is its root value; it names no keys of its own.
            return json_schema
        fields = _inner(schema.get("schema"), "model-fields")
        owner = _class_name(schema.get("cls"))
        if fields is None:
            raise ConfigurationError(
                f"model {owner} has no fields pydantic can describe"
            )
        _rename(
            json_schema,
            list(fields["fields"].items()),
            _core_config(schema, fields),
            owner,
        )
        return json_schema

    def typed_dict_schema(self, schema: Any) -> dict[str, Any]:
        json_schema = super().typed_dict_schema(schema)
        _rename(
            json_schema,
            list(schema["fields"].items()),
            _core_config(schema),
            _class_name(schema.get("cls")),
        )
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
        args = _inner(schema.get("schema"), "dataclass-args")
        owner = _class_name(schema.get("cls"))
        if args is None:
            raise ConfigurationError(
                f"dataclass {owner} has no fields pydantic can describe"
            )
        fields = [
            (field["name"], field)
            for field in args["fields"]
            if field.get("init") is not False
        ]
        _rename(json_schema, fields, _core_config(schema, args), owner)
        return json_schema

    def dict_schema(self, schema: Any) -> dict[str, Any]:
        kind = self._key_kind(schema.get("keys_schema"))
        if kind is None:
            raise ConfigurationError(
                "a map's keys must be strings or integers; a map in this "
                "input_schema is keyed by another type"
            )
        json_schema = super().dict_schema(schema)
        if kind == "integer":
            json_schema["propertyNames"] = {"type": "integer"}
        return json_schema

    def _key_kind(self, keys: object) -> Optional[str]:
        """ "string" or "integer" for a map key schema validation reads a JSON key by, else None."""
        for _ in range(len(self._core_refs) + 1):
            if not exact_isinstance(keys, dict) or keys.get("type") != "definition-ref":
                break
            ref = keys.get("schema_ref")
            keys = self._core_refs.get(ref) if exact_isinstance(ref, str) else None
        if keys is None:
            return "string"
        if not exact_isinstance(keys, dict):
            return None
        kind = keys.get("type")
        if kind in ("any", "str"):
            return "string"
        if kind == "int":
            return "integer"
        if kind == "literal":
            expected = keys.get("expected")
            texts = exact_isinstance(expected, list) and all(
                exact_isinstance(item, str) for item in expected
            )
            return "string" if texts else None
        if kind == "enum":
            members = keys.get("members")
            texts = exact_isinstance(members, list) and all(
                exact_isinstance(getattr(member, "value", None), str)
                for member in members
            )
            return "string" if keys.get("sub_type") == "str" or texts else None
        return None


def _class_name(cls: object) -> str:
    if exact_isinstance(cls, type):
        return exact_str(cls.__name__)
    return "(unnamed)"


def _inner(node: object, kind: str) -> Optional[dict[str, Any]]:
    """The first core schema node of kind at or under node, following each wrapper's inner schema."""
    for _ in range(64):
        if not exact_isinstance(node, dict):
            return None
        if node.get("type") == kind:
            return node
        node = node.get("schema")
    return None


def _core_config(*nodes: Mapping[str, Any]) -> Mapping[str, Any]:
    """The validation config a core schema node carries, the first one set."""
    for node in nodes:
        config = node.get("config")
        if exact_isinstance(config, dict):
            return config
    return {}


def _alias_paths(alias: object) -> list[list[object]]:
    """A core validation_alias as its list of paths: a str, one path, or a list of path choices.

    Any other shape reads as one path that is not a plain key, so the field
    is refused like a nested path.
    """
    if alias is None:
        return []
    if exact_isinstance(alias, str):
        return [[alias]]
    if exact_isinstance(alias, list):
        if alias and all(exact_isinstance(path, list) for path in alias):
            return [list(path) for path in alias]
        return [list(alias)]
    return [[]]


def _pydantic_key(name: str, field: Mapping[str, Any]) -> str:
    """The property name pydantic's own generator gives the field.

    That is a str validation alias, else the first one-key path of a list of
    path choices, else the field name (a single path, even of one key, is
    not a choice list).
    """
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


def _rename(
    json_schema: dict[str, Any],
    fields: Sequence[tuple[str, Mapping[str, Any]]],
    config: Mapping[str, Any],
    owner: str,
) -> None:
    """Name each property by its wire key, refusing a key two fields read or a field read from a nested path."""
    by_alias = config.get("validate_by_alias", True) is not False
    by_name = bool(config.get("validate_by_name", False))
    reader: dict[str, str] = {}
    wire: dict[str, str] = {}
    for name, field in fields:
        name = exact_str(name)
        aliases: list[str] = []
        if by_alias:
            for path in _alias_paths(field.get("validation_alias")):
                if len(path) != 1 or not exact_isinstance(path[0], str):
                    raise ConfigurationError(
                        f"{owner}.{name} reads its value from a nested path "
                        "(AliasPath); declare a field for each key the input has"
                    )
                aliases.append(exact_str(path[0]))
        spellings = aliases + ([name] if by_name or not aliases else [])
        for spelling in dict.fromkeys(spellings):
            other = reader.setdefault(spelling, name)
            if other != name:
                raise ConfigurationError(
                    f"{owner}: the key {spelling!r} is read by two fields, "
                    f"{other} and {name}"
                )
        wire[_pydantic_key(name, field)] = aliases[0] if aliases else name
    # The validation config is the effective one: a TypedDict or stdlib
    # dataclass without its own takes its parent model's, extra included.
    behavior = config.get("extra_fields_behavior")
    if behavior == "allow":
        if not exact_isinstance(json_schema.get("additionalProperties"), dict):
            json_schema["additionalProperties"] = True
    elif behavior == "forbid":
        json_schema["additionalProperties"] = False
    else:
        json_schema.pop("additionalProperties", None)
    properties = json_schema.get("properties")
    if not exact_isinstance(properties, dict):
        return
    json_schema["properties"] = {
        wire.get(key, key): value for key, value in properties.items()
    }
    required = json_schema.get("required")
    if exact_isinstance(required, list):
        json_schema["required"] = [wire.get(key, key) for key in required]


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
    return f"<{type_name(key)} key>"


def _json_types(node: Mapping[str, Any]) -> Optional[set[str]]:
    """The JSON types a node's type keyword allows, or None when it names none."""
    declared = node.get("type")
    if exact_isinstance(declared, str):
        return {declared}
    if exact_isinstance(declared, list):
        return {item for item in declared if exact_isinstance(item, str)}
    return None


def _is_json_text(node: Mapping[str, Any]) -> bool:
    return node.get("contentMediaType") == "application/json"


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
    enum = node.get("enum")
    if exact_isinstance(enum, list) and len(enum) == 1:
        return True, enum[0]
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
            node = _resolved(node, self._defs)
            if not exact_isinstance(node, dict):
                continue
            if exact_isinstance(given, dict) or exact_isinstance(given, _ARRAY_TYPES):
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
        union = node.get("anyOf", node.get("oneOf"))
        if exact_isinstance(union, list):
            for member in self._candidates(given, node, union):
                self._push(given, member, where)
        all_of = node.get("allOf")
        if exact_isinstance(all_of, list):
            for member in all_of:
                self._push(given, member, where)
        if exact_isinstance(given, str):
            self._read_json_text(given, node, where)
        elif exact_isinstance(given, dict):
            properties = node.get("properties")
            if exact_isinstance(properties, dict):
                self._read_object(given, node, properties, where)
            else:
                self._read_map(given, node, where)
        elif exact_isinstance(given, _ARRAY_TYPES):
            self._read_array(given, node, where)

    def _read_json_text(self, given: str, node: dict[str, Any], where: _Where) -> None:
        content = node.get("contentSchema")
        if not _is_json_text(node) or content is None:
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

    def _value_schema(self, node: Mapping[str, Any], key: str) -> tuple[bool, object]:
        """Whether a map or object level takes key beyond its properties, and the schema for its value."""
        patterns = node.get("patternProperties")
        if exact_isinstance(patterns, dict):
            for pattern, schema in patterns.items():
                if exact_isinstance(pattern, str) and re.search(pattern, key):
                    return True, schema
        extra = node.get("additionalProperties")
        if extra is True:
            return True, None
        if exact_isinstance(extra, dict):
            return True, extra if extra else None
        return False, None

    def _read_object(
        self,
        given: dict[Any, Any],
        node: dict[str, Any],
        properties: dict[str, Any],
        where: _Where,
    ) -> None:
        for key, item in dict.items(given):
            if not exact_isinstance(key, str):
                self._refuse(_dotted((where, _segment(key))))
                continue
            text = exact_str(key)
            if text in properties:
                self._push(item, properties[text], (where, text))
                continue
            takes, schema = self._value_schema(node, text)
            if not takes:
                self._refuse(_dotted((where, text)))
            elif schema is not None:
                self._push(item, schema, (where, text))

    def _read_map(
        self, given: dict[Any, Any], node: dict[str, Any], where: _Where
    ) -> None:
        names = node.get("propertyNames")
        integer_keys = exact_isinstance(names, dict) and names.get("type") == "integer"
        if not integer_keys and not (
            node.get("type") == "object"
            or "additionalProperties" in node
            or "patternProperties" in node
        ):
            return
        numbers: set[int] = set()
        for key, item in dict.items(given):
            segment = _segment(key)
            if integer_keys:
                number = _map_integer(key)
                if number is None or number in numbers:
                    self._refuse(_dotted((where, segment)))
                    continue
                numbers.add(number)
            if exact_isinstance(key, str):
                _, schema = self._value_schema(node, exact_str(key))
            else:
                extra = node.get("additionalProperties")
                schema = extra if exact_isinstance(extra, dict) and extra else None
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
    ) -> Iterable[object]:
        """The members of a union the value could be read as (undeclared_input_keys states the rule)."""
        members = [_resolved(member, self._defs) for member in union]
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
        return _resolved({"$ref": mapping[exact_str(tag)]}, self._defs)

    def _admits(self, member: object, given: object) -> bool:
        """Whether a union member can hold a value of given's JSON type."""
        if not exact_isinstance(member, dict):
            return member is True
        if any(key in member for key in ("anyOf", "oneOf", "allOf")):
            return True
        types = _json_types(member)
        if exact_isinstance(given, str):
            return _is_json_text(member)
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
            fixed, constant = _constant(_resolved(schema, self._defs))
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
    if not _PLAIN_INTEGER.fullmatch(text):
        return None
    try:
        return int(text)
    except ValueError:
        # More digits than the interpreter converts.
        return None
