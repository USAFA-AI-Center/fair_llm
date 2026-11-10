# <NOT_REVIEWED>
# fairlib/modules/mal/schema_dialects.py
"""The JSON Schema dialects of the providers that constrain a reply to a schema.

A model that declares response_schema sends the call's JSON Schema to its
provider in that provider's dialect. Every dialect applies one rule to each
keyword of each schema node: a keyword the provider enforces (the dialect's
carried set) is sent; a value constraint the provider cannot enforce but
validation still judges (a numeric or length bound, an item count, a
pattern, a format, propertyNames) or an annotation (title, default,
examples, any key starting "x-") is left out of what is sent; any other
keyword is refused, naming the keyword and its JSON pointer, so a provider
never receives a schema it would reject or silently enforce only in part.
The keywords covered are the ones tool_input_schema.input_json_schema
writes for the tool input shapes it accepts. Beside the keyword rule a
dialect refuses the structures its provider cannot express: an open object
(additionalProperties not false, a map included) and a schema with no type
on OpenAI strict and Anthropic, a recursive schema on Anthropic, and on
OpenAI strict a field that admits null and has a default other than null.

OpenAI strict mode requires every property of an object: an optional field
that does not admit null is sent as required and nullable, and the null the
model writes for it is removed from the reply (without_added_nulls), so
validation sees the field absent and applies its default. The reply text the
adapter returns is that rewritten text.

The module is private to the model abstraction layer; an adapter names its
dialect in its response_schema_refusal and builds what it sends with
prepared_schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    cast,
    overload,
)

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.events import AddedNullsRemovedEvent, FairlibEvent
from fairlib.core.limits import bounded, exact_isinstance, exact_str, type_name
from fairlib.core.log import get_logger
from fairlib.core.message import Usage

logger = get_logger(__name__)

__all__ = [
    "ANTHROPIC",
    "GEMINI",
    "GRAMMAR",
    "OPENAI_STRICT",
    "PreparedSchema",
    "prepared_schema",
    "reply_without_added_nulls",
    "schema_refusal",
    "strict_response_format",
    "without_added_nulls",
]

OPENAI_STRICT = "openai_strict"
"""OpenAI structured outputs in strict mode, and the load balancer's OpenAI-compatible servers."""
ANTHROPIC = "anthropic"
"""Anthropic structured outputs (output_config.format)."""
GEMINI = "gemini"
"""Gemini response_json_schema."""
GRAMMAR = "grammar"
"""A grammar compiled from the schema: Ollama's format field and HuggingFace through xgrammar."""

# Annotations: they constrain nothing, so leaving them out changes no
# reply validation would accept.
_ANNOTATIONS = frozenset(
    {
        "$comment",
        "contentMediaType",
        "contentSchema",
        "default",
        "deprecated",
        "description",
        "discriminator",
        "examples",
        "readOnly",
        "title",
        "writeOnly",
    }
)

# Value constraints validation judges on the reply whether or not the
# provider enforced them.
_VALUE_CONSTRAINTS = frozenset(
    {
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "maxItems",
        "maxLength",
        "maxProperties",
        "maximum",
        "minItems",
        "minLength",
        "minProperties",
        "minimum",
        "multipleOf",
        "pattern",
        "propertyNames",
        "uniqueItems",
    }
)

_CARRIED: Mapping[str, frozenset[str]] = {
    OPENAI_STRICT: frozenset(
        {
            "$defs",
            "$ref",
            "additionalProperties",
            "anyOf",
            "const",
            "description",
            "enum",
            "items",
            "maxItems",
            "minItems",
            "properties",
            "required",
            "type",
        }
    ),
    ANTHROPIC: frozenset(
        {
            "$defs",
            "$ref",
            "additionalProperties",
            "anyOf",
            "const",
            "description",
            "enum",
            "items",
            "properties",
            "required",
            "type",
        }
    ),
    GEMINI: frozenset(
        {
            "$defs",
            "$ref",
            "additionalProperties",
            "anyOf",
            "description",
            "enum",
            "items",
            "maxItems",
            "minItems",
            "properties",
            "required",
            "type",
        }
    ),
    GRAMMAR: frozenset(
        {
            "$defs",
            "$ref",
            "additionalProperties",
            "anyOf",
            "const",
            "enum",
            "items",
            "maxItems",
            "minItems",
            "oneOf",
            "prefixItems",
            "properties",
            "required",
            "type",
        }
    ),
}

_DIALECTS = frozenset(_CARRIED)

# Dialects whose every object is closed and every schema typed.
_CLOSED_OBJECTS = frozenset({OPENAI_STRICT, ANTHROPIC})

_TYPE_NAMES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)

_LOCAL_REF = "#/$defs/"

# The deepest schema node a dialect reads; the value rule of the option
# channel holds a call's schema to 64 containers, so this bounds only a
# direct caller of schema_refusal.
_MAX_DEPTH = 128

# The most of a JSON pointer or a keyword a refusal quotes.
_QUOTED_CHARS = 120

# The most steps one reading of a schema or a reply takes. A step is a node
# read, a reference followed, or an item of a list a node carries; each
# reference is followed once per reading and each node's verdict is kept,
# so the steps grow with the schema's size, and the cap bounds the reading
# of a schema far larger than any tool's.
_MAX_VISITS = 100_000


class _Refused(Exception):
    """A dialect's refusal, carrying its reason; never leaves this module."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class PreparedSchema:
    """The schema an adapter sends in its dialect, and what its reply reading needs.

    schema is the JSON Schema the provider receives. A key of a nullable
    field OpenAI strict mode added is removed from the reply when the model
    wrote null for it (without_added_nulls); the dialects that send the
    schema as given hold none. The nulls are keyed by node identity and follow
    from schema and dialect, so two equal schemas in one dialect compare equal.
    """

    schema: Dict[str, Any]
    dialect: str
    _added_nulls: Mapping[int, frozenset[str]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def adds_nulls(self) -> bool:
        """Whether a reply may carry a null this module removes."""
        return bool(self._added_nulls)


# The most of a JSON pointer a refusal reads: a refusal quotes at most
# _QUOTED_CHARS of it, so a longer pointer is cut here and every node of a
# deep or long-named schema costs the same to point at.
_POINTER_CHARS = _QUOTED_CHARS + 1


def _escaped_join(base: str, segment: str) -> str:
    """base extended by one segment, escaped as RFC 6901 writes it."""
    return base + "/" + segment.replace("~", "~0").replace("/", "~1")


def _pointer(base: str, *segments: str) -> str:
    """base extended by segments, each escaped as RFC 6901 writes it, cut past what a refusal quotes."""
    if len(base) >= _POINTER_CHARS:
        return base
    escaped = [
        segment[:_POINTER_CHARS].replace("~", "~0").replace("/", "~1")
        for segment in segments
    ]
    return "/".join([base, *escaped])[:_POINTER_CHARS]


def _quoted(text: str) -> str:
    return repr(bounded(exact_str(text), _QUOTED_CHARS))


# The reach of a node whose verdict is settled: past every node being read.
_SETTLED = _MAX_VISITS + 1


def _takes_null(schema: Dict[str, Any]) -> bool:
    """Whether a schema node takes null by itself, its union members aside."""
    kind = schema.get("type")
    if kind == "null" or (type(kind) is list and "null" in kind):
        return True
    if type(schema.get("enum")) is list and None in schema["enum"]:
        return True
    if "const" in schema and schema["const"] is None:
        return True
    return not any(
        key in schema for key in ("type", "anyOf", "oneOf", "$ref", "enum", "const")
    )


class _Walk:
    """One dialect's reading of one schema: the verdict and the schema it sends."""

    def __init__(self, dialect: str, root: Mapping[str, Any]) -> None:
        self.dialect = dialect
        self.carried = _CARRIED[dialect]
        self.dropped = (_ANNOTATIONS | _VALUE_CONSTRAINTS) - self.carried
        defs = root.get("$defs", {})
        if type(defs) is not dict:
            raise _Refused(f"$defs at {_quoted('#')} is not an object")
        self.defs = cast(Dict[str, Any], defs)
        self.root = root
        self.added: Dict[int, frozenset[str]] = {}
        # A node's settled null verdict by its id. A node being read is on
        # the reading stack with its order; a reference cycle's verdict is
        # settled once for the whole cycle (admits_null).
        self.admits: Dict[int, bool] = {}
        self.reading: Dict[int, int] = {}
        self.stack: List[int] = []
        # Where each reference followed so far ends; a reference is followed
        # once per reading, however many nodes name it (resolved).
        self.targets: Dict[str, object] = {}
        self.visits = 0
        if dialect == ANTHROPIC:
            self.recursion()
        self.sent = self.node(root, "#", 0)

    def refuse(self, what: str, pointer: str) -> _Refused:
        return _Refused(
            f"the {self.dialect} schema dialect cannot express {what} at "
            f"{_quoted(pointer)}"
        )

    def step(self, pointer: str, count: int = 1) -> None:
        """Count count steps of this reading, refusing a schema past the cap."""
        self.visits += count
        if self.visits > _MAX_VISITS:
            raise self.refuse(
                f"a schema whose reading takes more than {_MAX_VISITS} steps", pointer
            )

    def resolved(self, node: object, pointer: str) -> object:
        """node with its local references followed, refusing one that names nothing.

        A reference is followed to its end once per reading: the end of
        every reference met on the way is kept, so a chain of references
        that many nodes name costs one walk of the chain, each link a step.
        A chain that returns to a reference it already followed names no
        schema and is refused.
        """
        if type(node) is not dict:
            return node
        ref = cast(Dict[str, Any], node).get("$ref")
        if ref is None:
            return node
        chain: List[str] = []
        on_chain: Set[str] = set()
        target: object = node
        while ref is not None:
            if type(ref) is not str:
                raise self.refuse("a $ref that is not text", pointer)
            if ref in self.targets:
                target = self.targets[ref]
                break
            if ref == "#":
                target = None
                break
            name = ref[len(_LOCAL_REF) :]
            if not ref.startswith(_LOCAL_REF) or name not in self.defs:
                raise self.refuse("a $ref outside #/$defs", pointer)
            if ref in on_chain:
                raise self.refuse("a $ref cycle that names no schema", pointer)
            self.step(pointer)
            chain.append(ref)
            on_chain.add(ref)
            target = self.defs[name]
            if type(target) is not dict:
                break
            ref = cast(Dict[str, Any], target).get("$ref")
        for followed in chain:
            self.targets[followed] = target
        return target

    def admits_null(self, node: object, pointer: str, depth: int = 0) -> bool:
        """Whether a schema node takes null as a value.

        A node takes null when it does itself or a member of its unions
        does, through any chain of references. Each node is read once, and
        the verdict does not depend on which node of a reference cycle is
        asked first: every node of a cycle reaches the same members, so the
        cycle is settled as one (the strongly connected reading of its
        first node), True when any of them takes null.
        """
        return self._reach(node, pointer, depth)[0]

    def _reach(self, node: object, pointer: str, depth: int) -> Tuple[bool, int]:
        """The node's verdict and the earliest node being read that it reaches.

        A False verdict of a node that reaches a node still being read is
        that cycle's to settle and is not kept. A True verdict is the
        node's own, and every node read after it and still being read
        reaches it, so they are settled True with it.
        """
        if depth > _MAX_DEPTH:
            raise self.refuse("a schema nested this deep", pointer)
        node = self.resolved(node, pointer)
        if type(node) is not dict:
            return node is True, _SETTLED
        key = id(node)
        settled = self.admits.get(key)
        if settled is not None:
            return settled, _SETTLED
        order = self.reading.get(key)
        if order is not None:
            return False, order
        self.step(pointer)
        order = len(self.reading)
        self.reading[key] = order
        self.stack.append(key)
        schema = cast(Dict[str, Any], node)
        verdict = _takes_null(schema)
        earliest = order
        for union in ("anyOf", "oneOf"):
            members = schema.get(union)
            if verdict or type(members) is not list:
                continue
            for member in members:
                taken, reached = self._reach(member, pointer, depth + 1)
                earliest = min(earliest, reached)
                if taken:
                    verdict = True
                    break
        if verdict or earliest == order:
            self._settle(key, verdict)
            return verdict, _SETTLED
        return False, earliest

    def _settle(self, key: int, verdict: bool) -> None:
        """Settle key and every node read after it that is still being read."""
        while True:
            top = self.stack.pop()
            self.admits[top] = verdict
            if top == key:
                return

    def node(self, node: object, pointer: str, depth: int) -> Dict[str, Any]:
        """The node as this dialect sends it, or a refusal."""
        if depth > _MAX_DEPTH:
            raise self.refuse("a schema nested this deep", pointer)
        self.step(pointer)
        if type(node) is not dict:
            raise self.refuse(f"a schema that is {type_name(node)}", pointer)
        schema = cast(Dict[str, Any], node)
        sent: Dict[str, Any] = {}
        for key, value in schema.items():
            if type(key) is not str:
                raise self.refuse("a keyword that is not text", pointer)
            if key in self.dropped or key.startswith("x-"):
                continue
            if key not in self.carried:
                raise self.refuse(f"the keyword {_quoted(key)}", pointer)
            sent[key] = self.keyword(key, value, pointer, depth)
        self.structure(schema, sent, pointer)
        return sent

    def keyword(self, key: str, value: Any, pointer: str, depth: int) -> Any:
        """One carried keyword's value as sent, its subschemas read in turn."""
        here = _pointer(pointer, key)
        if key in ("properties", "$defs"):
            if type(value) is not dict:
                raise self.refuse(f"{key} that is not an object", here)
            sent: Dict[str, Any] = {}
            for name, sub in cast(Dict[str, Any], value).items():
                if type(name) is not str:
                    raise self.refuse(f"{key} with a name that is not text", here)
                sent[name] = self.node(sub, _pointer(here, name), depth + 1)
            return sent
        if key in ("anyOf", "oneOf", "prefixItems"):
            if type(value) is not list or not value:
                raise self.refuse(f"{key} that is not a non-empty list", here)
            return [
                self.node(sub, _pointer(here, str(index)), depth + 1)
                for index, sub in enumerate(cast(List[Any], value))
            ]
        if key == "items":
            if value is True or value is False:
                return value
            return self.node(value, here, depth + 1)
        if key == "additionalProperties":
            if value is True or value is False:
                return value
            return self.node(value, here, depth + 1)
        if key == "type":
            names = value if type(value) is list else [value]
            self.step(here, len(names))
            if not names or any(
                type(name) is not str or name not in _TYPE_NAMES for name in names
            ):
                raise self.refuse("a type outside the JSON types", here)
            if type(value) is list and self.dialect in _CLOSED_OBJECTS:
                raise self.refuse("a type given as a list", here)
            return list(value) if type(value) is list else value
        if key in ("required", "enum"):
            if type(value) is not list:
                raise self.refuse(f"{key} that is not a list", here)
            self.step(here, len(value))
            return list(value)
        if key == "$ref":
            self.resolved({"$ref": value}, here)
            return value
        return value

    def structure(
        self, schema: Dict[str, Any], sent: Dict[str, Any], pointer: str
    ) -> None:
        """Refuse what the dialect cannot express beside its keywords; apply OpenAI's required rule."""
        if self.dialect not in _CLOSED_OBJECTS:
            return
        is_object = schema.get("type") == "object" or "properties" in schema
        if is_object and sent.get("additionalProperties") is not False:
            raise self.refuse(
                "an open object (additionalProperties not false)", pointer
            )
        if not any(key in sent for key in ("type", "anyOf", "$ref", "enum", "const")):
            raise self.refuse("a schema with no type", pointer)
        if self.dialect == OPENAI_STRICT and is_object:
            self.require_every_property(schema, sent, pointer)

    def require_every_property(
        self, schema: Dict[str, Any], sent: Dict[str, Any], pointer: str
    ) -> None:
        """Make every property required, an optional one nullable, as strict mode needs."""
        properties = cast(Dict[str, Any], sent.get("properties", {}))
        # The names read once, so each property's lookup is one step.
        required = {
            name
            for name in cast(List[Any], schema.get("required", []))
            if type(name) is str
        }
        added: Set[str] = set()
        for name in properties:
            if name in required:
                continue
            original = cast(Dict[str, Any], schema["properties"])[name]
            here = _pointer(pointer, "properties", name)
            if self.admits_null(original, here):
                # Null already means a value for this field, so a removed
                # null would mean the default; only a null default agrees.
                if (
                    type(original) is not dict
                    or original.get("default", ...) is not None
                ):
                    raise self.refuse(
                        "a field that admits null and has a default other than null",
                        here,
                    )
                continue
            properties[name] = {"anyOf": [properties[name], {"type": "null"}]}
            added.add(name)
        if properties:
            sent["required"] = list(properties)
        if added:
            self.added[id(sent)] = frozenset(added)

    def recursion(self) -> None:
        """Refuse a schema whose references form a cycle, for a dialect without recursion."""
        edges: Dict[str, Set[str]] = {}

        def refs(node: object, into: Set[str], depth: int) -> None:
            # A container is two levels of the schema at most (a keyword's
            # object, then its subschema), so the depth bound is twice the
            # schema's; each container read is a step of the reading.
            if depth > 2 * _MAX_DEPTH:
                raise self.refuse("a schema nested this deep", "#")
            if type(node) is dict:
                self.step("#")
                for key, value in cast(Dict[str, Any], node).items():
                    if key == "$ref" and type(value) is str:
                        into.add(
                            "#"
                            if value == "#"
                            else value[len(_LOCAL_REF) :]
                            if value.startswith(_LOCAL_REF)
                            else value
                        )
                    elif key in ("enum", "const", "default", "examples"):
                        continue
                    else:
                        refs(value, into, depth + 1)
            elif type(node) is list:
                self.step("#", 1 + len(cast(List[Any], node)))
                for item in cast(List[Any], node):
                    refs(item, into, depth + 1)

        root_refs: Set[str] = set()
        refs({k: v for k, v in self.root.items() if k != "$defs"}, root_refs, 0)
        edges["#"] = root_refs
        for name, definition in self.defs.items():
            edges[name] = set()
            refs(definition, edges[name], 0)
        state: Dict[str, int] = {}
        for start in edges:
            if state.get(start):
                continue
            stack: List[Tuple[str, List[str]]] = [(start, sorted(edges[start]))]
            state[start] = 1
            while stack:
                name, pending = stack[-1]
                if not pending:
                    state[name] = 2
                    stack.pop()
                    continue
                target = pending.pop()
                if state.get(target) == 1:
                    where = "#" if target == "#" else _LOCAL_REF + target
                    raise self.refuse("a recursive schema", where)
                if target in edges and not state.get(target):
                    state[target] = 1
                    stack.append((target, sorted(edges[target])))


def _walked(schema: Mapping[str, Any], dialect: str) -> _Walk:
    if dialect not in _DIALECTS:
        raise ConfigurationError(
            f"no schema dialect is named {_quoted(dialect)}; the dialects are "
            f"{', '.join(sorted(_DIALECTS))}."
        )
    if type(schema) is not dict:
        raise _Refused(f"a response_schema must be a dict, got {type_name(schema)}")
    return _Walk(dialect, schema)


def schema_refusal(schema: Mapping[str, Any], dialect: str) -> Optional[str]:
    """Why the dialect cannot express schema, or None when it can.

    The reason names the keyword or the structure and its JSON pointer,
    never a value of the schema.

    Raises:
        ConfigurationError: When dialect names no dialect of this module.
    """
    try:
        _walked(schema, dialect)
    except _Refused as refused:
        return refused.reason
    return None


def prepared_schema(schema: Mapping[str, Any], dialect: str) -> PreparedSchema:
    """The schema as the dialect sends it.

    Raises:
        ConfigurationError: When the dialect cannot express the schema
            (the reason schema_refusal gives), or names no dialect.
    """
    try:
        walk = _walked(schema, dialect)
    except _Refused as refused:
        raise ConfigurationError(refused.reason) from None
    return PreparedSchema(
        schema=walk.sent,
        dialect=dialect,
        _added_nulls=dict(walk.added),
    )


# The deepest reply a null removal walks; a deeper reply is returned as is
# and validation judges it.
_MAX_REPLY_DEPTH = 256


class _Unreadable(Exception):
    """A reply this module leaves for validation: a repeated key, NaN or Infinity."""


def _pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _Unreadable(key)
        result[key] = value
    return result


def _refuse_constant(name: str) -> Any:
    raise _Unreadable(name)


def _json_kind(value: object) -> str:
    kind = type(value)
    if kind is bool:
        return "boolean"
    if kind is int:
        return "integer"
    if kind is float:
        return "number"
    if kind is str:
        return "string"
    if value is None:
        return "null"
    if kind is list:
        return "array"
    return "object"


# The characters of text one step of a comparison stands for.
_COMPARED_CHARS_PER_STEP = 1024

# The most of a removed null's JSON pointer the removal states; a longer
# pointer is cut with the bounded marker.
_REMOVED_PATH_CHARS = 1000

# A reply path as the null removal builds it: the parent path and the last
# segment, rendered only for a removed null; None is the root.
_Path = Optional[Tuple[Any, str]]


def _rendered(path: _Path) -> str:
    """The JSON pointer of path, at most _REMOVED_PATH_CHARS characters."""
    segments: List[str] = []
    while path is not None:
        path, segment = path
        segments.append(segment)
    pointer = "#"
    for segment in reversed(segments):
        if len(pointer) > _REMOVED_PATH_CHARS:
            break
        pointer = _escaped_join(pointer, segment[: _REMOVED_PATH_CHARS + 1])
    return bounded(pointer, _REMOVED_PATH_CHARS)


class _Nulls:
    """The removal of the nulls OpenAI strict mode added, over one parsed reply."""

    def __init__(self, prepared: PreparedSchema) -> None:
        self.added = prepared._added_nulls
        defs = prepared.schema.get("$defs", {})
        self.defs = cast(Dict[str, Any], defs if type(defs) is dict else {})
        self.root = prepared.schema
        self.removed: List[str] = []
        # A fit verdict by the ids of the value and the schema node; both stay
        # alive for the whole reading, so the ids name them.
        self.fitted: Dict[Tuple[int, int], bool] = {}
        # Where each reference followed so far ends, and the size of each
        # schema value compared against the reply, both read once.
        self.targets: Dict[str, object] = {}
        self.sizes: Dict[int, int] = {}
        self.visits = 0

    def visit(self, count: int = 1) -> None:
        """Count count steps, leaving a reply past the cap for validation."""
        self.visits += count
        if self.visits > _MAX_VISITS:
            raise _Unreadable("visits")

    def resolved(self, node: object) -> object:
        """node with its references followed, each followed once per reading."""
        if type(node) is not dict:
            return node
        ref = cast(Dict[str, Any], node).get("$ref")
        chain: List[str] = []
        on_chain: Set[str] = set()
        target: object = node
        # The prepared schema names only #/$defs and the root, and refuses a
        # chain with no end; a chain that still returns to a reference stops
        # at the node it returned from.
        while type(ref) is str and ref not in on_chain:
            if ref in self.targets:
                target = self.targets[ref]
                break
            self.visit()
            chain.append(ref)
            on_chain.add(ref)
            target = self.root if ref == "#" else self.defs.get(ref[len(_LOCAL_REF) :])
            if type(target) is not dict:
                break
            ref = cast(Dict[str, Any], target).get("$ref")
        for followed in chain:
            self.targets[followed] = target
        return target

    def size(self, value: object) -> int:
        """The steps one comparison against a schema value can take: its JSON values, and its text by the kilobyte.

        A container's size is read once per reading, its own containers
        with it; a container that holds itself counts as one value there.
        """
        if type(value) is str:
            return 1 + len(value) // _COMPARED_CHARS_PER_STEP
        if type(value) is not dict and type(value) is not list:
            return 1
        known = self.sizes.get(id(value))
        if known is not None:
            return known
        opened: Set[int] = set()
        pending: List[Tuple[object, bool]] = [(value, False)]
        while pending:
            item, children_read = pending.pop()
            members = list(
                cast(Dict[str, Any], item).values()
                if type(item) is dict
                else cast(List[Any], item)
            )
            if children_read:
                self.sizes[id(item)] = 1 + sum(
                    self.sizes.get(id(member), 1)
                    if type(member) is dict or type(member) is list
                    else self.size(member)
                    for member in members
                )
                continue
            if id(item) in self.sizes or id(item) in opened:
                continue
            opened.add(id(item))
            pending.append((item, True))
            pending.extend(
                (member, False)
                for member in members
                if (type(member) is dict or type(member) is list)
                and id(member) not in self.sizes
            )
        return self.sizes[id(value)]

    def fits(self, value: object, node: object, depth: int) -> bool:
        """Whether value has the shape of the schema node, read as far as the reply's tags.

        A verdict is kept per value and node, so unions sharing their
        targets are read once each.
        """
        node = self.resolved(node)
        if type(node) is not dict or depth > _MAX_REPLY_DEPTH:
            return node is not False
        key = (id(value), id(node))
        known = self.fitted.get(key)
        if known is not None:
            return known
        self.visit()
        verdict = self._fits(value, cast(Dict[str, Any], node), depth)
        self.fitted[key] = verdict
        return verdict

    def _fits(self, value: object, schema: Dict[str, Any], depth: int) -> bool:
        if "anyOf" in schema:
            # Each member asked is a step, read from memory or not.
            self.visit(len(schema["anyOf"]))
            return any(
                self.fits(value, member, depth + 1) for member in schema["anyOf"]
            )
        # A comparison is bounded by the schema value it reads, so it is
        # counted by that value's size.
        if "const" in schema:
            self.visit(self.size(schema["const"]))
            if value != schema["const"]:
                return False
        if "enum" in schema:
            self.visit(self.size(schema["enum"]))
            if value not in schema["enum"]:
                return False
        kind = schema.get("type")
        if type(kind) is str:
            actual = _json_kind(value)
            if actual != kind and not (actual == "integer" and kind == "number"):
                return False
        if type(value) is dict:
            properties = schema.get("properties", {})
            required = schema.get("required", ())
            self.visit(len(value) + len(required))
            if any(key not in properties for key in value):
                return False
            if any(key not in value for key in required):
                return False
            return all(
                self.fits(value[key], properties[key], depth + 1)
                for key in value
                if type(properties[key]) is dict
                and ("enum" in properties[key] or "const" in properties[key])
            )
        return True

    def strip(self, value: object, node: object, path: _Path, depth: int) -> None:
        if depth > _MAX_REPLY_DEPTH:
            return
        node = self.resolved(node)
        if type(node) is not dict:
            return
        self.visit()
        schema = cast(Dict[str, Any], node)
        members = schema.get("anyOf")
        if type(members) is list:
            self.visit(len(members))
            for member in members:
                if self.fits(value, member, depth + 1):
                    self.strip(value, member, path, depth + 1)
                    return
            return
        if type(value) is dict:
            self.visit(len(value))
            added = self.added.get(id(schema), frozenset())
            properties = schema.get("properties", {})
            for key in list(value):
                if key in added and value[key] is None:
                    del value[key]
                    self.removed.append(_rendered((path, key)))
                elif key in properties:
                    self.strip(value[key], properties[key], (path, key), depth + 1)
        elif type(value) is list and "items" in schema:
            for index, item in enumerate(value):
                self.strip(item, schema["items"], (path, str(index)), depth + 1)


def without_added_nulls(text: str, prepared: PreparedSchema) -> Tuple[str, List[str]]:
    """The reply with each null OpenAI strict mode added removed, and where they were.

    A model writing a strict-mode reply writes null for an optional field
    it leaves unset; removing that key lets validation apply the field's
    default. Only a key the dialect made nullable is removed, and only when
    its value is null. A reply that is not one JSON value, names a key
    twice, or holds NaN or Infinity is returned unchanged, so validation
    refuses it as written; so is a reply whose reading would take more
    steps than the cap. A removed key's path is cut at
    _REMOVED_PATH_CHARS characters. The text is rewritten only when a null
    was removed.
    """
    if not prepared.adds_nulls:
        return text, []
    try:
        value = json.loads(
            text, object_pairs_hook=_pairs, parse_constant=_refuse_constant
        )
    except (ValueError, _Unreadable, RecursionError):
        return text, []
    nulls = _Nulls(prepared)
    try:
        nulls.strip(value, prepared.schema, None, 0)
    except _Unreadable:
        return text, []
    if not nulls.removed:
        return text, []
    return json.dumps(value, ensure_ascii=False), nulls.removed


def strict_response_format(prepared: PreparedSchema) -> Dict[str, Any]:
    """The OpenAI-compatible response_format field that carries a schema in strict mode."""
    return {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": prepared.schema},
    }


@overload
def reply_without_added_nulls(
    text: str,
    prepared: Optional[PreparedSchema],
    provider: str,
    emit: Callable[[FairlibEvent], None],
) -> str: ...


@overload
def reply_without_added_nulls(
    text: Optional[str],
    prepared: Optional[PreparedSchema],
    provider: str,
    emit: Callable[[FairlibEvent], None],
) -> Optional[str]: ...


def reply_without_added_nulls(
    text: Optional[str],
    prepared: Optional[PreparedSchema],
    provider: str,
    emit: Callable[[FairlibEvent], None],
) -> Optional[str]:
    """The reply text with the nulls strict mode added removed, stating where they were.

    The text is unchanged when the call carried no schema, the schema added
    no null, or the reply holds none to remove (without_added_nulls). When
    a null is removed, emit receives AddedNullsRemovedEvent naming the
    paths, so the reply the model wrote is reproducible from the trace.
    """
    if text is None or prepared is None or not prepared.adds_nulls:
        return text
    rewritten, removed = without_added_nulls(text, prepared)
    if removed:
        logger.info(
            "%s reply: removed the nulls strict mode added at %s",
            provider,
            ", ".join(removed),
        )
        emit(AddedNullsRemovedEvent(provider=provider, paths=tuple(removed)))
    return rewritten


# The most of a model's refusal text a refusal error carries.
_REFUSAL_CHARS = 500

# The most of an unreadable reply's text a malformed-response error carries
# as raw_output; every adapter that keeps the reply on the error cuts it here.
RAW_OUTPUT_CHARS = 2000


def refused_reply(
    refusal: object, provider: str, *, usage: Optional[Usage] = None
) -> Optional[DegradedResponse]:
    """The typed failure of a reply the model declined in strict mode, or None.

    An OpenAI-compatible strict-mode reply carries the model's refusal text
    in its refusal field and no content. The failure carries that text,
    bounded, in its message and raw_output (kind MALFORMED_RESPONSE, not
    retryable), so the reason reaches the error, its event and the trace,
    and the reply's usage, so the provider-billed call is charged to the
    cost budget. None when refusal is not a non-empty str.
    """
    if not exact_isinstance(refusal, str) or not exact_str(refusal):
        return None
    text = bounded(exact_str(refusal), _REFUSAL_CHARS)
    return DegradedResponse.for_kind(
        DegradedResponse.Kind.MALFORMED_RESPONSE,
        f"{provider}: the model refused the call: {text}",
        provider=provider,
        raw_output=text,
        usage=usage,
    )
