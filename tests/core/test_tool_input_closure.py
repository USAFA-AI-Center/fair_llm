# tests/core/test_tool_input_closure.py
"""Closure of the tool input contract: what validation refuses, over generated schemas and generated values.

Each schema is drawn from a grammar of the shapes a tool input takes, the
shapes fairlib.core.tool_input_schema accepts (models with aliases, extra
config, typed extra keys and after-validators, nested, optional and union
fields in either union mode, discriminated unions with one or several tag
values, lists, fixed and variadic tuples, deques, sets of frozen models,
maps keyed by text, text enums and literals, integers, integer enums and
literals, or any key, root models of a list or a map, TypedDicts, stdlib
and pydantic dataclasses, one config-less class under two fields, JSON
text fields, Any, a recursive model, and leaves with validators, dates and
paths). About one schema in four declares extra="allow" somewhere, and
then every level declares extra (forbid or allow); the rest leave levels
at the default, ignore or forbid, and are validated with extra="forbid".
Each clean input is built from that grammar, not from the JSON Schema
under test. For every schema and input:

1. the executor accepts the clean input, refuses one key injected into a
   dict at a random depth exactly when pydantic validating the raw input
   with the same extra setting (forbid, or the declared configuration of
   an allow schema) refuses it, names its dotted path when the level is
   closed, and gives validate_tool_input's verdict; an object where a
   field takes a scalar is refused at that field;
2. a standard JSON Schema validator reading the published schema accepts
   the clean input, rejects the injected key at a closed level and accepts
   it at a map or an open level (a key inside JSON text is left out: the
   text's content schema is an annotation to a validator), and the clean
   input, validated and dumped under its wire keys (input_wire_dump), is
   accepted again and validates to the same value;
3. the action schema over each generated schema has every keyword
   classified by every provider dialect (carried, left out, or a refusal
   the dialect is expected to make), and a dialect that takes it sends a
   schema that takes the clean action, OpenAI strict's added nulls
   round-trip, and the grammar compiled from it accepts the action text;
4. on a host with a live Ollama server, a reply constrained to an action
   schema is one the validation accepts;
5. the core kinds and map key kinds the corpus reaches are the grammar
   check's accepted sets exactly, so a kind the check accepts has an axis
   here, and both kinds of level are reached.

A schema that declares allow and leaves one level undeclared is refused at
registration, naming that level. Integer keys not in plain form are
refused on purpose and pinned in tests/core/test_tool_input_schema.py, as
are the shapes refused at registration.

The value-language property row drives generated values of many kinds
(the six base containers and instrumented subclasses of each, dict keys,
models with extras or a replaced stored dict, dataclasses, RootModels,
cycles, deep nesting, enum members of every mixin, views, custom
iterables, generators, networks, instrumented leaves, opaque objects)
around an unvalidated model instance, through validate_tool_input, the
executor without and with a security manager, and the isolated request
builder followed by the child's validation, and asserts that no
unvalidated instance reaches a tool and no value's own iteration,
item, attribute, property or dump method runs, outside the stated
carve-out of a non-container value held at an Any position.
"""

from __future__ import annotations

import array
import asyncio
import collections
import collections.abc
import copy
import dataclasses
import datetime
import decimal
import enum
import ipaddress
import json
import pathlib
import random
import types
from typing import (
    Annotated,
    Any,
    Deque,
    Dict,
    FrozenSet,
    List,
    Literal,
    Sequence,
    Set,
    Tuple,
    Union,
)
from typing import Optional as TypingOptional

import jsonschema
import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    Json,
    RootModel,
    ValidationError,
    create_model,
    model_validator,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic_core import to_jsonable_python
from typing_extensions import NotRequired, TypedDict

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.bounded_request import tool_input_wire
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import (
    _ACCEPTED_NODE_KINDS,
    _KEY_KINDS,
    _grammar_nodes,
    action_json_schema,
    input_json_schema,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext
from fairlib.modules.mal.schema_dialects import (
    _ANNOTATIONS,
    _CARRIED,
    _VALUE_CONSTRAINTS,
    ANTHROPIC,
    GEMINI,
    GRAMMAR,
    OPENAI_STRICT,
    _Nulls,
    prepared_schema,
    schema_refusal,
    without_added_nulls,
)
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one

SEEDS = (20260929, 20260930, 20261001)
SCHEMAS = 200
INPUTS_PER_SCHEMA = 8
MAX_DEPTH = 4


def _same(value: Any) -> Any:
    return value


def _same_model(self: Any) -> Any:
    return self


_SCALARS: tuple[tuple[Any, Any], ...] = (
    (int, lambda rng: rng.randint(-5, 50)),
    (str, lambda rng: rng.choice(["a", "b c", "x-y", ""])),
    (bool, lambda rng: rng.random() < 0.5),
    (float, lambda rng: rng.choice([0.5, 2.0, -1.25])),
    (Annotated[str, BeforeValidator(_same)], lambda rng: rng.choice(["p", "q r"])),
    (datetime.date, lambda rng: rng.choice(["2024-01-02", "1999-12-31"])),
    (pathlib.Path, lambda rng: rng.choice(["a/b", "c.txt"])),
)

# Map key kinds, by the grammar's map kind.
_TEXT_KEYS = ("str", "str_enum", "str_literal", "any")
_INTEGER_KEYS = ("int", "int_enum")


@dataclasses.dataclass
class _Field:
    name: str
    alias: TypingOptional[str]
    spec: "_Spec"
    required: bool

    @property
    def wire(self) -> str:
        return self.alias or self.name


@dataclasses.dataclass
class _Spec:
    kind: str
    inner: TypingOptional["_Spec"] = None
    items: list["_Spec"] = dataclasses.field(default_factory=list)
    fields: list[_Field] = dataclasses.field(default_factory=list)
    extra: str = "ignore"
    after: bool = False
    scalar: int = 0
    tags: list[str] = dataclasses.field(default_factory=list)
    keys: str = "str"
    domain: list[Any] = dataclasses.field(default_factory=list)
    mode: str = "smart"
    extras: TypingOptional["_Spec"] = None
    key_type: Any = None


class _Grammar:
    """Draws specs, builds their pydantic types, and builds clean values.

    has_allow is drawn per schema: when set, every level declares extra
    (forbid or allow) and the schema validates with its declared config;
    otherwise levels leave extra at the default, ignore or forbid, and the
    schema validates with extra="forbid".
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.counter = 0
        self.has_allow = False
        self.built: dict[tuple[int, str], tuple[_Spec, Any]] = {}

    def extra_choice(self, choices: list[str]) -> str:
        """A level's extra setting: forbid or allow under has_allow, else one of choices that is not allow."""
        if self.has_allow:
            return self.rng.choice(["forbid", "allow"])
        return self.rng.choice([choice for choice in choices if choice != "allow"])

    def fresh(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    # Specs.

    def fields(self, depth: int, count: int, aliases: bool = True) -> list[_Field]:
        drawn: list[_Field] = []
        for _ in range(count):
            name = self.fresh("f")
            alias = self.fresh("a") if aliases and self.rng.random() < 0.3 else None
            previous = drawn[-1].spec if drawn else None
            if (
                previous is not None
                and previous.kind in ("typeddict", "dataclass")
                and self.rng.random() < 0.5
            ):
                # One config-less class under two fields of one parent.
                spec = previous
            else:
                spec = self.spec(depth + 1)
            drawn.append(_Field(name, alias, spec, self.rng.random() < 0.7))
        return drawn

    def model(self, depth: int, count: int) -> _Spec:
        rng = self.rng
        fields = self.fields(depth, count)
        extra = self.extra_choice(["ignore", "ignore", "forbid", "inherit"])
        extras = None
        if extra == "allow" and depth < MAX_DEPTH - 1 and rng.random() < 0.4:
            extras = self.model(depth + 1, rng.randint(1, 2))
            extras.extra = "forbid"
            extras.extras = None
        return _Spec(
            "model",
            fields=fields,
            extra=extra,
            after=rng.random() < 0.15,
            extras=extras,
        )

    def spec(self, depth: int) -> _Spec:
        rng = self.rng
        if depth >= MAX_DEPTH:
            return _Spec("scalar", scalar=rng.randrange(len(_SCALARS)))
        kind = rng.choices(
            [
                "scalar",
                "model",
                "list",
                "tuple",
                "tuple_var",
                "deque",
                "set",
                "dict_str",
                "dict_int",
                "optional",
                "union",
                "tagged",
                "discriminated",
                "typeddict",
                "dataclass",
                "pdataclass",
                "json",
                "recursive",
                "root_list",
                "root_dict",
                "any",
            ],
            weights=[22, 16, 6, 4, 3, 3, 3, 5, 4, 5, 4, 3, 3, 5, 4, 4, 4, 2, 2, 2, 2],
        )[0]
        if kind == "scalar":
            return _Spec("scalar", scalar=rng.randrange(len(_SCALARS)))
        if kind == "model":
            return self.model(depth, rng.randint(1, 3))
        if kind in ("dict_str", "dict_int"):
            keys = rng.choice(_TEXT_KEYS if kind == "dict_str" else _INTEGER_KEYS)
            domain: list[Any] = []
            if keys in ("str_enum", "str_literal"):
                domain = [self.fresh("v") for _ in range(3)]
            elif keys == "int_enum":
                domain = rng.sample(range(100), 3)
            return _Spec(
                kind,
                inner=self.spec(depth + 1),
                keys=keys,
                domain=domain,
                after=rng.random() < 0.15,
            )
        if kind in ("list", "tuple_var", "deque", "optional", "root_list", "root_dict"):
            return _Spec(kind, inner=self.spec(depth + 1), after=rng.random() < 0.15)
        if kind == "tuple":
            return _Spec(kind, items=[self.spec(depth + 1) for _ in range(2)])
        if kind == "set":
            # A set holds frozen models of scalars, the hashable members a
            # JSON array of objects validates into.
            fields = [
                _Field(self.fresh("f"), None, _Spec("scalar", scalar=0), True)
                for _ in range(rng.randint(1, 2))
            ]
            return _Spec("set", inner=_Spec("frozen", fields=fields))
        if kind == "union":
            # Each member requires a key of its own, so exactly one member
            # can be the value.
            members = []
            for _ in range(2):
                member = self.model(depth, rng.randint(0, 2))
                member.fields.insert(
                    0, _Field(self.fresh("u"), None, _Spec("scalar", scalar=0), True)
                )
                members.append(member)
            return _Spec(
                "union",
                items=members,
                mode="left_to_right" if rng.random() < 0.3 else "smart",
            )
        if kind in ("tagged", "discriminated"):
            members = []
            for index in range(2):
                member = self.model(depth, rng.randint(1, 2))
                # A plain union tells its members apart by one constant tag;
                # a discriminated one may map several tag values to a member.
                several = kind == "discriminated" and rng.random() < 0.5
                member.tags = [f"t{index}a", f"t{index}b"] if several else [f"t{index}"]
                members.append(member)
            return _Spec(kind, items=members)
        if kind == "typeddict":
            return _Spec(
                "typeddict",
                fields=self.fields(depth, rng.randint(1, 3), aliases=False),
                extra=self.extra_choice(["ignore", "inherit"]),
            )
        if kind == "dataclass":
            return _Spec(
                "dataclass",
                fields=self.fields(depth, rng.randint(1, 3), aliases=False),
                extra=self.extra_choice(["ignore", "inherit"]),
            )
        if kind == "pdataclass":
            return _Spec(
                "pdataclass",
                fields=self.fields(depth, rng.randint(1, 3)),
                extra=self.extra_choice(["ignore", "forbid", "inherit"]),
            )
        if kind == "json":
            return _Spec("json", inner=self.model(depth, rng.randint(1, 2)))
        if kind == "any":
            return _Spec("any")
        return _Spec("recursive")

    # Types.

    def key_type(self, spec: _Spec) -> Any:
        """The key type of a map spec, built once per spec."""
        if spec.key_type is None:
            if spec.keys in ("str", "int"):
                spec.key_type = str if spec.keys == "str" else int
            elif spec.keys == "any":
                spec.key_type = Any
            elif spec.keys == "str_enum":
                spec.key_type = enum.Enum(
                    self.fresh("SE"),
                    [(value, value) for value in spec.domain],
                    type=str,
                )
            elif spec.keys == "int_enum":
                spec.key_type = enum.IntEnum(
                    self.fresh("IE"), [(f"K{value}", value) for value in spec.domain]
                )
            else:
                spec.key_type = Literal.__getitem__(tuple(spec.domain))  # pyright: ignore[reportAttributeAccessIssue]
        return spec.key_type

    def build(self, spec: _Spec, parent: str = "ignore") -> Any:
        kind = spec.kind
        if kind == "scalar":
            return _SCALARS[spec.scalar][0]
        if kind == "any":
            return Any
        if kind in ("list", "dict_str", "dict_int"):
            inner = self.build(spec.inner, parent)  # pyright: ignore[reportArgumentType]
            if kind == "list":
                built: Any = List[inner]
            else:
                built = Dict[self.key_type(spec), inner]
            return Annotated[built, AfterValidator(_same)] if spec.after else built
        if kind == "tuple":
            parts = tuple(self.build(item, parent) for item in spec.items)
            return Tuple[parts]
        if kind == "tuple_var":
            return Tuple[self.build(spec.inner, parent), ...]  # pyright: ignore[reportArgumentType]
        if kind == "deque":
            return Deque[self.build(spec.inner, parent)]  # pyright: ignore[reportArgumentType]
        if kind == "set":
            member = self.build(spec.inner, parent)  # pyright: ignore[reportArgumentType]
            return Set[member] if self.rng.random() < 0.5 else FrozenSet[member]
        if kind == "optional":
            return TypingOptional[self.build(spec.inner, parent)]  # pyright: ignore[reportArgumentType]
        if kind in ("root_list", "root_dict"):
            # A root model validates its root under its own (default) config.
            inner = self.build(spec.inner, "ignore")  # pyright: ignore[reportArgumentType]
            shape = List[inner] if kind == "root_list" else Dict[str, inner]
            return type(self.fresh("Root"), (RootModel[shape],), {})
        if kind in ("union", "tagged"):
            members = Union[tuple(self.build(item, parent) for item in spec.items)]
            if spec.mode == "left_to_right":
                return Annotated[members, Field(union_mode="left_to_right")]
            return members
        if kind == "discriminated":
            members = tuple(self.build(item, parent) for item in spec.items)
            return Annotated[Union[members], Field(discriminator="tag")]
        if kind == "json":
            return Json[self.build(spec.inner, parent)]  # pyright: ignore[reportArgumentType]
        if kind == "recursive":
            return _RecursiveDeclared if self.has_allow else _Recursive
        if kind == "frozen":
            return create_model(  # pyright: ignore[reportCallIssue]
                self.fresh("Frozen"),
                __config__=ConfigDict(
                    frozen=True, extra="forbid" if self.has_allow else "ignore"
                ),
                **{f.name: (int, ...) for f in spec.fields},  # pyright: ignore[reportArgumentType]
            )
        # A spec reused under two fields builds one class; the memo holds
        # the spec too, so its id is never reused.
        memo = (id(spec), parent)
        if memo not in self.built:
            self.built[memo] = (spec, self.build_class(spec, parent))
        return self.built[memo][1]

    def _extra(self, spec: _Spec) -> TypingOptional[str]:
        """The extra config a class declares, None for one that declares none."""
        return None if spec.extra == "inherit" else spec.extra

    def build_class(self, spec: _Spec, parent: str) -> Any:
        extra = self._extra(spec)
        own = _effective(spec, parent)
        if spec.kind == "model":
            annotations: dict[str, Any] = {}
            namespace: dict[str, Any] = {}
            for field in spec.fields:
                built = self.build(field.spec, own)
                # A field that may be left out defaults to None, so it takes
                # None too, and a wire dump of the value validates again.
                annotations[field.name] = (
                    built if field.required else TypingOptional[built]
                )
                namespace[field.name] = Field(
                    ... if field.required else None, alias=field.alias
                )
            if spec.tags:
                annotations["tag"] = Literal.__getitem__(tuple(spec.tags))  # pyright: ignore[reportAttributeAccessIssue]
            if spec.extras is not None:
                annotations["__pydantic_extra__"] = Dict[
                    str, self.build(spec.extras, "ignore")
                ]
            if spec.after:
                namespace["after_check"] = model_validator(mode="after")(_same_model)
            namespace["__annotations__"] = annotations
            namespace["model_config"] = ConfigDict(extra=extra)  # pyright: ignore[reportArgumentType]
            return type(self.fresh("M"), (BaseModel,), namespace)
        if spec.kind == "typeddict":
            typed_fields = {}
            for field in spec.fields:
                annotation = self.build(field.spec, own)
                typed_fields[field.name] = (
                    annotation if field.required else NotRequired[annotation]
                )
            typed = TypedDict(self.fresh("TD"), typed_fields)  # pyright: ignore[reportArgumentType]
            if extra is not None:
                typed.__pydantic_config__ = ConfigDict(extra=extra)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
            return typed
        ordered = sorted(spec.fields, key=lambda f: not f.required)
        if spec.kind == "dataclass":
            made = dataclasses.make_dataclass(
                self.fresh("DC"),
                [
                    (f.name, self.build(f.spec, own))
                    if f.required
                    else (
                        f.name,
                        TypingOptional[self.build(f.spec, own)],
                        dataclasses.field(default=None),
                    )
                    for f in ordered
                ],
            )
            if extra is not None:
                made.__pydantic_config__ = ConfigDict(extra=extra)  # pyright: ignore[reportArgumentType]
            return made
        made = dataclasses.make_dataclass(
            self.fresh("PD"),
            [
                (
                    f.name,
                    self.build(f.spec, own)
                    if f.required
                    else TypingOptional[self.build(f.spec, own)],
                    Field(... if f.required else None, alias=f.alias),
                )
                for f in ordered
            ],
        )
        return pydantic_dataclass(made, config=ConfigDict(extra=extra))  # pyright: ignore[reportArgumentType]

    # Values.

    def value(
        self,
        spec: _Spec,
        slots: list,
        path: tuple,
        parent: str = "ignore",
        in_json: bool = False,
    ) -> Any:
        """A clean value for spec; each dict it holds is recorded in slots as (dict, level, path, value spec, inside JSON text)."""
        rng = self.rng
        kind = spec.kind
        if kind in ("root_list", "root_dict"):
            # A root model validates its root under its own (default) config.
            parent = "ignore"
        if kind == "scalar":
            return _SCALARS[spec.scalar][1](rng)
        if kind == "any":
            given = {self.fresh("any"): rng.randint(0, 9)}
            slots.append((given, "open", path, None, in_json))
            return given
        if kind in ("list", "tuple_var", "deque", "root_list"):
            items = [
                self.value(spec.inner, slots, path + (str(index),), parent, in_json)  # pyright: ignore[reportArgumentType]
                for index in range(rng.randint(0, 2))
            ]
            if kind == "tuple_var" and rng.random() < 0.5:
                return tuple(items)
            if kind == "deque" and rng.random() < 0.5:
                return collections.deque(items)
            return items
        if kind == "tuple":
            items = [
                self.value(item, slots, path + (str(index),), parent, in_json)
                for index, item in enumerate(spec.items)
            ]
            return tuple(items) if rng.random() < 0.5 else items
        if kind == "set":
            members = []
            for index in range(rng.randint(0, 2)):
                member = {
                    f.name: index * 10 + rng.randint(0, 9)
                    for f in spec.inner.fields  # pyright: ignore[reportOptionalMemberAccess]
                }
                slots.append((member, "closed", path + (str(index),), None, in_json))
                members.append(member)
            return members
        if kind in ("dict_str", "dict_int", "root_dict"):
            keys = "str" if kind == "root_dict" else spec.keys
            if keys in ("str", "any"):
                drawn: list[Any] = [self.fresh("k") for _ in range(rng.randint(0, 2))]
            elif keys == "int":
                drawn = rng.sample(range(100), rng.randint(0, 2))
            else:
                drawn = rng.sample(spec.domain, rng.randint(0, 2))
            given: dict = {}
            for key in drawn:
                text = str(key)
                assert spec.inner is not None
                given[text] = self.value(
                    spec.inner, slots, path + (text,), parent, in_json
                )
            level = "map" if keys in ("str", "any") else "keyed_map"
            slots.append((given, level, path, spec.inner, in_json))
            return given
        if kind == "optional":
            if rng.random() < 0.3:
                return None
            return self.value(spec.inner, slots, path, parent, in_json)  # pyright: ignore[reportArgumentType]
        if kind in ("union", "tagged", "discriminated"):
            return self.value(rng.choice(spec.items), slots, path, parent, in_json)
        if kind == "json":
            return _JsonText(self.value(spec.inner, slots, path, parent, True))  # pyright: ignore[reportArgumentType]
        if kind == "recursive":
            given = {"name": "r"}
            if rng.random() < 0.5:
                given["child"] = {"name": "leaf"}
                slots.append(
                    (given["child"], "closed", path + ("child",), None, in_json)
                )
            slots.append((given, "closed", path, None, in_json))
            slots.append((given, "scalar", path + ("name",), "name", in_json))
            return given
        # model, typeddict, dataclass, pdataclass
        own = _effective(spec, parent)
        given = {}
        chosen = [f for f in spec.fields if f.required or rng.random() < 0.5]
        rng.shuffle(chosen)
        for field in chosen:
            given[field.wire] = self.value(
                field.spec, slots, path + (field.wire,), own, in_json
            )
            if field.spec.kind == "scalar":
                slots.append(
                    (given, "scalar", path + (field.wire,), field.wire, in_json)
                )
        if spec.tags:
            given["tag"] = rng.choice(spec.tags)
            items = list(given.items())
            rng.shuffle(items)
            given.clear()
            given.update(items)
        if spec.extras is not None:
            for _ in range(rng.randint(0, 2)):
                key = self.fresh("x")
                given[key] = self.value(
                    spec.extras, slots, path + (key,), "ignore", in_json
                )
        if spec.extras is not None:
            level = "extras"
        else:
            level = "open" if own == "allow" else "closed"
        slots.append((given, level, path, spec.extras, in_json))
        return given


def _effective(spec: _Spec, parent: str) -> str:
    """The extra behaviour validation applies to a class: its own, or its parent's when it declares none."""
    return parent if spec.extra == "inherit" else spec.extra


class _JsonText:
    """A JSON text field's content, written out as text once injection is done."""

    def __init__(self, content: Any) -> None:
        self.content = content


def _written(value: Any) -> Any:
    """value with every JSON text field written out as its JSON text."""
    if isinstance(value, _JsonText):
        return json.dumps(_json_data(_written(value.content)))
    if isinstance(value, dict):
        return {key: _written(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_written(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_written(item) for item in value)
    if isinstance(value, collections.deque):
        return collections.deque(_written(item) for item in value)
    return value


def _json_data(value: Any) -> Any:
    """value with every tuple and deque as a list, the shape JSON text holds."""
    if isinstance(value, dict):
        return {key: _json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, collections.deque)):
        return [_json_data(item) for item in value]
    return value


def _reachable(value: Any) -> set[int]:
    """The ids of every dict reachable from a clean value, through JSON text content too."""
    found: set[int] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, _JsonText):
            stack.append(item.content)
        elif isinstance(item, dict):
            found.add(id(item))
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, collections.deque)):
            stack.extend(item)
    return found


class _Recursive(BaseModel):
    name: str
    child: TypingOptional["_Recursive"] = None


class _RecursiveDeclared(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    child: TypingOptional["_RecursiveDeclared"] = None


class _Probe(AbstractTool):
    name = "probe"
    description = "Takes a generated input."
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, schema: type[BaseModel]) -> None:
        self.input_schema = schema

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> TextResult:
        return TextResult(result="ok")


def _normalize(executor: ToolExecutor, schema: type[BaseModel], value: Any) -> Any:
    return executor._normalize_input(_Probe(schema), value)


def _specs(spec: _Spec) -> list[_Spec]:
    """Every spec under spec, spec included, each once."""
    found: list[_Spec] = []
    seen: set[int] = set()
    stack = [spec]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        found.append(item)
        stack.extend(field.spec for field in item.fields)
        stack.extend(item.items)
        stack.extend(child for child in (item.inner, item.extras) if child is not None)
    return found


def _declares_allow(spec: _Spec) -> bool:
    return any(item.extra == "allow" for item in _specs(spec))


def _pydantic_errors(schema: Any, value: Any, allow: bool) -> TypingOptional[list]:
    """Pydantic's own errors for the raw value under the schema's extra setting, None when it accepts."""
    try:
        schema.model_validate(value, extra=None if allow else "forbid")
    except ValidationError as exc:
        return exc.errors(include_input=False, include_url=False)
    return None


def _refuses_key(errors: TypingOptional[list], key: str) -> bool:
    """Whether pydantic's errors refuse the injected key as one the schema does not declare."""
    return errors is not None and any(
        error["type"] in ("extra_forbidden", "unexpected_keyword_argument")
        and error["loc"]
        and error["loc"][-1] == key
        for error in errors
    )


def _verdict(call: Any) -> str:
    """A dispatch's refusal text, or the empty string when it accepts."""
    try:
        call()
    except ToolInputValidationError as exc:
        return str(exc)
    return ""


def _cases(seed: int):
    rng = random.Random(seed)
    grammar = _Grammar(rng)
    for _ in range(SCHEMAS):
        grammar.has_allow = rng.random() < 0.25
        spec = grammar.model(0, rng.randint(1, 4))
        yield grammar, spec, grammar.build(spec)


class _Corpus:
    """One seed's run of every schema-closure oracle, read by the rows below."""

    def __init__(self, seed: int) -> None:
        self.validation: list[str] = []
        self.published: list[str] = []
        self.injected = 0
        self.refused = 0
        self.allow_schemas = 0
        self.kinds: set[str] = set()
        self.key_kinds: set[str] = set()
        executor = ToolExecutor(ToolRegistry())
        for grammar, spec, schema in _cases(seed):
            met, keys = _grammar_nodes(schema)
            self.kinds |= met
            self.key_kinds |= keys
            allow = _declares_allow(spec)
            self.allow_schemas += int(allow)
            validator = jsonschema.Draft202012Validator(input_json_schema(schema))
            for _ in range(INPUTS_PER_SCHEMA):
                self._check_input(executor, grammar, spec, schema, allow, validator)

    def _check_input(
        self,
        executor: ToolExecutor,
        grammar: _Grammar,
        spec: _Spec,
        schema: Any,
        allow: bool,
        validator: Any,
    ) -> None:
        rng = grammar.rng
        slots: list = []
        clean = grammar.value(spec, slots, ())
        written = _written(clean)
        # Row 1: the clean input is accepted, by the executor and by
        # validate_tool_input alike.
        executed = _verdict(lambda: _normalize(executor, schema, written))
        direct = _verdict(
            lambda: validate_tool_input(schema, written, tool_name="probe")
        )
        if executed or direct:
            self.validation.append(f"clean input refused for {schema}: {executed}")
            return
        # Row 2: a standard validator takes the clean input, and the
        # validated value round-trips under its wire keys.
        if not validator.is_valid(_json_data(written)):
            self.published.append(f"jsonschema refuses the clean input of {schema}")
        validated = validate_tool_input(schema, written, tool_name="probe")
        again = _verdict(
            lambda: _normalize(executor, schema, input_wire_dump(validated))
        )
        if again:
            self.published.append(f"wire dump refused for {schema}: {again}")
        elif _normalize(executor, schema, input_wire_dump(validated)) != validated:
            self.published.append(f"wire dump changed the value of {schema}")
        reachable = _reachable(clean)
        for slot in slots:
            assert id(slot[0]) in reachable, f"slot {slot[2]} is not in the input"
        # Row 1: an object where a field takes a scalar is refused at that field.
        scalars = [slot for slot in slots if slot[1] == "scalar"]
        if scalars:
            holder, _, path, field, _ = rng.choice(scalars)
            kept = holder[field]
            key = grammar.fresh("zz_")
            holder[field] = {key: 1}
            dotted = ".".join(path)
            message = _verdict(lambda: _normalize(executor, schema, _written(clean)))
            if not message:
                self.validation.append(
                    f"object at scalar {dotted} accepted for {schema}"
                )
            elif repr(dotted) not in message:
                self.validation.append(f"refusal does not name {dotted!r}: {message}")
            holder[field] = kept
        # Rows 1 and 2: one injected key.
        usable = [
            slot for slot in slots if slot[1] in ("closed", "open", "map", "extras")
        ]
        if not usable:
            return
        target, level, path, value_spec, in_json = rng.choice(usable)
        key = grammar.fresh("zz_")
        if level in ("map", "extras"):
            target[key] = grammar.value(value_spec, [], path + (key,), "ignore")
        else:
            target[key] = 1
        written = _written(clean)
        dotted = ".".join(path + (key,))
        self.injected += 1
        message = _verdict(lambda: _normalize(executor, schema, written))
        direct = _verdict(
            lambda: validate_tool_input(schema, written, tool_name="probe")
        )
        if message != direct:
            self.validation.append(
                f"executor and validate_tool_input differ on {dotted}"
            )
        refused = bool(message) and key in message
        if message and not refused:
            self.validation.append(f"refused for another reason at {dotted}: {message}")
            return
        self.refused += int(refused)
        closed = level == "closed"
        if refused and closed and repr(dotted) not in message:
            self.validation.append(f"refusal does not name {dotted!r}: {message}")
        if refused != closed:
            self.validation.append(
                f"{'refused' if refused else 'accepted'} {dotted} at a "
                f"{level} level of {schema}"
            )
        if refused != _refuses_key(_pydantic_errors(schema, written, allow), key):
            self.validation.append(
                f"pydantic disagrees on {dotted} ({'refused' if refused else 'accepted'} "
                f"by the executor) for {schema}"
            )
        if not in_json and validator.is_valid(_json_data(written)) == closed:
            self.published.append(
                f"jsonschema {'accepts' if closed else 'refuses'} {dotted} at a "
                f"{level} level of {schema}"
            )


_CORPORA: dict[int, _Corpus] = {}


def _corpus(seed: int) -> _Corpus:
    if seed not in _CORPORA:
        _CORPORA[seed] = _Corpus(seed)
    return _CORPORA[seed]


@pytest.mark.parametrize("seed", SEEDS)
def test_validation_refuses_an_undeclared_key_exactly_as_pydantic_does(seed):
    corpus = _corpus(seed)
    assert not corpus.validation, "\n".join(corpus.validation[:20])


@pytest.mark.parametrize("seed", SEEDS)
def test_the_published_schema_agrees_with_validation(seed):
    corpus = _corpus(seed)
    assert not corpus.published, "\n".join(corpus.published[:20])


@pytest.mark.parametrize("seed", SEEDS)
def test_the_corpus_reaches_every_accepted_kind_and_both_kinds_of_level(seed):
    corpus = _corpus(seed)
    assert corpus.kinds == _ACCEPTED_NODE_KINDS
    assert corpus.key_kinds == _KEY_KINDS
    assert corpus.allow_schemas > SCHEMAS // 10
    assert corpus.refused > SCHEMAS
    assert corpus.injected - corpus.refused > SCHEMAS // 4


_LEVEL_KINDS = ("model", "typeddict", "dataclass", "pdataclass")


@pytest.mark.parametrize("seed", SEEDS)
def test_an_allow_schema_with_one_undeclared_level_is_refused_naming_it(seed):
    rng = random.Random(seed)
    grammar = _Grammar(rng)
    grammar.has_allow = True
    refused = 0
    for _ in range(40):
        spec = grammar.model(0, rng.randint(1, 3))
        spec.extra = "allow"
        levels = [
            item
            for item in _specs(spec)
            if item is not spec and item.kind in _LEVEL_KINDS
        ]
        if not levels:
            continue
        target = rng.choice(levels)
        target.extra = "inherit"
        schema = grammar.build(spec)
        name = next(
            built.__name__ for held, built in grammar.built.values() if held is target
        )
        with pytest.raises(ConfigurationError) as caught:
            input_json_schema(schema)
        assert f"{name} declares no extra setting" in str(caught.value)
        refused += 1
    assert refused >= 10


# The value-language property row: generated values of many kinds around
# an unvalidated model instance, through every dispatch path.

_CALLS: list[str] = []


def _record(tag: str) -> None:
    _CALLS.append(tag)


class _Sub(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: int


def _unvalidated() -> _Sub:
    return _Sub.model_construct(x="bad")


class _AnyRoot(RootModel[Any]):
    pass


@dataclasses.dataclass
class _Data:
    s: Any


@dataclasses.dataclass
class _DataWithGetattribute:
    s: Any

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("__"):
            _record("ITER:_DataWithGetattribute.__getattribute__")
        return object.__getattribute__(self, name)


@pydantic_dataclass
class _PydanticData:
    s: Any


class _Holder(BaseModel):
    s: Any = None


class _InstrumentedHolder(BaseModel):
    s: Any = None

    def __iter__(self) -> Any:
        _record("ITER:_InstrumentedHolder.__iter__")
        return super().__iter__()

    def __getattr__(self, name: str) -> Any:
        _record("ITER:_InstrumentedHolder.__getattr__")
        return super().__getattr__(name)  # pyright: ignore[reportAttributeAccessIssue]

    def model_dump(self, *args: Any, **kwargs: Any) -> Any:
        _record("ITER:_InstrumentedHolder.model_dump")
        return super().model_dump(*args, **kwargs)


class _OpenHolder(BaseModel):
    model_config = ConfigDict(extra="allow")


_Pair = collections.namedtuple("_Pair", "s")


class _ListI(list):
    def __iter__(self) -> Any:
        _record("ITER:_ListI.__iter__")
        return list.__iter__(self)

    def __getitem__(self, index: Any) -> Any:
        _record("ITER:_ListI.__getitem__")
        return list.__getitem__(self, index)

    def __len__(self) -> int:
        _record("ITER:_ListI.__len__")
        return list.__len__(self)


class _TupleI(tuple):
    def __iter__(self) -> Any:
        _record("ITER:_TupleI.__iter__")
        return tuple.__iter__(self)

    def __getitem__(self, index: Any) -> Any:
        _record("ITER:_TupleI.__getitem__")
        return tuple.__getitem__(self, index)

    def __len__(self) -> int:
        _record("ITER:_TupleI.__len__")
        return tuple.__len__(self)


class _DictI(dict):
    def items(self) -> Any:
        _record("ITER:_DictI.items")
        return dict.items(self)

    def keys(self) -> Any:
        _record("ITER:_DictI.keys")
        return dict.keys(self)

    def values(self) -> Any:
        _record("ITER:_DictI.values")
        return dict.values(self)

    def __iter__(self) -> Any:
        _record("ITER:_DictI.__iter__")
        return dict.__iter__(self)

    def __getitem__(self, key: Any) -> Any:
        _record("ITER:_DictI.__getitem__")
        return dict.__getitem__(self, key)

    def __contains__(self, key: object) -> bool:
        _record("ITER:_DictI.__contains__")
        return dict.__contains__(self, key)

    def __len__(self) -> int:
        _record("ITER:_DictI.__len__")
        return dict.__len__(self)

    def get(self, key: Any, default: Any = None) -> Any:
        _record("ITER:_DictI.get")
        return dict.get(self, key, default)


class _SetI(set):
    def __iter__(self) -> Any:
        _record("ITER:_SetI.__iter__")
        return set.__iter__(self)

    def __len__(self) -> int:
        _record("ITER:_SetI.__len__")
        return set.__len__(self)


class _DequeI(collections.deque):
    def __iter__(self) -> Any:
        _record("ITER:_DequeI.__iter__")
        return collections.deque.__iter__(self)


class _Iterable:
    def __init__(self, items: list) -> None:
        self.items = items

    def __iter__(self) -> Any:
        _record("ITER:_Iterable.__iter__")
        return iter(self.items)


class _Indexed:
    def __init__(self, items: list) -> None:
        self.items = items

    def __getitem__(self, index: int) -> Any:
        _record("ITER:_Indexed.__getitem__")
        return self.items[index]


class _Collection(collections.abc.Collection):
    def __init__(self, items: list) -> None:
        self.items = items

    def __iter__(self) -> Any:
        _record("ITER:_Collection.__iter__")
        return iter(self.items)

    def __len__(self) -> int:
        _record("ITER:_Collection.__len__")
        return len(self.items)

    def __contains__(self, item: object) -> bool:
        _record("ITER:_Collection.__contains__")
        return item in self.items


class _Meta(type):
    def __getattr__(cls, name: str) -> Any:
        _record(f"ITER:_Meta.__getattr__({name})")
        raise AttributeError(name)


class _MetaObject(metaclass=_Meta):
    def __init__(self, s: Any) -> None:
        self.s = s


class _Text(str):
    pass


class _Number(int):
    pass


class _TextI(str):
    def __iter__(self) -> Any:
        _record("ITER:_TextI.__iter__")
        return str.__iter__(self)

    def __getitem__(self, index: Any) -> Any:
        _record("ITER:_TextI.__getitem__")
        return str.__getitem__(self, index)

    def __len__(self) -> int:
        _record("ITER:_TextI.__len__")
        return str.__len__(self)

    def encode(self, *args: Any, **kwargs: Any) -> bytes:
        _record("ITER:_TextI.encode")
        return str.encode(self, *args, **kwargs)

    def __str__(self) -> str:
        _record("REPR:_TextI.__str__")
        return str.__str__(self)

    def __hash__(self) -> int:
        _record("HASH:_TextI.__hash__")
        return str.__hash__(self)

    def __eq__(self, other: object) -> bool:
        _record("HASH:_TextI.__eq__")
        return str.__eq__(self, other)


class _NumberI(int):
    def __int__(self) -> int:
        _record("PROP:_NumberI.__int__")
        return int.__int__(self)

    def __index__(self) -> int:
        _record("PROP:_NumberI.__index__")
        return int.__index__(self)

    def __float__(self) -> float:
        _record("PROP:_NumberI.__float__")
        return int.__float__(self)

    def __hash__(self) -> int:
        _record("HASH:_NumberI.__hash__")
        return int.__hash__(self)

    def __eq__(self, other: object) -> bool:
        _record("HASH:_NumberI.__eq__")
        return int.__eq__(self, other)

    def __repr__(self) -> str:
        _record("REPR:_NumberI.__repr__")
        return int.__repr__(self)


class _FloatI(float):
    def __float__(self) -> float:
        _record("PROP:_FloatI.__float__")
        return float.__float__(self)

    def __repr__(self) -> str:
        _record("REPR:_FloatI.__repr__")
        return float.__repr__(self)


class _BytesI(bytes):
    def __iter__(self) -> Any:
        _record("ITER:_BytesI.__iter__")
        return bytes.__iter__(self)

    def decode(self, *args: Any, **kwargs: Any) -> str:
        _record("ITER:_BytesI.decode")
        return bytes.decode(self, *args, **kwargs)

    def __len__(self) -> int:
        _record("ITER:_BytesI.__len__")
        return bytes.__len__(self)


class _NetworkI(ipaddress.IPv4Network):
    def __iter__(self) -> Any:
        _record("ITER:_NetworkI.__iter__")
        return ipaddress.IPv4Network.__iter__(self)

    def __getitem__(self, index: Any) -> Any:
        _record("ITER:_NetworkI.__getitem__")
        return ipaddress.IPv4Network.__getitem__(self, index)


class _Flag(enum.Flag):
    A = 1
    B = 2


class _IntFlag(enum.IntFlag):
    A = 1


class _TextEnum(str, enum.Enum):
    A = "a"


@dataclasses.dataclass(frozen=True)
class _FrozenData:
    s: Any


_ENUMS = [0]


def _enum_name(prefix: str) -> str:
    _ENUMS[0] += 1
    return f"{prefix}{_ENUMS[0]}"


def _mixin_member(kind: str, inner: Any) -> Any:
    base = {
        "tuple": tuple,
        "list": list,
        "dict": dict,
        "frozenset": frozenset,
        "lsubi": _ListI,
        "tsubi": _TupleI,
        "dsubi": _DictI,
        "it": _Iterable,
        "gi": _Indexed,
    }[kind]
    held = {
        "tuple": lambda: (inner,),
        "list": lambda: [inner],
        "dict": lambda: {"k": inner},
        "frozenset": lambda: frozenset([inner]),
        "lsubi": lambda: [inner],
        "tsubi": lambda: (inner,),
        "dsubi": lambda: {"k": inner},
        "it": lambda: ([inner],),
        "gi": lambda: ([inner],),
    }[kind]()
    made: type[enum.Enum] = enum.Enum(_enum_name("E" + kind), {"A": held}, type=base)  # pyright: ignore[reportAssignmentType]
    return made["A"]


def _dataclass_member(inner: Any) -> Any:
    class _Member(_FrozenData, enum.Enum):
        A = (inner,)

    return _Member.A


def _plain_member(inner: Any) -> Any:
    return enum.Enum(_enum_name("EP"), {"A": [inner]}).A  # pyright: ignore[reportAttributeAccessIssue]


def _root_holding_itself(inner: Any) -> Any:
    root = _AnyRoot.model_construct(root=None)
    object.__getattribute__(root, "__dict__")["root"] = [root, inner]
    return root


def _raw_pydantic_data(inner: Any) -> Any:
    made = object.__new__(_PydanticData)
    object.__setattr__(made, "s", inner)
    return made


def _extras_dict_subclass(inner: Any) -> Any:
    holder = _Holder.model_construct(s=1)
    object.__setattr__(holder, "__pydantic_extra__", _DictI(z=inner))
    return holder


def _stored_dict_subclass(inner: Any) -> Any:
    holder = _Holder.model_construct(s=inner)
    object.__setattr__(holder, "__dict__", _DictI(s=inner))
    return holder


def _fields_set_subclass(inner: Any) -> Any:
    holder = _Holder.model_construct(s=inner)
    object.__setattr__(holder, "__pydantic_fields_set__", _SetI({"s"}))
    return holder


def _list_cycle(inner: Any) -> Any:
    made = [inner]
    made.append(made)
    return made


def _dict_cycle(inner: Any) -> Any:
    made = {"k": inner}
    made["self"] = made
    return made


def _deep(inner: Any) -> Any:
    value = inner
    for _ in range(300):
        value = [value]
    return value


def _text_with_attribute(inner: Any) -> Any:
    text = _Text("t")
    text.s = inner  # pyright: ignore[reportAttributeAccessIssue]
    return text


def _number_with_attribute(inner: Any) -> Any:
    number = _Number(1)
    number.s = inner  # pyright: ignore[reportAttributeAccessIssue]
    return number


def _enum_key(inner: Any) -> Any:
    made: type[enum.Enum] = enum.Enum(_enum_name("EK"), {"A": (inner,)}, type=tuple)  # pyright: ignore[reportAssignmentType]
    return {made["A"]: 1}


_WRAPS: dict[str, Any] = {
    "dict": lambda i: {"k": i},
    "list": lambda i: [i],
    "tuple": lambda i: (i,),
    "set": lambda i: {i},
    "frozenset": lambda i: frozenset([i]),
    "deque": lambda i: collections.deque([i]),
    "odict": lambda i: collections.OrderedDict(k=i),
    "ddict": lambda i: collections.defaultdict(int, k=i),
    "lsubi": lambda i: _ListI([i]),
    "tsubi": lambda i: _TupleI((i,)),
    "dsubi": lambda i: _DictI(k=i),
    "setsubi": lambda i: _SetI([i]),
    "dequei": lambda i: _DequeI([i]),
    "nt": lambda i: _Pair(i),
    "dc": lambda i: _Data(s=i),
    "dcga": lambda i: _DataWithGetattribute(s=i),
    "pdc": _raw_pydantic_data,
    "holder": lambda i: _Holder.model_construct(s=i),
    "holderi": lambda i: _InstrumentedHolder.model_construct(s=i),
    "allow_extra": lambda i: _OpenHolder.model_construct(z=i),
    "extra_dsub": _extras_dict_subclass,
    "dict_dsub": _stored_dict_subclass,
    "fields_set_i": _fields_set_subclass,
    "rm": lambda i: _AnyRoot.model_construct(root=i),
    "rm_self": _root_holding_itself,
    "enum_tuple": lambda i: _mixin_member("tuple", i),
    "enum_list": lambda i: _mixin_member("list", i),
    "enum_dict": lambda i: _mixin_member("dict", i),
    "enum_fset": lambda i: _mixin_member("frozenset", i),
    "enum_lsubi": lambda i: _mixin_member("lsubi", i),
    "enum_tsubi": lambda i: _mixin_member("tsubi", i),
    "enum_dsubi": lambda i: _mixin_member("dsubi", i),
    "enum_it": lambda i: _mixin_member("it", i),
    "enum_gi": lambda i: _mixin_member("gi", i),
    "enum_dc": _dataclass_member,
    "enum_plain": _plain_member,
    "enum_key": _enum_key,
    "dkey": lambda i: {i: 1},
    "dkey_t": lambda i: {(i,): 1},
    "values": lambda i: {"k": i}.values(),
    "keys": lambda i: {i: 1}.keys(),
    "it": lambda i: _Iterable([i]),
    "gi": lambda i: _Indexed([i]),
    "coll": lambda i: _Collection([i]),
    "gen": lambda i: (item for item in [i]),
    "opaque": lambda i: types.SimpleNamespace(s=i),
    "metaobj": lambda i: _MetaObject(i),
    "str_attr": _text_with_attribute,
    "int_attr": _number_with_attribute,
    "cyc_list": _list_cycle,
    "cyc_dict": _dict_cycle,
    "deep": _deep,
}
# Kinds whose content no validation reads at an Any position: the stated
# carve-out, where the tool receives the caller's object as given.
_OPAQUE = {"opaque", "metaobj", "str_attr", "int_attr", "enum_plain"}
_LEAVES: dict[str, Any] = {
    "bad": _unvalidated,
    "int": lambda: 1,
    "ipnet": lambda: ipaddress.IPv4Network("10.0.0.0/30"),
    "neti": lambda: _NetworkI("10.0.0.0/30"),
    "flag": lambda: _Flag.A | _Flag.B,
    "iflag": lambda: _IntFlag.A,
    "senum": lambda: _TextEnum.A,
    "array": lambda: array.array("i", [1]),
    "memview": lambda: memoryview(b"a"),
    "range": lambda: range(2),
    "stri": lambda: _TextI("s"),
    "inti": lambda: _NumberI(2),
    "floati": lambda: _FloatI(1.5),
    "bytesi": lambda: _BytesI(b"b"),
    "type": lambda: _Iterable,
    "dec": lambda: decimal.Decimal("1.5"),
}
_LEAF_DRAWS = ["bad"] * 6 + [name for name in _LEAVES if name != "bad"]
_INNER_LEAVES: dict[str, Any] = {
    "bad": _unvalidated,
    "good": lambda: _Sub(x=1),
    "gooddict": lambda: {"x": 1},
    "neti": lambda: _NetworkI("10.0.0.0/30"),
    "ipnet": lambda: ipaddress.IPv4Network("10.0.0.0/30"),
    "enum_dc_leaf": lambda: _dataclass_member(_unvalidated()),
    "metaleaf": lambda: _MetaObject(1),
}
_ARRAY_WRAPS = [
    "list",
    "tuple",
    "set",
    "frozenset",
    "deque",
    "lsubi",
    "tsubi",
    "setsubi",
    "dequei",
    "nt",
    "enum_tuple",
    "enum_list",
    "enum_fset",
    "enum_lsubi",
    "enum_tsubi",
    "enum_it",
    "enum_gi",
    "it",
    "gi",
    "coll",
    "gen",
    "keys",
    "values",
    "rm",
    "cyc_list",
]
_MAP_WRAPS = [
    "dict",
    "odict",
    "ddict",
    "dsubi",
    "enum_dict",
    "enum_dsubi",
    "dc",
    "dcga",
    "pdc",
    "holder",
    "allow_extra",
    "extra_dsub",
    "dict_dsub",
    "rm",
    "cyc_dict",
    "enum_key",
    "dkey",
]
_ANY_SCHEMAS = ("any", "lany", "dany")
_PROPERTY_SCHEMAS: dict[str, Any] = {
    "any": Any,
    "lany": List[Any],
    "dany": Dict[str, Any],
    "lsub": List[_Sub],
    "tsub": Tuple[_Sub, ...],
    "dsub": Dict[str, _Sub],
    "sub": _Sub,
    "ssub": Set[_Sub],
    "fsub": FrozenSet[_Sub],
    "qsub": Deque[_Sub],
    "seqsub": Sequence[_Sub],
    "osub": TypingOptional[List[_Sub]],
    "usub": Union[int, List[_Sub]],
    "dlsub": Dict[str, List[_Sub]],
    "tfix": Tuple[_Sub, int],
    "int": int,
    "str": str,
    "uis": Union[int, str],
}


def _wrapped(rng: random.Random, kind: str, inner: Any, kinds: list[str]) -> Any:
    kinds.append(kind)
    try:
        return _WRAPS[kind](inner)
    except TypeError:
        # An unhashable inner value cannot be a set member or a key.
        kinds[-1] = "list"
        return [inner]


def _sub_inner(rng: random.Random, depth: int, kinds: list[str]) -> Any:
    if depth <= 0:
        name = rng.choice(list(_INNER_LEAVES))
        kinds.append(name)
        return _INNER_LEAVES[name]()
    inner = _sub_inner(rng, depth - 1, kinds)
    return _wrapped(rng, rng.choice(list(_WRAPS)), inner, kinds)


def _shaped(rng: random.Random, schema: str, depth: int, kinds: list[str]) -> Any:
    """A value shaped for a typed position, around an unvalidated instance or a valid one."""
    inner = _sub_inner(rng, depth - 1 if depth else 0, kinds)
    if schema in ("sub", "int", "str", "uis"):
        if rng.random() < 0.5:
            kinds.append("enum_plain")
            return _plain_member(inner)
        return inner
    if schema == "dlsub":
        inner = _wrapped(rng, rng.choice(_ARRAY_WRAPS), inner, kinds)
    if schema in ("dsub", "dlsub"):
        return _wrapped(rng, rng.choice(_MAP_WRAPS), inner, kinds)
    return _wrapped(rng, rng.choice(_ARRAY_WRAPS), inner, kinds)


def _any_value(rng: random.Random, depth: int, kinds: list[str]) -> Any:
    if depth == 0:
        name = rng.choice(_LEAF_DRAWS)
        kinds.append(name)
        return _LEAVES[name]()
    inner = _any_value(rng, depth - 1, kinds)
    return _wrapped(rng, rng.choice(list(_WRAPS)), inner, kinds)


def _holds_unvalidated(value: Any, through_opaque: bool) -> bool:
    """Whether an unvalidated _Sub is reachable in value; an opaque object is entered only when through_opaque."""
    seen: set[int] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        kind = type(item)
        if kind is _Sub:
            stored = object.__getattribute__(item, "__dict__")
            if type(dict.get(stored, "x")) is not int:
                return True
            continue
        if issubclass(kind, BaseModel):
            stack.extend(dict.values(object.__getattribute__(item, "__dict__")))
            extras = object.__getattribute__(item, "__pydantic_extra__")
            if extras:
                stack.extend(dict.values(extras))
                stack.extend(dict.keys(extras))
            continue
        if issubclass(kind, enum.Enum):
            plain = not issubclass(
                kind, (tuple, list, dict, frozenset, set)
            ) and "__dataclass_fields__" not in dir(kind)
            if (
                plain
                and not through_opaque
                and kind not in (_Flag, _IntFlag, _TextEnum)
                and not issubclass(kind, (_Iterable, _Indexed))
            ):
                continue
            stack.append(object.__getattribute__(item, "_value_"))
            if issubclass(kind, dict):
                stack.extend(dict.keys(item))
                stack.extend(dict.values(item))
            elif issubclass(kind, tuple):
                stack.extend(tuple.__iter__(item))
            elif issubclass(kind, list):
                stack.extend(list.__iter__(item))
            elif issubclass(kind, frozenset):
                stack.extend(frozenset.__iter__(item))
            continue
        if issubclass(kind, dict):
            stack.extend(dict.keys(item))
            stack.extend(dict.values(item))
        elif issubclass(kind, list):
            stack.extend(list.__iter__(item))
        elif issubclass(kind, tuple):
            stack.extend(tuple.__iter__(item))
        elif issubclass(kind, set):
            stack.extend(set.__iter__(item))
        elif issubclass(kind, frozenset):
            stack.extend(frozenset.__iter__(item))
        elif issubclass(kind, collections.deque):
            stack.extend(collections.deque.__iter__(item))
        elif "__dataclass_fields__" in dir(kind):
            stack.extend(
                object.__getattribute__(item, field.name)
                for field in dataclasses.fields(kind)
            )
        elif issubclass(kind, (_Iterable, _Indexed, _Collection)):
            stack.append(object.__getattribute__(item, "items"))
        elif through_opaque and not issubclass(kind, type):
            try:
                stored = object.__getattribute__(item, "__dict__")
            except AttributeError:
                continue
            if type(stored) is dict:
                stack.extend(dict.values(stored))
    return False


_RECEIVED: dict[str, Any] = {}

# The cases each seed draws; Phase 5 runs the harness at a larger size.
_PROPERTY_CASES = 700
_PROPERTY_SEEDS = (20261002, 20261003, 20261004)
_PROPERTY_PATHS = ("validate", "exec", "exec_sm", "isolated")


def _property_tool(schema: type[BaseModel], name: str) -> AbstractTool:
    class _Received(AbstractTool):
        side_effect = SideEffect.READ_ONLY
        input_schema = schema
        output_schema = TextResult
        description = "Records what it receives."

        async def acall(
            self, tool_input: BaseModel, context: ToolCallContext
        ) -> TextResult:
            _RECEIVED[name] = tool_input
            return TextResult(result="ok")

    _Received.name = name
    return _Received()


async def _dispatch(
    path: str,
    schema: type[BaseModel],
    name: str,
    given: dict,
    executors: dict[str, ToolExecutor],
) -> tuple[Any, str]:
    """What the tool received on one path (None when refused) and a violation found, if any."""
    if path == "validate":
        return validate_tool_input(schema, given, tool_name=name), ""
    if path in ("exec", "exec_sm"):
        observation = await dispatch_one(executors[path], name, given)
        received = _RECEIVED.get(name)
        if received is None and "ToolInputValidationError" not in observation:
            return None, "a refusal that is not a typed input refusal"
        if received is None:
            raise ToolInputValidationError("refused", tool_name=name)
        return received, ""
    first = validate_tool_input(schema, given, tool_name=name)
    wire = json.loads(json.dumps(tool_input_wire(first, name), allow_nan=False))
    return validate_tool_input(schema, wire, tool_name=name), ""


@dataclasses.dataclass
class _PropertyRun:
    violations: list[str]
    carve_outs: collections.Counter
    accepted: int
    refused: int
    kinds: set[str]


_PROPERTY_RUNS: dict[tuple[int, str], _PropertyRun] = {}


def _property_run(seed: int, path: str) -> _PropertyRun:
    key = (seed, path)
    if key not in _PROPERTY_RUNS:
        _PROPERTY_RUNS[key] = asyncio.run(_run_property(seed, path))
    return _PROPERTY_RUNS[key]


async def _run_property(seed: int, path: str) -> _PropertyRun:
    rng = random.Random(seed)
    registry = ToolRegistry()
    schemas: dict[str, type[BaseModel]] = {}
    for name, annotation in _PROPERTY_SCHEMAS.items():
        model = type(f"In_{name}", (BaseModel,), {"__annotations__": {"f": annotation}})
        try:
            registry.register_tool(_property_tool(model, name))
        except ConfigurationError:
            # Sequence[...] is outside the grammar, refused at registration.
            continue
        schemas[name] = model
    executors = {
        "exec": ToolExecutor(registry),
        "exec_sm": ToolExecutor(
            registry, security_manager=SecurityManager(LocalWorkspace())
        ),
    }
    run = _PropertyRun([], collections.Counter(), 0, 0, set())
    names = sorted(schemas)
    for case in range(_PROPERTY_CASES):
        kinds: list[str] = []
        name = rng.choice(names)
        try:
            if name in _ANY_SCHEMAS:
                value = _any_value(rng, rng.randint(1, 6), kinds)
            else:
                value = _shaped(rng, name, rng.randint(0, 2), kinds)
        except RecursionError:
            continue
        run.kinds.update(kinds)
        label = f"seed {seed} case {case} schema {name} kinds {kinds}"
        _CALLS.clear()
        _RECEIVED.clear()
        received: Any = None
        problem = ""
        try:
            received, problem = await _dispatch(
                path, schemas[name], name, {"f": value}, executors
            )
        except ToolInputValidationError:
            run.refused += 1
        except Exception as exc:  # the property is that nothing untyped escapes
            problem = f"untyped {type(exc).__name__}"
        if problem:
            run.violations.append(f"{label}: {problem}")
        called = sorted({call for call in _CALLS if call.startswith(("ITER", "PROP"))})
        carved = name in _ANY_SCHEMAS and bool(_OPAQUE & set(kinds))
        if called and carved:
            run.carve_outs["a call beneath an opaque value at an Any position"] += 1
        elif called:
            run.violations.append(f"{label}: methods called {called[:4]}")
        if received is None:
            continue
        run.accepted += 1
        if _holds_unvalidated(received, through_opaque=False):
            run.violations.append(f"{label}: an unvalidated instance reached the tool")
        elif _holds_unvalidated(received, through_opaque=True):
            if carved:
                run.carve_outs["an opaque value passed through at an Any position"] += 1
            else:
                run.violations.append(
                    f"{label}: an unvalidated instance beneath an opaque value"
                )
    return run


@pytest.mark.parametrize("path", _PROPERTY_PATHS)
@pytest.mark.parametrize("seed", _PROPERTY_SEEDS)
def test_no_unvalidated_instance_reaches_a_tool_and_no_value_method_runs(seed, path):
    run = _property_run(seed, path)
    print(
        f"seed {seed} path {path}: {_PROPERTY_CASES} cases, accepted "
        f"{run.accepted}, refused {run.refused}, carve-outs {dict(run.carve_outs)}"
    )
    assert not run.violations, "\n".join(run.violations[:20])
    assert run.accepted > 0
    assert run.refused > _PROPERTY_CASES // 2
    reached: set[str] = set()
    for each in _PROPERTY_SEEDS:
        reached |= _property_run(each, path).kinds
    every = set(_WRAPS) | set(_LEAVES) | set(_INNER_LEAVES)
    assert reached == every, sorted(every - reached)


# Row 3: the action schema over each generated tool schema, in every
# provider dialect. Every keyword the action schema holds is one a dialect
# carries, leaves out, or is expected to refuse; a schema a dialect takes is
# sent in a form that still takes the clean action (on OpenAI strict once
# the nulls its required rule adds are written and removed again), and the
# grammar the HuggingFace route compiles from it accepts that action as text.

_EXPECTED_REFUSED = {
    OPENAI_STRICT: frozenset({"oneOf", "prefixItems"}),
    ANTHROPIC: frozenset({"oneOf", "prefixItems"}),
    GEMINI: frozenset({"oneOf", "prefixItems", "const"}),
    GRAMMAR: frozenset(),
}
_STRUCTURAL_REFUSALS = (
    "an open object",
    "a schema with no type",
    "a recursive schema",
    "a field that admits null and has a default other than null",
)
_SUBSCHEMA_KEYS = {"properties", "$defs"}
_SUBSCHEMA_LISTS = {"anyOf", "oneOf", "prefixItems"}
_SUBSCHEMA_ONE = {"items", "additionalProperties", "propertyNames", "contentSchema"}


def _keywords(node: Any, into: set[str]) -> None:
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        into.add(key)
        if key in _SUBSCHEMA_KEYS:
            for sub in value.values():
                _keywords(sub, into)
        elif key in _SUBSCHEMA_LISTS:
            for sub in value:
                _keywords(sub, into)
        elif key in _SUBSCHEMA_ONE:
            _keywords(value, into)


def _with_added_nulls(value: Any, node: Any, prepared: Any, nulls: Any) -> None:
    """Write null for each key strict mode made required, as a strict-mode model does."""
    node = nulls.resolved(node)
    if not isinstance(node, dict):
        return
    members = node.get("anyOf")
    if isinstance(members, list):
        for member in members:
            if nulls.fits(value, member, 0) or (
                isinstance(value, dict) and _fits_after_nulls(value, member, nulls)
            ):
                _with_added_nulls(value, member, prepared, nulls)
                return
        return
    if isinstance(value, dict):
        properties = node.get("properties", {})
        for key in prepared._added_nulls.get(id(node), ()):
            value.setdefault(key, None)
        for key, item in value.items():
            if key in properties:
                _with_added_nulls(item, properties[key], prepared, nulls)
    elif isinstance(value, list) and "items" in node:
        for item in value:
            _with_added_nulls(item, node["items"], prepared, nulls)


def _fits_after_nulls(value: dict, member: Any, nulls: Any) -> bool:
    member = nulls.resolved(member)
    if not isinstance(member, dict) or member.get("type") != "object":
        return False
    properties = member.get("properties", {})
    return all(key in properties for key in value)


def _tokenizer_compiler() -> Any:
    xgrammar = pytest.importorskip("xgrammar")
    vocab = [chr(code) for code in range(32, 127)] + ["<eos>"]
    info = xgrammar.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    return xgrammar, xgrammar.GrammarCompiler(info)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_dialect_classifies_the_action_schema_and_takes_the_clean_action(seed):
    xgrammar, compiler = _tokenizer_compiler()
    problems: list[str] = []
    taken = dict.fromkeys(_EXPECTED_REFUSED, 0)
    for grammar, spec, schema in _cases(seed):
        action_schema = action_json_schema({"probe": schema}, max_actions=None)
        seen: set[str] = set()
        _keywords(action_schema, seen)
        clean = _written(grammar.value(spec, [], ()))
        tool_input = json.loads(
            json.dumps(
                input_wire_dump(validate_tool_input(schema, clean, tool_name="probe")),
                default=to_jsonable_python,
            )
        )
        action = {
            "thought": "t",
            "action": {"tool_name": "probe", "tool_input": tool_input},
        }
        for dialect, refused_keywords in _EXPECTED_REFUSED.items():
            known = _CARRIED[dialect] | _ANNOTATIONS | _VALUE_CONSTRAINTS
            stray = seen - known - refused_keywords
            if stray:
                problems.append(f"{dialect}: unclassified {sorted(stray)} in {schema}")
            reason = schema_refusal(action_schema, dialect)
            if reason is not None:
                if not any(
                    f"the keyword {keyword!r}" in reason for keyword in refused_keywords
                ) and not any(phrase in reason for phrase in _STRUCTURAL_REFUSALS):
                    problems.append(f"{dialect}: unexpected refusal {reason}")
                continue
            taken[dialect] += 1
            prepared = prepared_schema(action_schema, dialect)
            sent = copy.deepcopy(action)
            if dialect == OPENAI_STRICT:
                nulls = _Nulls(prepared)
                _with_added_nulls(sent, prepared.schema, prepared, nulls)
                text, _ = without_added_nulls(json.dumps(sent), prepared)
                if json.loads(text) != action:
                    problems.append(f"{dialect}: nulls do not round-trip for {schema}")
            validator = jsonschema.Draft202012Validator(prepared.schema)
            if not validator.is_valid(sent):
                problems.append(
                    f"{dialect}: sent schema refuses the action of {schema}"
                )
            if dialect == GRAMMAR:
                compiled = compiler.compile_json_schema(
                    json.dumps(prepared.schema), any_whitespace=False
                )
                matcher = xgrammar.GrammarMatcher(
                    compiled, terminate_without_stop_token=True
                )
                if not (
                    matcher.accept_string(json.dumps(action))
                    and matcher.is_terminated()
                ):
                    problems.append(f"grammar refuses the action text of {schema}")
    assert not problems, "\n".join(problems[:20])
    for dialect, count in taken.items():
        assert count > SCHEMAS // 10, (dialect, count)


# Row 4: a live Ollama server constrains a reply to the action schema, and
# the tool input it writes is accepted by the one validation.

_OLLAMA_HOST = "http://localhost:11434"
_OLLAMA_TAG = "qwen2.5:14b"


def _ollama_serves(tag: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{_OLLAMA_HOST}/api/tags", timeout=1) as reply:
            return tag in [m["name"] for m in json.loads(reply.read())["models"]]
    except Exception:  # noqa: BLE001 - no server on this host is a skip
        return False


class _Calculation(BaseModel):
    expression: str = Field(description="An arithmetic expression.")


@pytest.fixture
def live_ollama() -> None:
    """Skip the test unless the Ollama server serves the model; probed when the test runs, never at collection."""
    if not _ollama_serves(_OLLAMA_TAG):
        pytest.skip(f"no Ollama server serves {_OLLAMA_TAG}")


def test_a_live_ollama_reply_under_the_action_schema_is_accepted(live_ollama):
    from fairlib.core.chat_model import ChatModel
    from fairlib.core.message import Message
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    model = ChatModel(
        OllamaAdapter(model_name=_OLLAMA_TAG, host=_OLLAMA_HOST), timeout=300
    )
    schema = action_json_schema({"calculator": _Calculation}, max_actions=None)
    reply = asyncio.run(
        model.ainvoke(
            [
                Message.system(
                    "You choose one action. The calculator evaluates "
                    "an arithmetic expression; use it for any arithmetic before "
                    "you answer."
                ),
                Message.user("What is 17 * 3?"),
            ],
            response_schema=schema,
            temperature=0,
            max_tokens=200,
        )
    )
    action = json.loads(reply.text)
    assert jsonschema.Draft202012Validator(schema).is_valid(action)
    chosen = action["action"]
    assert chosen["tool_name"] == "calculator"
    validate_tool_input(_Calculation, chosen["tool_input"], tool_name="calculator")


# Row 6: each planner's strict text path, followed by the executor's one
# validation, accepts and refuses exactly the actions a standard validator
# reading action_json_schema accepts and refuses: a generated clean action
# and mutations of it (no tool_input, a null one, a JSON-encoded string, an
# undeclared key in the input, at the top or in the action, a string final
# answer, an unknown tool, a thought that is not a string).


def _row6_mutations(tool_input: Any) -> list[tuple[str, dict]]:
    def action(**fields: Any) -> dict:
        return {"tool_name": "probe", "tool_input": tool_input, **fields}

    without_input = {"tool_name": "probe"}
    return [
        ("clean", {"thought": "t", "action": action()}),
        ("no_tool_input", {"thought": "t", "action": without_input}),
        ("null_tool_input", {"thought": "t", "action": action(tool_input=None)}),
        (
            "encoded_input",
            {"thought": "t", "action": action(tool_input=json.dumps(tool_input))},
        ),
        (
            "undeclared_input_key",
            {"thought": "t", "action": action(tool_input={**tool_input, "zz_x": 1})},
        ),
        ("undeclared_action_key", {"thought": "t", "action": action(extra=1)}),
        ("undeclared_top_key", {"thought": "t", "action": action(), "extra": 1}),
        ("thought_not_text", {"thought": 5, "action": action()}),
        (
            "unknown_tool",
            {"thought": "t", "action": action(tool_name="unknown")},
        ),
        (
            "string_final_answer",
            {
                "thought": "t",
                "action": {"tool_name": "final_answer", "tool_input": "done"},
            },
        ),
        (
            "final_answer",
            {
                "thought": "t",
                "action": {"tool_name": "final_answer", "tool_input": {"text": "x"}},
            },
        ),
    ]


def _batch_form(single: dict) -> dict:
    batch = {key: value for key, value in single.items() if key != "action"}
    if "action" in single:
        batch["actions"] = [single["action"]]
    return batch


def _strict_text(kind: str, single: dict) -> str:
    """The text a planner's strict path reads for an action; the JSON form where key-value cannot say it."""
    if kind == "json_action_batch":
        return json.dumps(_batch_form(single))
    action = single.get("action")
    if (
        kind == "key_value"
        and set(single) == {"thought", "action"}
        and isinstance(single["thought"], str)
        and "\n" not in single["thought"]
        and isinstance(action, dict)
        and set(action) == {"tool_name", "tool_input"}
    ):
        return (
            f"Thought: {single['thought']}\nAction:\ntool_name: "
            f"{action['tool_name']}\ntool_input: {json.dumps(action['tool_input'])}"
        )
    return json.dumps(single)


def _planner_and_executor_accept(planner: Any, schema: Any, text: str) -> bool:
    from fairlib.core.errors import PlannerParseError
    from fairlib.core.message import FinalAnswer

    try:
        step = planner._parse_response(text)
    except PlannerParseError:
        return False
    if isinstance(step, FinalAnswer):
        return True
    for action in step.actions:
        if action.tool_name != "probe":
            return False
        try:
            validate_tool_input(schema, action.tool_input, tool_name="probe")
        except ToolInputValidationError:
            return False
    return True


@pytest.mark.parametrize("seed", SEEDS)
def test_each_planners_strict_path_agrees_with_the_action_schema(seed):
    from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat

    problems: list[str] = []
    checked = 0
    for grammar, spec, schema in _cases(seed):
        registry = ToolRegistry()
        registry.register_tool(_Probe(schema))
        llm = ChatModel(ScriptedAdapter([]))
        planners = {
            "key_value": ReActPlanner(
                llm=llm, tool_registry=registry, reply_format=ReplyFormat.KEY_VALUE
            ),
            "json_action": ReActPlanner(llm=llm, tool_registry=registry),
            "json_action_batch": ReActPlanner(
                llm=llm, tool_registry=registry, max_actions_per_turn=4
            ),
        }
        validators = {
            False: jsonschema.Draft202012Validator(
                action_json_schema({"probe": schema}, max_actions=None)
            ),
            True: jsonschema.Draft202012Validator(
                action_json_schema({"probe": schema}, max_actions=4)
            ),
        }
        clean = _written(grammar.value(spec, [], ()))
        tool_input = json.loads(
            json.dumps(
                input_wire_dump(validate_tool_input(schema, clean, tool_name="probe")),
                default=to_jsonable_python,
            )
        )
        for label, single in _row6_mutations(tool_input):
            for kind, planner in planners.items():
                batch = kind == "json_action_batch"
                expected = validators[batch].is_valid(
                    _batch_form(single) if batch else single
                )
                got = _planner_and_executor_accept(
                    planner, schema, _strict_text(kind, single)
                )
                checked += 1
                if got != expected:
                    problems.append(
                        f"{kind} {label}: planner and executor "
                        f"{'accept' if got else 'refuse'}, the action schema "
                        f"{'accepts' if expected else 'refuses'} for {schema}"
                    )
    assert not problems, "\n".join(problems[:20])
    assert checked == SCHEMAS * 11 * 3
