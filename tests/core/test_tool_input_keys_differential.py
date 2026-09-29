"""The undeclared-key check against pydantic itself, over generated schemas.

Each schema is drawn from a grammar of the shapes a tool input takes, the
shapes fairlib.core.tool_input_schema accepts (models with aliases, extra
config, typed extra keys and after-validators, nested, optional and union
fields in either union mode, discriminated unions with one or several tag
values, lists, fixed and variadic tuples, deques, sets of frozen models,
maps keyed by text, text enums and literals, integers, integer enums and
literals, or any key, root models of a list or a map, TypedDicts, stdlib
and pydantic dataclasses, one config-less class under two fields, JSON
text fields, Any, a recursive model, and leaves with validators, dates and
paths), and each clean input is built from that grammar, not from the JSON
Schema under test. For every schema and input:

1. the clean input is accepted by the executor;
2. one key injected into a dict at a random depth is refused, naming its
   dotted path, when that level is closed, and accepted when it is a map or
   declares extra="allow";
2b. an object given where a field takes a scalar has its key refused,
   naming its dotted path;
3. the executor refuses the injected key exactly when the schema's
   extra="forbid" twin (every level that does not allow other keys forbids
   them) raises for it;
4. a standard JSON Schema validator reading the published schema accepts
   the clean input, rejects the injected key at a closed level and accepts
   it at a map or an open level (a key inside JSON text is left out: the
   text's content schema is an annotation to a validator);
5. the clean input, validated and dumped under its wire keys
   (input_wire_dump), is accepted by the executor again and validates to
   the same value.

The core kinds and map key kinds the corpus reaches are the grammar check's
accepted sets exactly, so a kind the check accepts has an axis here.

What the check refuses on purpose and the twin would take (overlapping
union members, integer keys not in plain form) is left out of the grammar
and pinned by rows of its own; shapes refused at registration are pinned in
tests/core/test_tool_input_schema.py.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import enum
import json
import pathlib
import random
from typing import (
    Annotated,
    Any,
    Deque,
    Dict,
    FrozenSet,
    List,
    Literal,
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
from typing_extensions import NotRequired, TypedDict

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.core.tool_input_schema import (
    _ACCEPTED_NODE_KINDS,
    _KEY_KINDS,
    _grammar_nodes,
    input_json_schema,
    input_wire_dump,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry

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
    """Draws specs, builds their pydantic types (and forbid twins), and builds clean values."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.counter = 0
        self.built: dict[tuple[int, bool, str], tuple[_Spec, Any]] = {}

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
                and previous.extra == "inherit"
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
        extra = rng.choice(["ignore", "ignore", "forbid", "allow"])
        extras = None
        if extra == "allow" and depth < MAX_DEPTH - 1 and rng.random() < 0.4:
            extras = self.model(depth + 1, rng.randint(1, 2))
            extras.extra = "ignore"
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
                extra=rng.choice(["ignore", "allow", "inherit"]),
            )
        if kind == "dataclass":
            return _Spec(
                "dataclass",
                fields=self.fields(depth, rng.randint(1, 3), aliases=False),
                extra=rng.choice(["ignore", "inherit"]),
            )
        if kind == "pdataclass":
            return _Spec(
                "pdataclass",
                fields=self.fields(depth, rng.randint(1, 3)),
                extra=rng.choice(["ignore", "forbid", "allow"]),
            )
        if kind == "json":
            return _Spec("json", inner=self.model(depth, rng.randint(1, 2)))
        if kind == "any":
            return _Spec("any")
        return _Spec("recursive")

    # Types.

    def key_type(self, spec: _Spec) -> Any:
        """The key type of a map spec, built once so a schema and its twin share it."""
        if spec.key_type is None:
            if spec.keys in ("str", "int"):
                spec.key_type = str if spec.keys == "str" else int
            elif spec.keys == "any":
                spec.key_type = Any
            elif spec.keys == "str_enum":
                spec.key_type = enum.Enum(  # type: ignore[misc]
                    self.fresh("SE"),
                    [(value, value) for value in spec.domain],
                    type=str,
                )
            elif spec.keys == "int_enum":
                spec.key_type = enum.IntEnum(  # type: ignore[misc]
                    self.fresh("IE"), [(f"K{value}", value) for value in spec.domain]
                )
            else:
                spec.key_type = Literal.__getitem__(tuple(spec.domain))  # type: ignore[attr-defined]
        return spec.key_type

    def build(self, spec: _Spec, twin: bool, parent: str = "ignore") -> Any:
        kind = spec.kind
        if kind == "scalar":
            return _SCALARS[spec.scalar][0]
        if kind == "any":
            return Any
        if kind in ("list", "dict_str", "dict_int"):
            inner = self.build(spec.inner, twin, parent)  # type: ignore[arg-type]
            if kind == "list":
                built: Any = List[inner]  # type: ignore[valid-type]
            else:
                built = Dict[self.key_type(spec), inner]  # type: ignore[misc]
            return Annotated[built, AfterValidator(_same)] if spec.after else built
        if kind == "tuple":
            parts = tuple(self.build(item, twin, parent) for item in spec.items)
            return Tuple[parts]  # type: ignore[valid-type]
        if kind == "tuple_var":
            return Tuple[self.build(spec.inner, twin, parent), ...]  # type: ignore[arg-type,misc]
        if kind == "deque":
            return Deque[self.build(spec.inner, twin, parent)]  # type: ignore[arg-type,misc]
        if kind == "set":
            member = self.build(spec.inner, twin, parent)  # type: ignore[arg-type]
            return Set[member] if self.rng.random() < 0.5 else FrozenSet[member]  # type: ignore[valid-type]
        if kind == "optional":
            return TypingOptional[self.build(spec.inner, twin, parent)]  # type: ignore[arg-type,misc]
        if kind in ("root_list", "root_dict"):
            # A root model validates its root under its own (default) config.
            inner = self.build(spec.inner, twin, "ignore")  # type: ignore[arg-type]
            shape = List[inner] if kind == "root_list" else Dict[str, inner]  # type: ignore[valid-type]
            return type(self.fresh("Root"), (RootModel[shape],), {})  # type: ignore[valid-type]
        if kind in ("union", "tagged"):
            members = Union[
                tuple(self.build(item, twin, parent) for item in spec.items)
            ]  # type: ignore[valid-type]
            if spec.mode == "left_to_right":
                return Annotated[members, Field(union_mode="left_to_right")]
            return members
        if kind == "discriminated":
            members = tuple(self.build(item, twin, parent) for item in spec.items)
            return Annotated[Union[members], Field(discriminator="tag")]  # type: ignore[valid-type]
        if kind == "json":
            return Json[self.build(spec.inner, twin, parent)]  # type: ignore[arg-type,misc]
        if kind == "recursive":
            return _RecursiveTwin if twin else _Recursive
        if kind == "frozen":
            return create_model(
                self.fresh("Frozen"),
                __config__=ConfigDict(
                    frozen=True, extra="forbid" if twin else "ignore"
                ),
                **{f.name: (int, ...) for f in spec.fields},
            )
        # A spec reused under two fields builds one class; the memo holds
        # the spec too, so its id is never reused.
        memo = (id(spec), twin, parent)
        if memo not in self.built:
            self.built[memo] = (spec, self.build_class(spec, twin, parent))
        return self.built[memo][1]

    def _extra(self, spec: _Spec, twin: bool, parent: str) -> TypingOptional[str]:
        """The extra config a class declares: the twin's mirrors the effective one."""
        if twin:
            return "allow" if _effective(spec, parent) == "allow" else "forbid"
        return None if spec.extra == "inherit" else spec.extra

    def build_class(self, spec: _Spec, twin: bool, parent: str) -> Any:
        extra = self._extra(spec, twin, parent)
        own = _effective(spec, parent)
        if spec.kind == "model":
            annotations: dict[str, Any] = {}
            namespace: dict[str, Any] = {}
            for field in spec.fields:
                built = self.build(field.spec, twin, own)
                # A field that may be left out defaults to None, so it takes
                # None too, and a wire dump of the value validates again.
                annotations[field.name] = (
                    built if field.required else TypingOptional[built]
                )
                namespace[field.name] = Field(
                    ... if field.required else None, alias=field.alias
                )
            if spec.tags:
                annotations["tag"] = Literal.__getitem__(tuple(spec.tags))  # type: ignore[attr-defined]
            if spec.extras is not None:
                annotations["__pydantic_extra__"] = Dict[
                    str, self.build(spec.extras, twin, "ignore")
                ]
            if spec.after:
                namespace["after_check"] = model_validator(mode="after")(_same_model)
            namespace["__annotations__"] = annotations
            namespace["model_config"] = ConfigDict(extra=extra)  # type: ignore[typeddict-item]
            return type(self.fresh("M"), (BaseModel,), namespace)
        if spec.kind == "typeddict":
            typed_fields = {}
            for field in spec.fields:
                annotation = self.build(field.spec, twin, own)
                typed_fields[field.name] = (
                    annotation if field.required else NotRequired[annotation]
                )
            typed = TypedDict(self.fresh("TD"), typed_fields)  # type: ignore[misc]
            if extra is not None:
                typed.__pydantic_config__ = ConfigDict(extra=extra)  # type: ignore[attr-defined]
            return typed
        ordered = sorted(spec.fields, key=lambda f: not f.required)
        if spec.kind == "dataclass":
            made = dataclasses.make_dataclass(
                self.fresh("DC"),
                [
                    (f.name, self.build(f.spec, twin, own))
                    if f.required
                    else (
                        f.name,
                        TypingOptional[self.build(f.spec, twin, own)],
                        dataclasses.field(default=None),
                    )
                    for f in ordered
                ],
            )
            if extra is not None:
                made.__pydantic_config__ = ConfigDict(extra=extra)  # type: ignore[attr-defined]
            return made
        made = dataclasses.make_dataclass(
            self.fresh("PD"),
            [
                (
                    f.name,
                    self.build(f.spec, twin, own)
                    if f.required
                    else TypingOptional[self.build(f.spec, twin, own)],
                    Field(... if f.required else None, alias=f.alias),
                )
                for f in ordered
            ],
        )
        return pydantic_dataclass(made, config=ConfigDict(extra=extra))  # type: ignore[arg-type]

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
                self.value(spec.inner, slots, path + (str(index),), parent, in_json)  # type: ignore[arg-type]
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
                    for f in spec.inner.fields  # type: ignore[union-attr]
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
                given[text] = self.value(
                    spec.inner, slots, path + (text,), parent, in_json
                )  # type: ignore[arg-type]
            level = "map" if keys in ("str", "any") else "keyed_map"
            slots.append((given, level, path, spec.inner, in_json))
            return given
        if kind == "optional":
            if rng.random() < 0.3:
                return None
            return self.value(spec.inner, slots, path, parent, in_json)  # type: ignore[arg-type]
        if kind in ("union", "tagged", "discriminated"):
            return self.value(rng.choice(spec.items), slots, path, parent, in_json)
        if kind == "json":
            return _JsonText(self.value(spec.inner, slots, path, parent, True))  # type: ignore[arg-type]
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


class _RecursiveTwin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    child: TypingOptional["_RecursiveTwin"] = None


class _Probe(AbstractTool):
    name = "probe"
    description = "Takes a generated input."
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, schema: type[BaseModel]) -> None:
        self.input_schema = schema

    async def acall(self, tool_input: BaseModel) -> TextResult:
        return TextResult(result="ok")


def _normalize(executor: ToolExecutor, schema: type[BaseModel], value: Any) -> Any:
    return executor._normalize_input(_Probe(schema), value)


def _twin_refuses(twin: type[BaseModel], value: Any, key: str) -> bool:
    """Whether the forbid twin raises for the injected key (an extra key it forbids)."""
    try:
        twin.model_validate(value)
    except ValidationError as exc:
        return any(
            error["type"] in ("extra_forbidden", "unexpected_keyword_argument")
            and error["loc"]
            and error["loc"][-1] == key
            for error in exc.errors()
        )
    return False


def _cases(seed: int):
    rng = random.Random(seed)
    grammar = _Grammar(rng)
    for _ in range(SCHEMAS):
        spec = grammar.model(0, rng.randint(1, 4))
        schema = grammar.build(spec, twin=False)
        twin = grammar.build(spec, twin=True)
        yield grammar, spec, schema, twin


def _check_input(
    executor: ToolExecutor,
    grammar: _Grammar,
    spec: _Spec,
    schema: Any,
    twin: Any,
    validator: Any,
    disagreements: list[str],
) -> tuple[int, int]:
    """Run every oracle on one clean input; the (injected, refused) counts."""
    rng = grammar.rng
    slots: list = []
    clean = grammar.value(spec, slots, ())
    written = _written(clean)
    # Oracle 1: a clean input is accepted.
    try:
        _normalize(executor, schema, written)
    except ToolInputValidationError as exc:
        disagreements.append(f"clean input refused for {schema}: {exc}")
        return 0, 0
    # Oracle 4: a standard validator takes the clean input.
    if not validator.is_valid(_json_data(written)):
        disagreements.append(f"jsonschema refuses the clean input of {schema}")
    # Oracle 5: the validated value round-trips under its wire keys.
    validated = schema.model_validate(written)
    try:
        again = _normalize(executor, schema, input_wire_dump(validated))
    except ToolInputValidationError as exc:
        disagreements.append(f"wire dump refused for {schema}: {exc}")
    else:
        if again != validated:
            disagreements.append(f"wire dump changed the value of {schema}")
    reachable = _reachable(clean)
    for slot in slots:
        assert id(slot[0]) in reachable, f"slot {slot[2]} is not in the input"
    # Oracle 2b: an object where a field takes a scalar.
    scalars = [slot for slot in slots if slot[1] == "scalar"]
    if scalars:
        holder, _, path, field, _ = rng.choice(scalars)
        kept = holder[field]
        key = grammar.fresh("zz_")
        holder[field] = {key: 1}
        dotted = ".".join(path + (key,))
        try:
            _normalize(executor, schema, _written(clean))
            disagreements.append(f"object at scalar {dotted} accepted for {schema}")
        except ToolInputValidationError as exc:
            if repr(dotted) not in str(exc):
                disagreements.append(f"refusal does not name {dotted!r}: {exc}")
        holder[field] = kept
    # Oracles 2, 3 and 4: one injected key.
    usable = [slot for slot in slots if slot[1] in ("closed", "open", "map", "extras")]
    if not usable:
        return 0, 0
    target, level, path, value_spec, in_json = rng.choice(usable)
    key = grammar.fresh("zz_")
    if level in ("map", "extras"):
        target[key] = grammar.value(value_spec, [], path + (key,), "ignore")
    else:
        target[key] = 1
    written = _written(clean)
    dotted = ".".join(path + (key,))
    try:
        _normalize(executor, schema, written)
        refused = False
    except ToolInputValidationError as exc:
        refused = key in str(exc)
        if not refused:
            disagreements.append(f"refused for another reason at {dotted}: {exc}")
            return 1, 0
        if level == "closed" and repr(dotted) not in str(exc):
            disagreements.append(f"refusal does not name {dotted!r}: {exc}")
    closed = level == "closed"
    if refused != closed:
        disagreements.append(
            f"{'refused' if refused else 'accepted'} {dotted} at a "
            f"{level} level of {schema}"
        )
    if refused != _twin_refuses(twin, written, key):
        disagreements.append(
            f"twin disagrees on {dotted} ({'refused' if refused else 'accepted'} "
            f"by the executor) for {schema}"
        )
    if not in_json and validator.is_valid(_json_data(written)) == closed:
        disagreements.append(
            f"jsonschema {'accepts' if closed else 'refuses'} {dotted} at a "
            f"{level} level of {schema}"
        )
    return 1, int(refused)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_key_check_agrees_with_pydantic_on_generated_schemas(seed):
    executor = ToolExecutor(ToolRegistry())
    disagreements: list[str] = []
    injected_total = refused_total = 0
    kinds: set[str] = set()
    key_kinds: set[str] = set()
    for grammar, spec, schema, twin in _cases(seed):
        met, keys = _grammar_nodes(schema)
        kinds |= met
        key_kinds |= keys
        validator = jsonschema.Draft202012Validator(input_json_schema(schema))
        for _ in range(INPUTS_PER_SCHEMA):
            injected, refused = _check_input(
                executor, grammar, spec, schema, twin, validator, disagreements
            )
            injected_total += injected
            refused_total += refused
    assert not disagreements, "\n".join(disagreements[:20])
    # The grammar reaches both kinds of level, and every kind the check accepts.
    assert refused_total > SCHEMAS
    assert injected_total - refused_total > SCHEMAS // 4
    assert kinds == _ACCEPTED_NODE_KINDS
    assert key_kinds == _KEY_KINDS


@pytest.mark.parametrize(
    ("given", "refused"),
    [
        ({"x": 1, "y": 2}, "x.y"),
        ({"x": 1}, None),
    ],
)
def test_overlapping_union_members_refuse_a_key_only_one_takes(given, refused):
    """Both members could be the value, so a key only one declares is refused (the twin would read it)."""

    class _NarrowOp(BaseModel):
        x: int

    class _WideOp(BaseModel):
        x: int
        y: int = 0

    class _Overlap(BaseModel):
        op: Union[_NarrowOp, _WideOp]

    executor = ToolExecutor(ToolRegistry())
    value = {"op": given}
    if refused is None:
        _normalize(executor, _Overlap, value)
        return
    with pytest.raises(ToolInputValidationError, match="'op.y'"):
        _normalize(executor, _Overlap, value)
