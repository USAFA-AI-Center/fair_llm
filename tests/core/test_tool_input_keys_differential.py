"""The undeclared-key check against pydantic itself, over generated schemas.

Each schema is drawn from a grammar of the shapes a tool input takes
(models with aliases and extra config, nested, optional and union fields,
discriminated unions, lists, fixed and variadic tuples, deques, sets of
frozen models, maps keyed by text or integers, TypedDicts, stdlib and
pydantic dataclasses, JSON text fields, a recursive model), and each clean
input is built from that grammar, not from the JSON Schema under test. For
every schema and input:

1. the clean input is accepted by the executor;
2. one key injected into a dict at a random depth is refused, naming its
   dotted path, when that level is closed, and accepted when it is a map or
   declares extra="allow";
3. the executor refuses the injected key exactly when the schema's
   extra="forbid" twin (every level that does not allow other keys forbids
   them) raises for it.

What the check refuses on purpose and the twin would take (a field's name
under populate_by_name, a second AliasChoices spelling, overlapping union
members, integer keys not in plain form) is left out of the grammar and
pinned by rows of its own.
"""

from __future__ import annotations

import collections
import dataclasses
import json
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

import pytest
from pydantic import BaseModel, ConfigDict, Field, Json, ValidationError, create_model
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing_extensions import NotRequired, TypedDict

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry

SEED = 20260929
SCHEMAS = 400
INPUTS_PER_SCHEMA = 8
MAX_DEPTH = 4

_SCALARS: tuple[tuple[type, Any], ...] = (
    (int, lambda rng: rng.randint(-5, 50)),
    (str, lambda rng: rng.choice(["a", "b c", "x-y", ""])),
    (bool, lambda rng: rng.random() < 0.5),
    (float, lambda rng: rng.choice([0.5, 2.0, -1.25])),
)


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
    populate: bool = False
    scalar: int = 0
    tag: str = ""


class _Grammar:
    """Draws specs, builds their pydantic types (and forbid twins), and builds clean values."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.counter = 0

    def fresh(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    # Specs.

    def fields(self, depth: int, count: int, aliases: bool = True) -> list[_Field]:
        drawn = []
        for _ in range(count):
            name = self.fresh("f")
            alias = self.fresh("a") if aliases and self.rng.random() < 0.3 else None
            drawn.append(
                _Field(name, alias, self.spec(depth + 1), self.rng.random() < 0.7)
            )
        return drawn

    def model(self, depth: int, count: int) -> _Spec:
        fields = self.fields(depth, count)
        return _Spec(
            "model",
            fields=fields,
            extra=self.rng.choice(["ignore", "ignore", "forbid", "allow"]),
            populate=any(f.alias for f in fields) and self.rng.random() < 0.3,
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
            ],
            weights=[22, 16, 6, 4, 3, 3, 3, 5, 4, 5, 4, 3, 3, 5, 4, 4, 4, 2],
        )[0]
        if kind == "scalar":
            return _Spec("scalar", scalar=rng.randrange(len(_SCALARS)))
        if kind == "model":
            return self.model(depth, rng.randint(1, 3))
        if kind in ("list", "tuple_var", "deque", "dict_str", "dict_int", "optional"):
            return _Spec(kind, inner=self.spec(depth + 1))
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
            return _Spec("union", items=members)
        if kind in ("tagged", "discriminated"):
            members = []
            for index in range(2):
                member = self.model(depth, rng.randint(1, 2))
                member.tag = f"t{index}"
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
        return _Spec("recursive")

    # Types.

    def build(self, spec: _Spec, twin: bool, parent: str = "ignore") -> Any:
        kind = spec.kind
        if kind == "scalar":
            return _SCALARS[spec.scalar][0]
        if kind == "list":
            return List[self.build(spec.inner, twin, parent)]  # type: ignore[arg-type,index,misc]
        if kind == "tuple":
            parts = tuple(self.build(item, twin, parent) for item in spec.items)
            return Tuple[parts]  # type: ignore[valid-type]
        if kind == "tuple_var":
            return Tuple[self.build(spec.inner, twin, parent), ...]  # type: ignore[arg-type,misc]
        if kind == "deque":
            return Deque[self.build(spec.inner, twin, parent)]  # type: ignore[arg-type,misc]
        if kind == "set":
            member = self.build(spec.inner, twin, parent)
            return Set[member] if self.rng.random() < 0.5 else FrozenSet[member]  # type: ignore[valid-type]
        if kind == "dict_str":
            return Dict[str, self.build(spec.inner, twin, parent)]  # type: ignore[misc]
        if kind == "dict_int":
            return Dict[int, self.build(spec.inner, twin, parent)]  # type: ignore[misc]
        if kind == "optional":
            return TypingOptional[self.build(spec.inner, twin, parent)]  # type: ignore[misc]
        if kind == "union":
            return Union[tuple(self.build(item, twin, parent) for item in spec.items)]  # type: ignore[return-value]
        if kind == "tagged":
            return Union[tuple(self.build(item, twin, parent) for item in spec.items)]  # type: ignore[return-value]
        if kind == "discriminated":
            members = tuple(self.build(item, twin, parent) for item in spec.items)
            return Annotated[Union[members], Field(discriminator="tag")]  # type: ignore[valid-type]
        if kind == "json":
            return Json[self.build(spec.inner, twin, parent)]  # type: ignore[misc]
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
        return self.build_class(spec, twin, parent)

    def _extra(self, spec: _Spec, twin: bool, parent: str) -> TypingOptional[str]:
        """The extra config a class declares: the twin's mirrors the effective one."""
        if twin:
            return "allow" if _effective(spec, parent) == "allow" else "forbid"
        return None if spec.extra == "inherit" else spec.extra

    def build_class(self, spec: _Spec, twin: bool, parent: str) -> Any:
        extra = self._extra(spec, twin, parent)
        own = _effective(spec, parent)
        if spec.kind == "model":
            definitions: dict[str, Any] = {}
            for field in spec.fields:
                annotation = self.build(field.spec, twin, own)
                default: Any = ... if field.required else None
                definitions[field.name] = (
                    annotation,
                    Field(default, alias=field.alias),
                )
            if spec.tag:
                definitions["tag"] = (Literal[spec.tag], ...)  # type: ignore[valid-type]
            config = ConfigDict(extra=extra)  # type: ignore[typeddict-item]
            if spec.populate and not twin:
                config["populate_by_name"] = True
            return create_model(self.fresh("M"), __config__=config, **definitions)
        if spec.kind == "typeddict":
            annotations = {}
            for field in spec.fields:
                annotation = self.build(field.spec, twin, own)
                annotations[field.name] = (
                    annotation if field.required else NotRequired[annotation]
                )
            typed = TypedDict(self.fresh("TD"), annotations)  # type: ignore[misc]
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
                        self.build(f.spec, twin, own),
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
                    self.build(f.spec, twin, own),
                    Field(... if f.required else None, alias=f.alias),
                )
                for f in ordered
            ],
        )
        return pydantic_dataclass(made, config=ConfigDict(extra=extra))  # type: ignore[arg-type]

    # Values.

    def value(
        self, spec: _Spec, slots: list, path: tuple, parent: str = "ignore"
    ) -> Any:
        rng = self.rng
        kind = spec.kind
        if kind == "scalar":
            return _SCALARS[spec.scalar][1](rng)
        if kind in ("list", "tuple_var", "deque"):
            items = [
                self.value(spec.inner, slots, path + (str(index),), parent)
                for index in range(rng.randint(0, 2))
            ]
            if kind == "tuple_var" and rng.random() < 0.5:
                return tuple(items)
            if kind == "deque" and rng.random() < 0.5:
                return collections.deque(items)
            return items
        if kind == "tuple":
            items = [
                self.value(item, slots, path + (str(index),), parent)
                for index, item in enumerate(spec.items)
            ]
            return tuple(items) if rng.random() < 0.5 else items
        if kind == "set":
            members = []
            for index in range(rng.randint(0, 2)):
                member = {
                    f.name: index * 10 + rng.randint(0, 9) for f in spec.inner.fields
                }
                slots.append((member, "closed", path + (str(index),), None))
                members.append(member)
            return members
        if kind in ("dict_str", "dict_int"):
            given: dict = {}
            for index in range(rng.randint(0, 2)):
                key = self.fresh("k") if kind == "dict_str" else str(rng.randint(0, 99))
                given[key] = self.value(spec.inner, slots, path + (key,), parent)
            slots.append(
                (given, "map" if kind == "dict_str" else "int_map", path, spec.inner)
            )
            return given
        if kind == "optional":
            if rng.random() < 0.3:
                return None
            return self.value(spec.inner, slots, path, parent)
        if kind == "union":
            return self.value(rng.choice(spec.items), slots, path, parent)
        if kind in ("tagged", "discriminated"):
            return self.value(rng.choice(spec.items), slots, path, parent)
        if kind == "json":
            holder = _JsonText(self.value(spec.inner, slots, path, parent))
            return holder
        if kind == "recursive":
            given = {"name": "r"}
            if rng.random() < 0.5:
                given["child"] = {"name": "leaf"}
                slots.append((given["child"], "closed", path + ("child",), None))
            slots.append((given, "closed", path, None))
            return given
        # model, typeddict, dataclass, pdataclass
        own = _effective(spec, parent)
        given = {}
        chosen = [f for f in spec.fields if f.required or rng.random() < 0.5]
        rng.shuffle(chosen)
        for field in chosen:
            given[field.wire] = self.value(field.spec, slots, path + (field.wire,), own)
        if spec.tag:
            given["tag"] = spec.tag
            items = list(given.items())
            rng.shuffle(items)
            given = dict(items)
        slots.append((given, "open" if own == "allow" else "closed", path, None))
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


def _cases():
    rng = random.Random(SEED)
    grammar = _Grammar(rng)
    for _ in range(SCHEMAS):
        spec = grammar.model(0, rng.randint(1, 4))
        schema = grammar.build(spec, twin=False)
        twin = grammar.build(spec, twin=True)
        yield grammar, spec, schema, twin


def test_the_key_check_agrees_with_pydantic_on_generated_schemas():
    executor = ToolExecutor(ToolRegistry())
    disagreements: list[str] = []
    injected_total = refused_total = 0
    for grammar, spec, schema, twin in _cases():
        rng = grammar.rng
        for _ in range(INPUTS_PER_SCHEMA):
            slots: list = []
            clean = grammar.value(spec, slots, ())
            # Oracle 1: a clean input is accepted.
            try:
                _normalize(executor, schema, _written(clean))
            except ToolInputValidationError as exc:
                disagreements.append(f"clean input refused for {schema}: {exc}")
                continue
            # Oracles 2 and 3: one injected key.
            usable = [slot for slot in slots if slot[1] != "int_map"]
            if not usable:
                continue
            target, level, path, value_spec = rng.choice(usable)
            key = grammar.fresh("zz_")
            if level == "map":
                slots_ignored: list = []
                target[key] = grammar.value(
                    value_spec, slots_ignored, path + (key,), "ignore"
                )
            else:
                target[key] = 1
            written = _written(clean)
            injected_total += 1
            dotted = ".".join(path + (key,))
            try:
                _normalize(executor, schema, written)
                refused = False
            except ToolInputValidationError as exc:
                refused = key in str(exc)
                if not refused:
                    disagreements.append(
                        f"refused for another reason at {dotted}: {exc}"
                    )
                    continue
                if level in ("closed",) and repr(dotted) not in str(exc):
                    disagreements.append(f"refusal does not name {dotted!r}: {exc}")
            refused_total += refused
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
    assert not disagreements, "\n".join(disagreements[:20])
    # The grammar reaches both kinds of level.
    assert refused_total > SCHEMAS
    assert injected_total - refused_total > SCHEMAS // 4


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
