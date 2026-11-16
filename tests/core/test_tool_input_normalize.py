# tests/core/test_tool_input_normalize.py
"""The one validation of a tool input: validate_tool_input, the executor and the input language.

validate_tool_input reads a tool input as its wire dump in the input
language and validates it once, with pydantic's validation-time
extra="forbid". These rows hold it to the executor (identical verdicts),
to the refusal text it writes from pydantic's errors, and to what each kind
of value becomes: accepted as given, accepted in its JSON shape, or refused
typed, never reaching a tool unvalidated and never read through its own
methods.
"""

from __future__ import annotations

import array
import asyncio
import collections
import collections.abc
import dataclasses
import datetime
import decimal
import enum
import ipaddress
import json
import math
import pathlib
import types
import uuid
from typing import (
    Annotated,
    Any,
    Deque,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
)

import pytest
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasGenerator,
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    PlainSerializer,
    RootModel,
    SecretBytes,
    SecretStr,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing_extensions import TypedDict

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.prompts.schema_render import input_errors_message
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import (
    ITERABLE_SCALARS,
    input_json_schema,
    input_wire_dump,
    validate_tool_input,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.dispatching import dispatch_one

# The calls a value's own methods made while a row ran.
_CALLS: list[str] = []


class _Recorder(AbstractTool):
    """A tool that records the input it receives."""

    name = "probe"
    description = "Records its input."
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, schema: type[BaseModel]) -> None:
        self.input_schema = schema
        self.received: list[BaseModel] = []

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> TextResult:
        self.received.append(tool_input)
        return TextResult(result="ok")


_Model = TypeVar("_Model", bound=BaseModel)


def _validated(schema: type[_Model], value: object) -> _Model:
    return validate_tool_input(schema, value, tool_name="probe")


def _refused(schema: type[BaseModel], value: object) -> ToolInputValidationError:
    with pytest.raises(ToolInputValidationError) as caught:
        validate_tool_input(schema, value, tool_name="probe")
    return caught.value


def _executor_verdict(
    schema: type[BaseModel], value: object, manager: Any = None
) -> tuple[Optional[BaseModel], str]:
    """What the tool received through ToolExecutor (None when refused) and the refusal text."""
    executor = ToolExecutor(ToolRegistry(), security_manager=manager)
    tool = _Recorder(schema)
    try:
        model = executor._normalize_input(tool, value)
    except ToolInputValidationError as exc:
        return None, str(exc)
    return model, ""


def _direct_verdict(
    schema: type[BaseModel], value: object
) -> tuple[Optional[BaseModel], str]:
    try:
        return _validated(schema, value), ""
    except ToolInputValidationError as exc:
        return None, str(exc)


# validate_tool_input and the executor give one verdict (the corpus).


class _Job(BaseModel):
    cmd: str


class _Config(TypedDict):
    depth: int


@dataclasses.dataclass
class _Point:
    x: int


class _Cat(BaseModel):
    kind: Literal["cat"]
    meow: int


class _Dog(BaseModel):
    kind: Literal["dog"]
    bark: int


class _Corpus(BaseModel):
    job: _Job
    jobs: List[_Job] = []
    config: Optional[_Config] = None
    point: Optional[_Point] = None
    named: Dict[str, _Job] = {}
    cfg: Optional[Json[_Job]] = None
    pet: Optional[Annotated[Union[_Cat, _Dog], Field(discriminator="kind")]] = None
    count: int = 0


_CORPUS = [
    ({"job": {"cmd": "ls"}}, None),
    ({"job": {"cmd": "ls"}, "zz": 1}, "'zz'"),
    ({"job": {"cmd": "ls", "sudo": True}}, "'job.sudo'"),
    (
        {"job": {"cmd": "ls"}, "jobs": [{"cmd": "a"}, {"cmd": "b", "sudo": 1}]},
        "'jobs.1.sudo'",
    ),
    ({"job": {"cmd": "ls"}, "config": {"depth": 1, "zz": 2}}, "'config.zz'"),
    ({"job": {"cmd": "ls"}, "point": {"x": 1, "zz": 2}}, "'point.zz'"),
    ({"job": {"cmd": "ls"}, "named": {"k": {"cmd": "a", "zz": 1}}}, "'named.k.zz'"),
    ({"job": {"cmd": "ls"}, "cfg": '{"cmd": "a", "zz": 1}'}, "'cfg.zz'"),
    ({"job": {"cmd": "ls"}, "pet": {"kind": "dog", "bark": 1, "zz": 1}}, "'pet.zz'"),
    (
        {"job": {"cmd": "ls"}, "count": "many"},
        "'count': Input should be a valid integer",
    ),
    ({"job": None}, "'job': Input should be a valid dictionary"),
    ('{"job": {"cmd": "ls", "sudo": true}}', "'job.sudo'"),
]


@pytest.mark.parametrize(("value", "named"), _CORPUS)
def test_validate_tool_input_and_the_executor_give_one_verdict(value, named):
    direct, direct_text = _direct_verdict(_Corpus, value)
    executed, executed_text = _executor_verdict(_Corpus, value)
    assert direct == executed
    assert direct_text == executed_text
    if named is None:
        assert direct is not None
    else:
        assert named in direct_text


def test_an_own_class_instance_and_another_class_instance_are_validated_like_their_dicts():
    own = _Corpus(job=_Job(cmd="ls"))
    direct, _ = _direct_verdict(_Corpus, own)
    executed, _ = _executor_verdict(_Corpus, own)
    assert direct == executed == own
    assert direct is not own

    class _Other(BaseModel):
        job: Dict[str, Any]

    other = _Other(job={"cmd": "ls", "sudo": True})
    assert "'job.sudo'" in _direct_verdict(_Corpus, other)[1]
    assert "'job.sudo'" in _executor_verdict(_Corpus, other)[1]


def test_a_clean_key_under_a_declared_allow_level_is_accepted():
    class _OpenJob(BaseModel):
        model_config = ConfigDict(extra="allow")

        cmd: str

    class _Declared(BaseModel):
        model_config = ConfigDict(extra="forbid")

        job: _OpenJob

    model = _Validated = _validated(_Declared, {"job": {"cmd": "ls", "note": "x"}})
    assert _Validated.job.model_dump() == {"cmd": "ls", "note": "x"}
    assert model is _Validated


def test_text_is_read_by_the_strict_reader():
    assert "repeats the key" in str(_refused(_Job, '{"cmd": "a", "cmd": "b"}'))
    assert "not one JSON" in str(_refused(_Job, '{"cmd": "a"} trailing'))
    assert _refused(_Job, '{"cmd": "a"} trailing').raw_output == '{"cmd": "a"} trailing'


# The refusal text: pydantic's errors read against the schema.


class _A(BaseModel):
    kind: Literal["a"]
    x: int


class _B(BaseModel):
    kind: Literal["b"]
    y: int


class _Unions(BaseModel):
    plain: Union[_A, _B, None] = None
    tagged: Optional[Annotated[Union[_A, _B], Field(discriminator="kind")]] = None
    either: Union[int, List[_Job]] = 0
    maybe: Optional[List[_Job]] = None


def _message(value: object) -> str:
    try:
        _Unions.model_validate(value, extra="forbid")
    except ValidationError as exc:
        return input_errors_message(
            "probe", _Unions, exc.errors(include_input=False, include_url=False)
        )
    raise AssertionError("validation accepted the value")


def test_a_smart_union_member_label_is_not_part_of_the_path():
    message = _message({"plain": {"kind": "a", "x": 1, "zz": 1}})
    assert "'plain.zz'" in message
    assert "_A" not in message


def test_a_discriminated_union_tag_is_not_part_of_the_path():
    message = _message({"tagged": {"kind": "b", "y": 1, "zz": 1}})
    assert "'tagged.zz'" in message
    assert "'tagged.b" not in message


def test_the_member_with_the_fewest_errors_is_reported():
    message = _message({"plain": {"kind": "a", "x": 1, "y": 2}})
    assert "'plain.y'" in message
    assert "'plain.x'" not in message


def test_members_with_as_few_errors_are_each_reported():
    message = _message({"either": [{"cmd": "a", "zz": 1}]})
    assert "'either.0.zz'" in message
    message = _message({"either": "x"})
    assert "'either': Input should be a valid integer" in message
    assert "'either': Input should be a valid list" in message


def test_an_optional_adds_no_label():
    assert "'maybe.0.zz'" in _message({"maybe": [{"cmd": "a", "zz": 1}]})


def test_no_input_value_and_at_most_a_few_errors_are_written():
    class _Secretive(BaseModel):
        token: SecretStr
        counts: List[int]

    with pytest.raises(ValidationError) as caught:
        _Secretive.model_validate(
            {"token": 7, "counts": [f"hunter{index}" for index in range(30)]}
        )
    message = input_errors_message(
        "probe", _Secretive, caught.value.errors(include_input=False, include_url=False)
    )
    assert "hunter" not in message
    assert "and 23 more" in message


class _Echoing(BaseModel):
    tagged: Optional[Annotated[Union[_A, _B], Field(discriminator="kind")]] = None
    ident: Optional[uuid.UUID] = None
    when: Optional[datetime.datetime] = None
    link: Optional[AnyUrl] = None
    data: Optional[Json[int]] = None


@pytest.mark.parametrize(
    ("value", "echo"),
    [
        ({"tagged": {"kind": "SECRET-tag"}}, "SECRET"),
        ({"ident": "QQQQ-zzzz"}, "Q"),
        ({"when": "SECRET-2020"}, "SECRET"),
        ({"link": "SECRET relative"}, "SECRET"),
        ({"data": "SECRET{"}, "SECRET"),
    ],
    ids=["union-tag", "uuid", "datetime", "url", "json"],
)
def test_a_pydantic_message_that_carries_input_text_is_written_from_its_type(
    value, echo
):
    with pytest.raises(ToolInputValidationError) as caught:
        validate_tool_input(_Echoing, value, tool_name="probe")
    assert echo not in str(caught.value)


def test_a_union_tag_refusal_names_the_expected_tags():
    with pytest.raises(ToolInputValidationError) as caught:
        validate_tool_input(_Echoing, {"tagged": {"kind": "z"}}, tool_name="probe")
    assert "expected tags: 'a', 'b'" in str(caught.value)


def test_every_pydantic_message_that_carries_input_text_has_a_type_message():
    from pydantic_core._pydantic_core import list_all_errors

    from fairlib.core.prompts import schema_render

    input_fields = (
        "{error}",
        "{tag}",
        "{tz_actual}",
        "{attribute}",
        "{encoding_error}",
    )
    adopter_text = {"value_error", "assertion_error"}
    carrying = {
        entry["type"]
        for entry in list_all_errors()
        if any(field in entry["message_template_python"] for field in input_fields)
    }
    covered = set(schema_render._TYPE_MESSAGES) | {"union_tag_invalid"} | adopter_text
    assert carrying - covered == set()


def _python_side_templates() -> set:
    """Every (type, template) pydantic's own Python code raises as a PydanticCustomError."""
    import ast
    import os

    import pydantic

    found = set()
    for root, _, files in os.walk(os.path.dirname(pydantic.__file__)):
        for name in files:
            if not name.endswith(".py"):
                continue
            with open(os.path.join(root, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or len(node.args) < 2:
                    continue
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else None
                called = called or getattr(func, "id", None)
                kind, template = node.args[0], node.args[1]
                if (
                    called == "PydanticCustomError"
                    and isinstance(kind, ast.Constant)
                    and isinstance(template, ast.Constant)
                ):
                    found.add((kind.value, template.value))
    return found


def test_every_python_side_pydantic_message_that_carries_input_text_is_written_without_it():
    import string

    from fairlib.core.prompts import schema_render

    # Placeholders pydantic fills from the schema or a type, never from the
    # input's text: a color range bound, a card brand and its length, a type's
    # name.
    schema_side = {"max_val", "brand", "required_length", "type_name"}
    canary = "SECRET-CANARY-TEXT"
    templates = _python_side_templates()
    assert ("zoneinfo_str", "invalid timezone: {value}") in templates
    checked = []
    for kind, template in sorted(templates):
        fields = {
            field
            for _, field, _, _ in string.Formatter().parse(template)
            if field is not None
        }
        if not fields or fields <= schema_side:
            continue
        error = {
            "type": kind,
            "loc": ("x",),
            "msg": template.format(**{field: canary for field in fields}),
            "ctx": {field: canary for field in fields},
        }
        assert canary not in schema_render._error_text(error), kind
        checked.append(kind)
    assert {"zoneinfo_str", "import_error", "byte_size_unit", "value_error"} <= set(
        checked
    )


def test_a_time_zone_an_import_path_and_a_byte_unit_are_refused_without_their_text():
    from zoneinfo import ZoneInfo

    from pydantic import ByteSize, ImportString

    class _Zoned(BaseModel):
        model_config = ConfigDict(extra="forbid")
        tz: ZoneInfo

    class _Imported(BaseModel):
        model_config = ConfigDict(extra="forbid")
        target: ImportString

    class _Sized(BaseModel):
        model_config = ConfigDict(extra="forbid")
        n: ByteSize

    for schema, value in (
        (_Zoned, {"tz": "SECRET-CANARY-ZONE"}),
        (_Imported, {"target": "SECRET-CANARY-MOD"}),
        (_Sized, {"n": "1 SECRETCANARYUNIT"}),
    ):
        with pytest.raises(ToolInputValidationError) as caught:
            validate_tool_input(schema, value, tool_name="probe")
        assert "CANARY" not in str(caught.value)


def test_an_adopter_validator_message_is_quoted_as_it_wrote_it():
    class _Checked(BaseModel):
        word: str

        @field_validator("word")
        @classmethod
        def _short(cls, value: str) -> str:
            raise ValueError("the word is not allowed")

    with pytest.raises(ToolInputValidationError) as caught:
        validate_tool_input(_Checked, {"word": "x"}, tool_name="probe")
    assert "Value error, the word is not allowed" in str(caught.value)


def test_an_empty_pydantic_message_is_named_by_its_type():
    errors = [{"type": "custom_check", "loc": ("cmd",), "msg": ""}]
    message = input_errors_message("probe", _Job, errors)
    assert "'cmd': failed the check 'custom_check'" in message


def test_a_count_past_the_errors_read_is_a_lower_bound(monkeypatch):
    from fairlib.core.prompts import schema_render

    monkeypatch.setattr(schema_render, "_ERRORS_READ", 12)
    errors = [
        {
            "type": "int_type",
            "loc": ("counts", index),
            "msg": "Input should be a valid integer",
        }
        for index in range(30)
    ]
    message = input_errors_message("probe", _Counted, errors)
    assert "and at least 4 more" in message
    undeclared = [
        {"type": "extra_forbidden", "loc": (f"k{index}",), "msg": "Extra inputs"}
        for index in range(30)
    ]
    message = input_errors_message("probe", _Counted, undeclared)
    assert "and at least 4 more" in message
    few = [{"type": "extra_forbidden", "loc": ("k",), "msg": "Extra inputs"}] * 13
    assert "'k' and more not read" in input_errors_message("probe", _Counted, few)


class _Counted(BaseModel):
    counts: List[int]


# A string, value or key, that is not UTF-8 text is refused at input.


@pytest.mark.parametrize(
    "value",
    [{"cmd": "a\ud800"}, {"cmd": "a", "\ud800": 1}],
    ids=["value", "key"],
)
def test_a_lone_surrogate_is_refused_at_input_with_and_without_a_manager(value):
    assert "not valid UTF-8 text" in str(_refused(_Job, value))
    for manager in (None, SecurityManager(LocalWorkspace())):
        received, text = _executor_verdict(_Job, value, manager)
        assert received is None
        assert "not valid UTF-8 text" in text


def test_a_value_the_security_scan_cannot_serialize_is_an_input_refusal():
    class _Raw(BaseModel):
        data: bytes

    executor = ToolExecutor(
        ToolRegistry(), security_manager=SecurityManager(LocalWorkspace())
    )
    tool = _Recorder(_Raw)
    executor.tool_registry.register_tool(tool)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(dispatch_one(executor, "probe", {"data": b"\xff\xfe"}))
    assert "security scan cannot read as JSON text" in str(caught.value)
    assert caught.value.schema_hint
    assert tool.received == []


# What each kind of value becomes (one row per value kind).


class _Color(enum.Enum):
    RED = "red"


class _Sub(BaseModel):
    x: int


class _FieldModel(BaseModel):
    """The base of every one-field probe model: its field is f."""

    f: Any = None


def _field(annotation: Any, default: Any = None) -> type[_FieldModel]:
    return type(
        "_Field",
        (_FieldModel,),
        {"__annotations__": {"f": annotation}, "f": default},
    )


def _nested_lists(levels: int) -> list:
    """A list holding levels lists, one inside the next."""
    outer: list = []
    current = outer
    for _ in range(levels):
        inner: list = []
        current.append(inner)
        current = inner
    return outer


def _containers(total: int) -> dict:
    """An input of exactly total containers: the input dict and the lists under it."""
    return {"f": _nested_lists(total - 2)}


class _RaisingDict(dict):
    def items(self) -> Any:
        raise RuntimeError("an override ran")

    def keys(self) -> Any:
        raise RuntimeError("an override ran")

    def __iter__(self) -> Any:
        raise RuntimeError("an override ran")


class _ValidationAlias(BaseModel):
    p: str = Field(validation_alias="q")


class _OneChoice(BaseModel):
    p: str = Field(validation_alias=AliasChoices("file_path"))


class _SerializationAlias(BaseModel):
    p: str = Field(serialization_alias="A")


class _Alias(BaseModel):
    p: str = Field(alias="P")


class _McpPair(BaseModel):
    p: str = Field(validation_alias="display", serialization_alias="wire_key")


class _SerializationGenerator(BaseModel):
    model_config = ConfigDict(
        alias_generator=AliasGenerator(serialization_alias=lambda name: name.upper())
    )

    p: str


_PRECISE = decimal.Decimal("0.1000000000000000055511151231257827")


class _LossySerializer(BaseModel):
    d: decimal.Decimal

    @field_serializer("d")
    def _as_float(self, value: decimal.Decimal) -> float:
        return float(value)


class _PlainSerializer(BaseModel):
    n: Annotated[int, PlainSerializer(lambda value: f"#{value}")]


class _ModelSerializer(BaseModel):
    n: int

    @model_serializer
    def _wrapped(self) -> dict:
        return {"value": self.n}


class _Secret(BaseModel):
    token: SecretStr


class _ExcludedRequired(BaseModel):
    b: int = Field(exclude=True)


class _ExcludedDefaulted(BaseModel):
    b: int = Field(default=5, exclude=True)


_BANGS: list[str] = []


def _bang(value: str) -> str:
    _BANGS.append(value)
    return value + "!"


class _NotIdempotent(BaseModel):
    s: Annotated[str, AfterValidator(_bang)]


class _FieldsSet(BaseModel):
    a: int = 0
    b: int = 0


class _Ints(RootModel[List[int]]):
    pass


class _WithRoot(BaseModel):
    r: _Ints


class _Settings(TypedDict):
    k: int


class _WithTypedDict(BaseModel):
    t: _Settings


@pydantic_dataclass
class _PydanticPoint:
    k: int


class _WithPydanticDataclass(BaseModel):
    t: _PydanticPoint


class _WithJson(BaseModel):
    j: Json[List[int]]


class _Pets(BaseModel):
    pet: Union[_Cat, _Dog] = Field(discriminator="kind")


class _TextOrBytes(BaseModel):
    v: Union[str, bytes]


class _When(BaseModel):
    t: datetime.datetime


_OFFSET = datetime.timezone(datetime.timedelta(hours=5, seconds=30))


class _WithSub(BaseModel):
    sub: Optional[_Sub] = None


class _WithSubs(BaseModel):
    subs: List[_Sub] = []


class _Mode(str, enum.Enum):
    FAST = "fast"


class _WithMode(BaseModel):
    m: _Mode


class _Level(enum.StrEnum):
    FAST = "fast"


class _WithLevel(BaseModel):
    m: _Level


class _Pair(NamedTuple):
    a: int
    b: int


class _Ints2(list):
    pass


_NETWORK = _field(Optional[ipaddress.IPv4Network])


def _self_holding() -> dict:
    value: dict = {}
    value["f"] = [value]
    return value


def _same(expected: Any) -> Any:
    return lambda model: model.f == expected


# (name, schema, value factory, expected): expected is a check on the
# validated model for an accepted row, or the refusal text for a refused one.
_KINDS: list[tuple[str, type[BaseModel], Any, Any]] = [
    (
        "datetime",
        _field(Optional[datetime.datetime]),
        lambda: {"f": datetime.datetime(2026, 10, 2, 12)},
        _same(datetime.datetime(2026, 10, 2, 12)),
    ),
    (
        "decimal",
        _field(Optional[decimal.Decimal]),
        lambda: {"f": _PRECISE},
        _same(_PRECISE),
    ),
    (
        "uuid",
        _field(Optional[uuid.UUID]),
        lambda: {"f": uuid.UUID(int=7)},
        _same(uuid.UUID(int=7)),
    ),
    (
        "path",
        _field(Optional[pathlib.Path]),
        lambda: {"f": pathlib.Path("/a")},
        _same(pathlib.Path("/a")),
    ),
    (
        "enum",
        _field(Optional[_Color]),
        lambda: {"f": _Color.RED},
        lambda m: m.f is _Color.RED,
    ),
    ("bytes_utf8", _field(Optional[bytes]), lambda: {"f": b"ab"}, _same(b"ab")),
    (
        "bytes_not_utf8",
        _field(Optional[bytes]),
        lambda: {"f": b"\xff\xfe"},
        _same(b"\xff\xfe"),
    ),
    (
        "deque",
        _field(Deque[int], collections.deque()),
        lambda: {"f": collections.deque([1, 2])},
        lambda m: list(m.f) == [1, 2],
    ),
    ("set", _field(Set[str], set()), lambda: {"f": {"a"}}, _same({"a"})),
    ("tuple", _field(Tuple[int, int], (0, 0)), lambda: {"f": (1, 2)}, _same((1, 2))),
    (
        "mapping_proxy",
        _field(Optional[_Sub]),
        lambda: {"f": types.MappingProxyType({"x": 1})},
        "a mappingproxy value is not a JSON container",
    ),
    (
        "user_dict",
        _field(Optional[_Sub]),
        lambda: {"f": collections.UserDict({"x": 1})},
        "a UserDict value is not a JSON container",
    ),
    (
        "generator_in_list",
        _field(List[int], []),
        lambda: {"f": (item for item in range(2))},
        "a generator value is not a JSON container",
    ),
    (
        "int_keyed_map",
        _field(Dict[int, str], {}),
        lambda: {"f": {1: "a"}},
        _same({1: "a"}),
    ),
    (
        "nan",
        _field(Optional[float]),
        lambda: {"f": float("nan")},
        lambda m: math.isnan(m.f),
    ),
    (
        "infinity",
        _field(Optional[float]),
        lambda: {"f": float("inf")},
        _same(float("inf")),
    ),
    (
        "lone_surrogate",
        _field(Optional[str]),
        lambda: {"f": "\ud800"},
        "not valid UTF-8 text",
    ),
    (
        "self_reference",
        _field(List[Any], []),
        _self_holding,
        "nests deeper than 256 levels or refers to itself",
    ),
    ("depth_200", _field(List[Any], []), lambda: _containers(200), lambda m: True),
    (
        "depth_200000",
        _field(List[Any], []),
        lambda: _containers(200000),
        "nests deeper than 256 levels",
    ),
    (
        "dict_subclass_raising_items",
        _field(Optional[_Sub]),
        lambda: {"f": _RaisingDict(x=1)},
        _same(_Sub(x=1)),
    ),
    (
        "any_holding_datetime",
        _field(Any),
        lambda: {"f": datetime.datetime(2026, 1, 1)},
        _same(datetime.datetime(2026, 1, 1)),
    ),
    ("validation_alias", _ValidationAlias, lambda: {"q": "v"}, lambda m: m.p == "v"),
    ("alias_choices_one", _OneChoice, lambda: {"file_path": "v"}, lambda m: m.p == "v"),
    (
        "serialization_alias",
        _SerializationAlias,
        lambda: {"p": "v"},
        lambda m: m.p == "v",
    ),
    ("alias", _Alias, lambda: {"P": "v"}, lambda m: m.p == "v"),
    ("mcp_display_wire_pair", _McpPair, lambda: {"display": "v"}, lambda m: m.p == "v"),
    (
        "alias_generator_serialization",
        _SerializationGenerator,
        lambda: {"p": "v"},
        lambda m: m.p == "v",
    ),
    (
        "field_serializer_lossy",
        _LossySerializer,
        lambda: {"d": _PRECISE},
        lambda m: m.d == _PRECISE,
    ),
    ("plain_serializer", _PlainSerializer, lambda: {"n": 3}, lambda m: m.n == 3),
    ("model_serializer", _ModelSerializer, lambda: {"n": 3}, lambda m: m.n == 3),
    (
        "secret_str",
        _Secret,
        lambda: {"token": "hunter2"},
        lambda m: m.token.get_secret_value() == "hunter2",
    ),
    ("exclude_required", _ExcludedRequired, lambda: {"b": 2}, lambda m: m.b == 2),
    ("exclude_defaulted", _ExcludedDefaulted, lambda: {"b": 2}, lambda m: m.b == 2),
    (
        "non_idempotent_validator",
        _NotIdempotent,
        lambda: {"s": "a"},
        lambda m: m.s == "a!",
    ),
    (
        "model_fields_set",
        _FieldsSet,
        lambda: {"a": 1},
        lambda m: m.model_fields_set == {"a"},
    ),
    (
        "root_model_field",
        _WithRoot,
        lambda: {"r": [1, 2]},
        lambda m: m.r.root == [1, 2],
    ),
    (
        "typed_dict_level",
        _WithTypedDict,
        lambda: {"t": {"k": 1}},
        lambda m: m.t == {"k": 1},
    ),
    (
        "pydantic_dataclass_level",
        _WithPydanticDataclass,
        lambda: {"t": {"k": 1}},
        lambda m: m.t.k == 1,
    ),
    ("json_text", _WithJson, lambda: {"j": "[1, 2]"}, lambda m: m.j == [1, 2]),
    (
        "discriminated_union",
        _Pets,
        lambda: {"pet": {"kind": "dog", "bark": 1}},
        lambda m: m.pet.bark == 1,
    ),
    (
        "discriminated_extra_key",
        _Pets,
        lambda: {"pet": {"kind": "dog", "bark": 1, "zz": 1}},
        "'pet.zz'",
    ),
    ("union_text_or_bytes", _TextOrBytes, lambda: {"v": b"ab"}, lambda m: m.v == b"ab"),
    (
        "datetime_seconds_offset",
        _When,
        lambda: {"t": datetime.datetime(2026, 1, 1, tzinfo=_OFFSET)},
        lambda m: m.t.utcoffset() == datetime.timedelta(hours=5, seconds=30),
    ),
    (
        "model_construct_nested",
        _WithSub,
        lambda: {"sub": _Sub.model_construct(x="bad")},
        "'sub.x': Input should be a valid integer",
    ),
    (
        "model_construct_in_mapping_proxy",
        _WithSub,
        lambda: types.MappingProxyType({"sub": _Sub.model_construct(x="bad")}),
        "a mappingproxy value is not a JSON container",
    ),
    (
        "model_construct_in_list",
        _WithSubs,
        lambda: {"subs": [_Sub.model_construct(x="bad")]},
        "'subs.0.x': Input should be a valid integer",
    ),
    (
        "model_construct_own_class",
        _Sub,
        lambda: _Sub.model_construct(x="bad"),
        "'x': Input should be a valid integer",
    ),
    (
        "valid_nested_instance",
        _WithSub,
        lambda: {"sub": _Sub(x=1)},
        lambda m: m.sub == _Sub(x=1),
    ),
    ("valid_own_class_instance", _Sub, lambda: _Sub(x=1), lambda m: m.x == 1),
    ("extra_key_nested", _WithSub, lambda: {"sub": {"x": 1, "zz": 2}}, "'sub.zz'"),
    (
        "str_enum_dict_input",
        _WithMode,
        lambda: {"m": "fast"},
        lambda m: m.m is _Mode.FAST,
    ),
    (
        "str_enum_own_class_instance",
        _WithMode,
        lambda: _WithMode(m="fast"),  # pyright: ignore[reportArgumentType]
        lambda m: m.m is _Mode.FAST,
    ),
    (
        "str_enum_member",
        _WithLevel,
        lambda: {"m": _Level.FAST},
        lambda m: m.m is _Level.FAST,
    ),
    (
        "ordered_dict",
        _field(Dict[str, int], {}),
        lambda: {"f": collections.OrderedDict(a=1)},
        _same({"a": 1}),
    ),
    (
        "default_dict",
        _field(Dict[str, int], {}),
        lambda: {"f": collections.defaultdict(int, a=1)},
        _same({"a": 1}),
    ),
    (
        "named_tuple",
        _field(Tuple[int, int], (0, 0)),
        lambda: {"f": _Pair(1, 2)},
        _same((1, 2)),
    ),
    (
        "list_subclass",
        _field(List[int], []),
        lambda: {"f": _Ints2([1, 2])},
        _same([1, 2]),
    ),
    (
        "ipv4_network_dict_input",
        _NETWORK,
        lambda: {"f": "10.0.0.0/8"},
        _same(ipaddress.IPv4Network("10.0.0.0/8")),
    ),
    (
        "ipv4_network_own_class_instance",
        _NETWORK,
        lambda: _NETWORK(f="10.0.0.0/8"),
        _same(ipaddress.IPv4Network("10.0.0.0/8")),
    ),
    ("any_holding_tuple", _field(Any), lambda: {"f": (1, 2)}, lambda m: m.f == [1, 2]),
    ("any_holding_set", _field(Any), lambda: {"f": {1}}, lambda m: m.f == [1]),
    (
        "any_holding_deque",
        _field(Any),
        lambda: {"f": collections.deque([1])},
        lambda m: m.f == [1],
    ),
    (
        "any_holding_model",
        _field(Any),
        lambda: {"f": _Sub(x=1)},
        lambda m: m.f == {"x": 1},
    ),
    (
        "any_holding_ordered_dict",
        _field(Any),
        lambda: {"f": collections.OrderedDict(a=1)},
        lambda m: type(m.f) is dict,
    ),
    (
        "model_fields_set_own_class_instance",
        _FieldsSet,
        lambda: _FieldsSet(a=1),
        lambda m: m.model_fields_set == {"a", "b"},
    ),
    ("depth_255", _field(List[Any], []), lambda: _containers(255), lambda m: True),
    ("depth_256", _field(List[Any], []), lambda: _containers(256), lambda m: True),
    (
        "depth_257",
        _field(List[Any], []),
        lambda: _containers(257),
        "nests deeper than 256 levels",
    ),
]


@pytest.mark.parametrize(
    ("schema", "make", "expected"),
    [(schema, make, expected) for _, schema, make, expected in _KINDS],
    ids=[name for name, _, _, _ in _KINDS],
)
def test_each_value_kind_is_accepted_changed_or_refused_as_stated(
    schema, make, expected
):
    input_json_schema(schema)
    if isinstance(expected, str):
        error = _refused(schema, make())
        assert expected in str(error)
        assert error.tool_name == "probe"
        assert error.schema_hint
        received, text = _executor_verdict(schema, make())
        assert received is None
        assert expected in text
        return
    _BANGS.clear()
    model = _validated(schema, make())
    assert expected(model)
    received, text = _executor_verdict(schema, make())
    assert text == ""
    assert expected(received)


def test_a_non_idempotent_validator_runs_once_on_a_dict_and_again_on_an_instance():
    _BANGS.clear()
    first = _validated(_NotIdempotent, {"s": "a"})
    assert _BANGS == ["a"]
    assert _validated(_NotIdempotent, first).s == "a!!"


def test_an_mcp_client_tool_under_a_schema_text_cap_takes_its_display_keys(
    monkeypatch,
):
    """Under a schema text cap the display key differs from the wire key; validation reads the display key."""
    from fairlib.modules.mcp.client import mcp_tool_adapter

    monkeypatch.setattr(mcp_tool_adapter, "_schema_text_cap", lambda: 8)
    wire = "a_property_name_longer_than_the_cap"
    schema = mcp_tool_adapter._model_from_json_schema(
        "Capped",
        {
            "type": "object",
            "properties": {wire: {"type": "string"}},
            "required": [wire],
        },
    )
    (display,) = input_json_schema(schema)["properties"]
    assert display != wire
    model = _validated(schema, {display: "v"})
    assert model.model_dump(by_alias=True) == {wire: "v"}
    assert "does not declare" in str(_refused(schema, {wire: "v"}))


# The input language: values outside it are refused by type, never read.


class _Sink(BaseModel):
    items: List[Any] = []


class _DictView:
    pass


class _OwnIteration:
    def __iter__(self) -> Any:
        _CALLS.append("__iter__")
        return iter([1])


class _OnlyIndexed:
    def __getitem__(self, index: int) -> Any:
        _CALLS.append("__getitem__")
        if index > 0:
            raise IndexError(index)
        return _Sub.model_construct(x="bad")


class _Sized(collections.abc.Collection):
    def __iter__(self) -> Any:
        _CALLS.append("__iter__")
        return iter([1])

    def __len__(self) -> int:
        _CALLS.append("__len__")
        return 1

    def __contains__(self, item: object) -> bool:
        _CALLS.append("__contains__")
        return False


_OUTSIDE = [
    ("dict_values", List[int], lambda: {"k": 1}.values(), "dict_values"),
    ("dict_keys", List[str], lambda: {"k": 1}.keys(), "dict_keys"),
    ("own_iter_list", List[int], _OwnIteration, "_OwnIteration"),
    ("own_iter_any", Any, _OwnIteration, "_OwnIteration"),
    ("collection", List[int], _Sized, "_Sized"),
    ("array", List[int], lambda: array.array("i", [1]), "array"),
    ("memoryview", List[int], lambda: memoryview(b"a"), "memoryview"),
    ("getitem_list", List[_Sub], _OnlyIndexed, "_OnlyIndexed"),
    ("getitem_tuple", Tuple[_Sub, ...], _OnlyIndexed, "_OnlyIndexed"),
    ("getitem_list_any", List[Any], _OnlyIndexed, "_OnlyIndexed"),
    ("getitem_list_int", List[int], _OnlyIndexed, "_OnlyIndexed"),
    ("getitem_set_int", Set[int], _OnlyIndexed, "_OnlyIndexed"),
    ("getitem_any", Any, _OnlyIndexed, "_OnlyIndexed"),
    ("range", List[int], lambda: range(2), "range"),
]


@pytest.mark.parametrize(
    ("annotation", "make", "named"),
    [(annotation, make, named) for _, annotation, make, named in _OUTSIDE],
    ids=[name for name, _, _, _ in _OUTSIDE],
)
def test_an_iterable_outside_the_language_is_refused_by_its_type_without_a_call(
    annotation, make, named
):
    _CALLS.clear()
    schema = _field(annotation, None)
    error = _refused(schema, {"f": make()})
    assert f"a {named} value is not a JSON container" in str(error)
    assert _CALLS == []


class _TupleMember(tuple, enum.Enum):
    A = (1, 2)


class _FrozensetMember(frozenset, enum.Enum):
    A = frozenset({1})


@pytest.mark.parametrize(
    ("member", "annotation"),
    [(_TupleMember.A, _TupleMember), (_FrozensetMember.A, _FrozensetMember)],
    ids=["tuple_mixin", "frozenset_mixin"],
)
def test_a_container_mixin_member_at_its_own_enum_field_is_read_as_its_base(
    member, annotation
):
    assert "'f': Input should be" in str(_refused(_field(annotation), {"f": member}))


@dataclasses.dataclass
class _Watched:
    s: Any

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("__"):
            _CALLS.append(f"getattribute {name}")
        return object.__getattribute__(self, name)


class _WithWatched(BaseModel):
    box: _Watched


def test_a_dataclass_is_read_without_its_own_attribute_lookup():
    value = {"box": _Watched(s=_Sub.model_construct(x="bad"))}
    held = {"f": _Watched(s=_Sub.model_construct(x="bad"))}
    _CALLS.clear()
    typed = _validated(_WithWatched, value)
    untyped = _validated(_field(Any), held)
    assert _CALLS == []
    assert object.__getattribute__(typed.box, "s") == {"x": "bad"}
    assert untyped.f == {"s": {"x": "bad"}}


def test_what_the_language_accepts_now_that_the_key_walk_refused():
    """A valid nested instance, a network inside an instance, a Flag member and a dict subclass are read."""
    assert _validated(_WithSub, {"sub": _Sub(x=1)}).sub == _Sub(x=1)
    holder = _field(Any)
    assert _validated(holder, {"f": _NETWORK(f="10.0.0.0/8")}).f == {"f": "10.0.0.0/8"}

    class _Flags(enum.Flag):
        A = 1
        B = 2

    assert (
        _validated(_field(_Flags), {"f": _Flags.A | _Flags.B}).f == _Flags.A | _Flags.B
    )

    class _Items(dict):
        def items(self) -> Any:
            raise RuntimeError("an override ran")

    assert _validated(_field(Dict[str, int]), {"f": _Items(a=1)}).f == {"a": 1}


def test_what_the_language_refuses_now_that_the_key_walk_passed():
    """A network written as a tuple, a model_construct inside a dataclass, and a __getitem__-only value."""
    assert "'f'" in str(_refused(_NETWORK, {"f": ("10.0.0.0", 8)}))

    @dataclasses.dataclass
    class _Box:
        sub: _Sub

    class _WithBox(BaseModel):
        box: _Box

    assert "'box.sub.x'" in str(
        _refused(_WithBox, {"box": _Box(sub=_Sub.model_construct(x="bad"))})
    )
    assert "_OnlyIndexed value" in str(_refused(_field(Any), {"f": _OnlyIndexed()}))


def _holder(annotation: Any) -> type[BaseModel]:
    return _field(annotation)


# Enum members: a leaf unless the Enum mixes in a container, a model, a
# dataclass or iteration of its own.


def _bad() -> _Sub:
    return _Sub.model_construct(x="bad")


@pytest.mark.parametrize(
    ("mixin", "held", "annotation"),
    [
        (tuple, lambda: (_bad(),), List[_Sub]),
        (list, lambda: [_bad()], List[_Sub]),
        (dict, lambda: {"x": _bad()}, Dict[str, _Sub]),
    ],
    ids=["tuple_list_field", "list_list_field", "dict_map_field"],
)
def test_a_container_mixin_member_holding_an_unvalidated_instance_is_refused(
    mixin, held, annotation
):
    member = enum.Enum("_Mixed", {"A": held()}, type=mixin).A  # type: ignore[call-overload]
    assert "Input should be a valid integer" in str(
        _refused(_field(annotation), {"f": member})
    )


def test_a_container_mixin_member_in_an_any_field_arrives_as_its_json_shape():
    member = enum.Enum("_Mixed", {"A": (_bad(),)}, type=tuple).A  # type: ignore[call-overload]
    assert _validated(_field(Any), {"f": member}).f == [{"x": "bad"}]


class _IterMixin:
    def __iter__(self) -> Any:
        _CALLS.append("__iter__")
        return iter([])


class _IndexMixin:
    def __getitem__(self, index: int) -> Any:
        _CALLS.append("__getitem__")
        raise IndexError(index)


@pytest.mark.parametrize("mixin", [_IterMixin, _IndexMixin], ids=["iter", "getitem"])
def test_an_iteration_mixin_member_is_refused_by_its_type(mixin):
    member = enum.Enum("_Iterating", {"A": ()}, type=mixin).A  # type: ignore[call-overload]
    _CALLS.clear()
    assert "is not a JSON container" in str(_refused(_field(Any), {"f": member}))
    assert _CALLS == []


def test_flag_and_int_flag_members_are_leaves():
    class _Flags(enum.Flag):
        A = 1

    class _IntFlags(enum.IntFlag):
        A = 1

    assert _validated(_field(_Flags), {"f": _Flags.A}).f is _Flags.A
    assert _validated(_field(_IntFlags), {"f": _IntFlags.A}).f is _IntFlags.A


# Networks, dict keys, plain Enum values and replaced stored dicts.


class _NetworkI(ipaddress.IPv4Network):
    def __iter__(self) -> Any:
        _CALLS.append("__iter__")
        return ipaddress.IPv4Network.__iter__(self)


_NET = "10.0.0.0/30"


@pytest.mark.parametrize(
    ("annotation", "make"),
    [
        (List[Any], lambda: ipaddress.IPv4Network(_NET)),
        (List[ipaddress.IPv4Address], lambda: ipaddress.IPv4Network(_NET)),
        (List[Any], lambda: _NetworkI(_NET)),
        (Union[int, List[str]], lambda: ipaddress.IPv4Network("10.0.0.0/8")),
    ],
    ids=["list_any", "list_of_addresses", "instrumented_subclass", "bounded_union"],
)
def test_a_network_is_written_as_its_text_so_no_validator_iterates_it(annotation, make):
    _CALLS.clear()
    _refused(_field(annotation), {"f": make()})
    assert _CALLS == []


def test_a_network_held_in_an_any_field_arrives_as_its_text():
    assert _validated(_field(Any), {"f": ipaddress.IPv4Network(_NET)}).f == _NET


def test_a_strict_network_field_refuses_the_instance():
    class _Strict(BaseModel):
        s: ipaddress.IPv4Network = Field(strict=True)

    assert "'s'" in str(_refused(_Strict, {"s": ipaddress.IPv4Network(_NET)}))


class _FrozenSub(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: int


def _frozen_bad() -> _FrozenSub:
    return _FrozenSub.model_construct(x="bad")


@pytest.mark.parametrize(
    ("make", "named"),
    [
        (lambda: {_frozen_bad(): 1}, "a _FrozenSub dict key is not a JSON key"),  # pyright: ignore[reportUnhashable]
        (lambda: {(_frozen_bad(),): 1}, "a tuple dict key is not a JSON key"),
        (
            lambda: {enum.Enum("_Keyed", {"A": (1,)}, type=tuple).A: 1},  # type: ignore[call-overload]
            "dict key is not a JSON key",
        ),
    ],
    ids=["model_key", "tuple_key", "mixin_enum_key"],
)
def test_a_dict_key_that_is_not_a_json_scalar_is_refused(make, named):
    assert named in str(_refused(_field(Any), {"f": make()}))


class _Key(str):
    def __hash__(self) -> int:
        _CALLS.append("__hash__")
        return str.__hash__(self)


def test_a_str_subclass_key_is_read_as_its_text():
    value = {"f": {_Key("k"): 1}}
    _CALLS.clear()
    model = _validated(_field(Dict[str, int]), value)
    assert model.f == {"k": 1}
    assert _CALLS == []


def test_a_key_that_is_not_a_json_scalar_is_refused_before_an_isolated_child():
    from fairlib.core.bounded_request import tool_input_wire

    model = _validated(_field(Dict[str, int]), {"f": {"k": 1}})
    assert json.loads(json.dumps(tool_input_wire(model, "probe"))) == {"f": {"k": 1}}
    holder = _field(Any).model_construct(f={_frozen_bad(): 1})  # pyright: ignore[reportUnhashable]
    with pytest.raises(ToolInputValidationError) as caught:
        tool_input_wire(holder, "probe")
    assert "dict key is not a JSON key" in str(caught.value)


class _MetaLookup(type):
    def __getattr__(cls, name: str) -> Any:
        _CALLS.append(f"metaclass {name}")
        raise AttributeError(name)


class _Opaque(metaclass=_MetaLookup):
    pass


def test_a_metaclass_lookup_hook_is_not_called():
    _CALLS.clear()
    value = _Opaque()
    assert _validated(_field(Any), {"f": value}).f is value
    assert _CALLS == []


@pytest.mark.parametrize(
    ("annotation", "held"),
    [
        (int, [_bad]),
        (int, {"k": _bad}),
        (Union[int, str], [_bad]),
        (Union[int, List[_Sub]], [_bad]),
    ],
    ids=["int_list", "int_dict", "int_or_str", "int_or_list"],
)
def test_a_plain_enum_member_whose_value_is_not_a_scalar_is_read_as_that_value(
    annotation, held
):
    value = (
        [factory() for factory in held]
        if isinstance(held, list)
        else {key: factory() for key, factory in held.items()}
    )
    member = enum.Enum("_Plain", {"A": value}).A  # type: ignore[call-overload]
    error = _refused(_field(annotation), {"f": member})
    assert "Input should be" in str(error)


def test_a_plain_enum_with_tuple_values_is_refused_at_its_own_field():
    class _Pairs(enum.Enum):
        A = (1, 2)

    assert "'f'" in str(_refused(_field(_Pairs), {"f": _Pairs.A}))


def test_a_container_valued_member_in_an_any_field_arrives_as_its_value():
    class _Lists(enum.Enum):
        A = [1, 2]

    assert _validated(_field(Any), {"f": _Lists.A}).f == [1, 2]


class _Spy(dict):
    def items(self) -> Any:
        _CALLS.append("items")
        return dict.items(self)

    def __contains__(self, key: object) -> bool:
        _CALLS.append("__contains__")
        return dict.__contains__(self, key)

    def __getitem__(self, key: Any) -> Any:
        _CALLS.append("__getitem__")
        return dict.__getitem__(self, key)


class _Holder(BaseModel):
    s: Any = None


def test_a_replaced_stored_dict_or_extra_dict_is_read_through_dict_itself():
    _CALLS.clear()
    stored = _Holder.model_construct(s=1)
    object.__setattr__(stored, "__dict__", _Spy(s=1))
    extra = _Holder.model_construct(s=1)
    object.__setattr__(extra, "__pydantic_extra__", _Spy(z=1))
    assert _validated(_field(Any), {"f": stored}).f == {"s": 1}
    assert _validated(_field(Any), {"f": extra}).f == {"s": 1, "z": 1}
    assert _CALLS == []


# ITERABLE_SCALARS is derived from pydantic's standard leaf types.

_STANDARD_LEAVES: list[Any] = [
    str,
    bytes,
    int,
    float,
    bool,
    complex,
    decimal.Decimal,
    __import__("fractions").Fraction,
    datetime.date,
    datetime.time,
    datetime.datetime,
    datetime.timedelta,
    uuid.UUID,
    pathlib.Path,
    pathlib.PurePath,
    enum.Enum,
    enum.IntEnum,
    _Mode,
    ipaddress.IPv4Address,
    ipaddress.IPv6Address,
    ipaddress.IPv4Network,
    ipaddress.IPv6Network,
    ipaddress.IPv4Interface,
    ipaddress.IPv6Interface,
    __import__("re").Pattern,
    SecretStr,
    SecretBytes,
]


def _sample(leaf: Any) -> Any:
    samples = {
        str: "a",
        bytes: b"a",
        int: 1,
        float: 1.5,
        bool: True,
        complex: "1+2j",
        decimal.Decimal: "1.5",
        datetime.date: "2026-01-02",
        datetime.time: "12:00:00",
        datetime.datetime: "2026-01-02T12:00:00",
        datetime.timedelta: 5,
        uuid.UUID: str(uuid.UUID(int=7)),
        pathlib.Path: "/a",
        pathlib.PurePath: "/a",
        enum.Enum: None,
        enum.IntEnum: None,
        _Mode: "fast",
        ipaddress.IPv4Address: "10.0.0.1",
        ipaddress.IPv6Address: "::1",
        ipaddress.IPv4Network: "10.0.0.0/8",
        ipaddress.IPv6Network: "::/64",
        ipaddress.IPv4Interface: "10.0.0.1/8",
        ipaddress.IPv6Interface: "::1/64",
        SecretStr: "s",
        SecretBytes: b"s",
    }
    return samples.get(leaf, "1")


def test_the_iterable_scalars_are_exactly_the_registering_leaves_that_validate_to_a_non_text_iterable():
    found = set()
    for leaf in _STANDARD_LEAVES:
        if leaf in (enum.Enum, enum.IntEnum):
            continue
        schema = _field(leaf)
        try:
            input_json_schema(schema)
        except Exception:
            continue
        try:
            value = schema.model_validate({"f": _sample(leaf)}).f
        except ValidationError:
            continue
        kind = type(value)
        if issubclass(kind, (str, bytes)):
            continue
        if any(
            "__iter__" in vars(cls) or "__getitem__" in vars(cls)
            for cls in kind.__mro__
        ):
            found.add(leaf)
    assert found == set(ITERABLE_SCALARS)


def test_a_root_model_that_holds_itself_is_refused():
    class _AnyRoot(RootModel[Any]):
        pass

    root = _AnyRoot.model_construct(root=None)
    object.__getattribute__(root, "__dict__")["root"] = root
    assert "refers to itself" in str(_refused(_field(Any), {"f": root}))


def test_the_wire_dump_of_a_validated_input_is_its_wire_keys():
    model = _validated(_ValidationAlias, {"q": "v"})
    assert input_wire_dump(model) == {"q": "v"}


class _PlainText(enum.Enum):
    A = "abc"


class _PlainNumber(enum.Enum):
    FIVE = 5


class _IntInput(BaseModel):
    n: int


class _StrInput(BaseModel):
    s: str


class _EnumInput(BaseModel):
    e: _PlainText


@pytest.mark.parametrize(
    ("schema", "value", "accepted"),
    [
        (_IntInput, {"n": _PlainText.A}, None),
        (_StrInput, {"s": _PlainNumber.FIVE}, None),
        (_EnumInput, {"e": _PlainText.A}, _PlainText.A),
    ],
    ids=["text_member_into_int", "number_member_into_str", "member_into_its_enum"],
)
def test_a_plain_enum_member_is_validated_as_its_value(schema, value, accepted):
    if accepted is None:
        with pytest.raises(ToolInputValidationError):
            validate_tool_input(schema, value, tool_name="probe")
    else:
        model = validate_tool_input(schema, value, tool_name="probe")
        assert next(iter(model.model_dump().values())) is accepted
