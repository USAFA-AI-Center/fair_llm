"""The input JSON Schema of a tool: what it names, what it refuses, and the key walk over it."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import enum
import pathlib
import sys
import time
import types
import uuid
from typing import (
    Annotated,
    Callable,
    Counter,
    DefaultDict,
    Deque,
    Dict,
    Generator,
    Iterable,
    List,
    Literal,
    NamedTuple,
    Optional,
    OrderedDict,
    Sequence,
    Union,
)

import jsonschema
import pytest
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Json,
    PlainValidator,
    RootModel,
    StringConstraints,
    Tag,
    WithJsonSchema,
    WrapValidator,
    field_validator,
    model_validator,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic.json_schema import Examples, SkipJsonSchema
from typing_extensions import TypedDict

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    input_wire_dump,
    is_json_text,
    resolve_ref,
    undeclared_input_keys,
)
from fairlib.modules.action.tools.registry import ToolRegistry


def _refusal(schema: object) -> str:
    with pytest.raises(ConfigurationError) as caught:
        input_json_schema(schema)
    return str(caught.value)


class _Job(BaseModel):
    cmd: str


class _Jobs(RootModel[List[_Job]]):
    pass


def test_a_root_model_is_refused():
    assert "RootModel" in _refusal(_Jobs)


@pytest.mark.parametrize("schema", [dict, None, "Model", _Job(cmd="a")])
def test_anything_but_a_model_class_is_refused(schema):
    assert "BaseModel subclass" in _refusal(schema)


def test_a_pydantic_dataclass_input_schema_is_refused():
    @pydantic_dataclass
    class _Data:
        x: int

    assert "BaseModel subclass" in _refusal(_Data)


class _TwoAliases(BaseModel):
    a: int = Field(alias="k")
    b: int = Field(alias="k")


class _AliasTakesName(BaseModel):
    a: int = Field(alias="b")
    b: int


@pytest.mark.parametrize(
    ("schema", "spelling"),
    [(_TwoAliases, "k"), (_AliasTakesName, "b")],
)
def test_one_key_read_by_two_fields_is_refused_naming_it(schema, spelling):
    assert f"the key {spelling!r} is read by two fields" in _refusal(schema)


def test_a_field_read_from_a_path_is_refused():
    class _Nested(BaseModel):
        a: int = Field(validation_alias=AliasPath("outer", "inner"))

    class _OneStep(BaseModel):
        a: int = Field(validation_alias=AliasPath("x"))

    assert "_Nested.a reads its value from a path (AliasPath)" in _refusal(_Nested)
    assert "_OneStep.a reads its value from a path (AliasPath)" in _refusal(_OneStep)


class _Choices(BaseModel):
    path: str = Field(validation_alias=AliasChoices("filename", "file"))


class _OneChoice(BaseModel):
    path: str = Field(validation_alias=AliasChoices("filename"))


def test_one_alias_choice_is_the_key_and_several_are_refused():
    assert input_schema_keys(_OneChoice) == ("filename",)
    assert undeclared_input_keys({"filename": "a"}, _OneChoice) == ()
    assert undeclared_input_keys({"path": "a"}, _OneChoice) == ("path",)
    assert "_Choices.path reads its value under several spellings" in _refusal(_Choices)


@pytest.mark.parametrize(
    "config",
    [
        ConfigDict(populate_by_name=True),
        ConfigDict(validate_by_name=True),
        ConfigDict(validate_by_alias=False, validate_by_name=True),
    ],
)
def test_an_alias_under_a_second_spelling_setting_is_refused(config):
    """A field is read under one key: an alias beside name reading, or an alias not read, is refused."""

    class _Both(BaseModel):
        model_config = config

        path: str = Field(alias="file")

    assert "_Both.path has an alias but its class also validates by name" in (
        _refusal(_Both)
    )


def test_name_reading_without_an_alias_is_one_key():
    class _Plain(BaseModel):
        model_config = ConfigDict(validate_by_name=True)

        path: str

    assert input_schema_keys(_Plain) == ("path",)


@dataclasses.dataclass
class _Plain:
    x: int
    y: int = dataclasses.field(default=0, init=False)


class _WithPlain(BaseModel):
    plain: _Plain


def test_a_dataclass_field_with_no_init_argument_is_not_a_key():
    props = input_json_schema(_WithPlain)["$defs"]["_Plain"]["properties"]
    assert list(props) == ["x"]
    assert undeclared_input_keys({"plain": {"x": 1, "y": 2}}, _WithPlain) == (
        "plain.y",
    )


class _Color(str, enum.Enum):
    RED = "red"


class _Size(enum.Enum):
    SMALL = 1


@pytest.mark.parametrize(
    "key_type",
    [
        float,
        bool,
        int | None,
        _Size,
        tuple,
        datetime.date,
        uuid.UUID,
        Annotated[str, AfterValidator(str.lower)],
        Annotated[int, AfterValidator(abs)],
    ],
)
def test_a_map_keyed_by_anything_but_plain_text_or_an_integer_is_refused(key_type):
    class _Map(BaseModel):
        m: Dict[key_type, int]  # type: ignore[valid-type]

    assert "_Map.m is a map whose keys are not plain text or integers" in (
        _refusal(_Map)
    )


def test_a_map_keyed_by_a_literal_of_integers_is_refused():
    """Validation never matches a JSON key (text) with an integer Literal."""

    class _Map(BaseModel):
        m: Dict[Literal[1, 2], int]

    assert "_Map.m is a map keyed by a Literal of integers" in _refusal(_Map)


@pytest.mark.parametrize(
    "key_type",
    [
        Annotated[str, StringConstraints(pattern="^k")],
        Annotated[str, StringConstraints(to_lower=True)],
        Annotated[str, StringConstraints(to_upper=True)],
        Annotated[str, StringConstraints(strip_whitespace=True)],
    ],
)
def test_a_map_whose_keys_validation_matches_or_rewrites_is_refused(key_type):
    class _Map(BaseModel):
        m: Dict[key_type, int]  # type: ignore[valid-type]

    assert "_Map.m is a map whose keys validation matches by a pattern or rewrites" in (
        _refusal(_Map)
    )


@pytest.mark.parametrize(
    "config",
    [
        ConfigDict(str_to_lower=True),
        ConfigDict(str_to_upper=True),
        ConfigDict(str_strip_whitespace=True),
        ConfigDict(coerce_numbers_to_str=True),
    ],
)
def test_a_text_map_under_a_config_that_rewrites_text_is_refused(config):
    class _Map(BaseModel):
        model_config = config

        m: Dict[str, int]

    assert "_Map.m is a map whose keys validation matches by a pattern or rewrites" in (
        _refusal(_Map)
    )


@pytest.mark.parametrize("key_type", [str, _Color, Literal["a", "b"]])
def test_a_map_keyed_by_text_takes_any_key(key_type):
    class _Map(BaseModel):
        m: Dict[key_type, int]  # type: ignore[valid-type]

    names = input_json_schema(_Map)["properties"]["m"].get("propertyNames", {})
    assert "pattern" not in names
    assert undeclared_input_keys({"m": {"anything": 1}}, _Map) == ()


class _IntMap(BaseModel):
    m: Dict[int, _Job]


class _Rank(enum.IntEnum):
    FIRST = 1
    SECOND = 2


class _RankMap(BaseModel):
    m: Dict[_Rank, int]


def test_an_int_enum_keyed_map_is_an_integer_keyed_map():
    schema = input_json_schema(_RankMap)
    assert schema["properties"]["m"]["propertyNames"] == {
        "pattern": "^-?(0|[1-9][0-9]*)$"
    }
    assert undeclared_input_keys({"m": {"1": 1, "2": 2}}, _RankMap) == ()
    assert undeclared_input_keys({"m": {"01": 1}}, _RankMap) == ("m.01",)
    _RankMap.model_validate({"m": {"1": 1, "2": 2}})


def test_an_integer_keyed_map_takes_each_plain_integer_once():
    assert input_json_schema(_IntMap)["properties"]["m"]["propertyNames"] == {
        "pattern": "^-?(0|[1-9][0-9]*)$"
    }
    clean = {
        "m": {
            "1": {"cmd": "a"},
            "-20": {"cmd": "b"},
            "0": {"cmd": "c"},
            3: {"cmd": "d"},
        }
    }
    assert undeclared_input_keys(clean, _IntMap) == ()
    _IntMap.model_validate(clean)
    refused = {
        "m": {
            "01": {"cmd": "a"},
            "+1": {"cmd": "b"},
            " 2": {"cmd": "c"},
            "x": {"cmd": "d"},
        }
    }
    assert undeclared_input_keys(refused, _IntMap) == ("m.01", "m.+1", "m. 2", "m.x")
    assert undeclared_input_keys(
        {"m": {1: {"cmd": "a"}, "1": {"cmd": "b"}}}, _IntMap
    ) == ("m.1",)
    assert undeclared_input_keys({"m": {"5": {"cmd": "a", "sudo": 1}}}, _IntMap) == (
        "m.5.sudo",
    )


def test_a_type_pydantic_has_no_json_schema_for_is_refused():
    class _Call(BaseModel):
        hook: Callable[[], None]

    assert "has no JSON Schema pydantic can generate" in _refusal(_Call)


def test_a_reference_outside_the_schema_is_refused_as_a_custom_schema_hook():
    """Only a custom JSON Schema hook could write such a reference, and the grammar refuses the hook."""

    class _Outside(BaseModel):
        x: Annotated[int, WithJsonSchema({"$ref": "https://example.com/x.json"})]

    assert "_Outside.x has a custom JSON Schema annotation" in _refusal(_Outside)


def test_a_definition_that_only_refers_to_itself_is_refused_as_a_custom_schema_hook():
    """Pydantic never generates a bare-reference cycle; only hooks could, and they are refused."""

    class _Loop(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}
            }
        )

        x: int

    assert "_Loop has a json_schema_extra that is callable or sets a structural" in (
        _refusal(_Loop)
    )


def test_the_schema_is_a_copy_the_caller_may_change():
    schema = input_json_schema(_Job)
    schema["properties"].clear()
    assert input_schema_keys(_Job) == ("cmd",)


class _Node(BaseModel):
    name: str
    child: Optional["_Node"] = None


def test_a_deep_input_is_walked_under_a_small_recursion_limit():
    given: dict = {"name": "leaf", "junk": 1}
    for level in range(150):
        given = {"name": f"n{level}", "child": given}
    input_json_schema(_Node)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(80)
    try:
        refused = undeclared_input_keys(given, _Node)
    finally:
        sys.setrecursionlimit(limit)
    assert refused == (".".join(["child"] * 150 + ["junk"]),)


def test_a_dict_that_holds_itself_is_walked_once():
    given: dict = {"name": "loop"}
    given["child"] = given
    assert undeclared_input_keys(given, _Node) == ()
    given["junk"] = 1
    # The key is reached at the top and again through the dict's own child.
    assert "junk" in undeclared_input_keys(given, _Node)


class _Left(BaseModel):
    tag: str
    next: Optional[Union["_Left", "_Right"]] = None


class _Right(BaseModel):
    tag: str
    next: Optional[Union["_Left", "_Right"]] = None


_Left.model_rebuild()


def test_nested_unions_are_walked_without_repeating_work():
    """Every depth is a union of two members that both take the value, which a naive walk doubles per level."""
    given: dict = {"tag": "leaf", "junk": 1}
    for _ in range(255):
        given = {"tag": "t", "next": given}
    started = time.monotonic()
    refused = undeclared_input_keys(given, _Left)
    assert time.monotonic() - started < 5
    assert refused == (".".join(["next"] * 255 + ["junk"]),)


class _Hostile:
    def __str__(self) -> str:
        raise RuntimeError("no text")

    def __hash__(self) -> int:
        return 1


def test_a_key_that_is_not_text_is_named_by_its_type():
    assert undeclared_input_keys({"cmd": "a", _Hostile(): 1}, _Job) == (
        "<_Hostile key>",
    )


class _Cfg(BaseModel):
    x: int


class _JsonInput(BaseModel):
    cfg: Json[_Cfg]


def test_a_json_text_field_is_decoded_and_its_keys_compared():
    assert undeclared_input_keys({"cfg": '{"x": 1}'}, _JsonInput) == ()
    assert undeclared_input_keys({"cfg": '{"x": 1, "junk": 2}'}, _JsonInput) == (
        "cfg.junk",
    )
    # Text the decoder refuses is refused at the field; text that is not
    # JSON at all is left to validation, which refuses it too.
    assert undeclared_input_keys({"cfg": '{"x": 1, "x": 2}'}, _JsonInput) == ("cfg",)
    assert undeclared_input_keys({"cfg": "not json"}, _JsonInput) == ()


class _A(BaseModel):
    kind: Literal["a"]
    x: int


class _B(BaseModel):
    kind: Literal["b"]
    y: int


class _Unions(BaseModel):
    tagged: Annotated[Union[_A, _B], Field(discriminator="kind")] = None  # type: ignore[assignment]
    plain: Union[_A, _B, None] = None


def test_a_discriminated_union_reads_the_member_its_tag_names():
    assert undeclared_input_keys({"tagged": {"kind": "a", "x": 1}}, _Unions) == ()
    assert undeclared_input_keys(
        {"tagged": {"kind": "a", "x": 1, "y": 2}}, _Unions
    ) == ("tagged.y",)


class _WideA(BaseModel):
    kind: Literal["a", "b"]
    x: int = 0


class _WideC(BaseModel):
    kind: Literal["c", "d"]


class _WideTags(BaseModel):
    op: Annotated[Union[_WideA, _WideC], Field(discriminator="kind")]


def test_a_tag_with_several_values_reads_the_member_it_maps_to():
    """No member is ruled out by a constant here, so only the tag mapping reads x as the member's."""
    assert undeclared_input_keys({"op": {"kind": "a", "x": 1}}, _WideTags) == ()
    assert undeclared_input_keys({"op": {"kind": "d", "x": 1}}, _WideTags) == ("op.x",)
    _WideTags.model_validate({"op": {"kind": "a", "x": 1}})


def test_a_plain_union_rules_out_a_member_by_its_constant_and_required_keys():
    assert undeclared_input_keys({"plain": {"kind": "b", "y": 1}}, _Unions) == ()
    assert undeclared_input_keys({"plain": {"kind": "a", "x": 1, "y": 2}}, _Unions) == (
        "plain.y",
    )


def test_when_no_union_member_remains_every_member_of_the_type_is_read():
    refused = undeclared_input_keys({"plain": {"kind": "c", "z": 1}}, _Unions)
    assert set(refused) == {"plain.z"}


def test_a_model_that_refers_to_itself_has_its_properties_at_the_top():
    schema = input_json_schema(_Node)
    assert list(schema["properties"]) == ["name", "child"]
    assert schema["required"] == ["name"]
    assert "$ref" not in schema


# The tool input grammar: each construct outside it is refused at
# register_tool, naming the class, the field and the construct.


def _same(value: object) -> object:
    return value


class _Item(BaseModel):
    n: int


class _Pair(NamedTuple):
    item: _Item


_PairTuple = collections.namedtuple("_PairTuple", ["item"])


class _Config(TypedDict):
    a: int


@dataclasses.dataclass
class _Plain2:
    a: int


class _Lower(BaseModel):
    d2: _Plain2
    t2: _Config


class _TwoExtras(BaseModel):
    model_config = ConfigDict(extra="allow")

    d: _Plain2
    t: _Config
    inner: _Lower


class _OwnInit(BaseModel):
    x: int

    def __init__(self, **data: object) -> None:
        super().__init__(**data)


class _BeforeModel(BaseModel):
    items: List[_Item]

    @model_validator(mode="before")
    @classmethod
    def _before(cls, value: object) -> object:
        return value


class _WrapModel(BaseModel):
    items: List[_Item]

    @model_validator(mode="wrap")
    @classmethod
    def _wrap(cls, value: object, handler: Callable[[object], object]) -> object:
        return handler(value)


class _BeforeField(BaseModel):
    items: List[_Item]

    @field_validator("items", mode="before")
    @classmethod
    def _before(cls, value: object) -> object:
        return value


class _OwnJsonSchema(BaseModel):
    x: int

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):  # type: ignore[no-untyped-def]
        return handler(core_schema)


class _Holder(BaseModel):
    inner: _OwnJsonSchema


class _AliasedConfig(TypedDict):
    a: Annotated[int, Field(alias="b")]


def _named(name: str, **fields: object) -> type[BaseModel]:
    from pydantic import create_model

    return create_model(name, **fields)  # type: ignore[call-overload]


def _tag_of(value: object) -> str:
    return "a"


_REFUSED_CONSTRUCTS = [
    (_named("_NT", p=(_Pair, ...)), "_NT.p is a NamedTuple"),
    (_named("_NTc", p=(_PairTuple, ...)), "_NTc.p is a NamedTuple"),
    (_named("_It", t=(Iterable[_Item], ...)), "_It.t is an Iterable"),
    (_named("_Gen", t=(Generator[_Item, None, None], ...)), "_Gen.t is an Iterable"),
    (_named("_Sq", t=(Sequence[_Item], ...)), "_Sq.t is an abstract or custom"),
    (_named("_Od", t=(OrderedDict[str, _Item], ...)), "_Od.t is an abstract"),
    (_named("_Dd", t=(DefaultDict[str, int], ...)), "_Dd.t is an abstract"),
    (_named("_Ct", t=(Counter[str], ...)), "_Ct.t is an abstract"),
    (
        _named("_Bv", t=(Annotated[List[_Item], BeforeValidator(_same)], ...)),
        "_Bv.t has a validator that runs before",
    ),
    (
        _named(
            "_Wv",
            t=(Annotated[List[_Item], WrapValidator(lambda v, h: h(v))], ...),
        ),
        "_Wv.t has a validator that runs around",
    ),
    (_BeforeField, "_BeforeField.items has a validator that runs before"),
    (_BeforeModel, "_BeforeModel has a class validator that runs before"),
    (_WrapModel, "_WrapModel has a validator that runs around"),
    (
        _named("_Pv", t=(Annotated[str, PlainValidator(str)], ...)),
        "_Pv.t has a plain validator",
    ),
    (
        _named(
            "_Js",
            t=(Annotated[str, BeforeValidator(_same, json_schema_input_type=int)], ...),
        ),
        "_Js.t has a validator that declares its own JSON Schema input",
    ),
    (_TwoExtras, "is validated under two extra settings"),
    (_OwnInit, "_OwnInit defines its own __init__"),
    (
        _named(
            "_Cd",
            op=(
                Annotated[
                    Union[Annotated[_Item, Tag("a")], Annotated[_Job, Tag("b")]],
                    Discriminator(_tag_of),
                ],
                ...,
            ),
        ),
        "_Cd.op has a discriminator that is not a field",
    ),
    (_named("_Wj", t=(Annotated[int, WithJsonSchema({})], ...)), "_Wj.t has a custom"),
    (
        _named("_Sk", t=(Annotated[int, SkipJsonSchema()], 0)),
        "_Sk.t has a custom JSON Schema annotation",
    ),
    (
        _named("_Ex", t=(Annotated[int, Examples([1])], ...)),
        "_Ex.t has a custom JSON Schema annotation",
    ),
    (_Holder, "_OwnJsonSchema has a custom JSON Schema hook"),
    (
        _named("_Xc", t=(int, Field(json_schema_extra=lambda s: None))),
        "_Xc.t has a json_schema_extra",
    ),
    (
        _named("_Xs", t=(int, Field(json_schema_extra={"type": "string"}))),
        "_Xs.t has a json_schema_extra",
    ),
    (_named("_Ta", t=(_AliasedConfig, ...)), "_AliasedConfig.a is a TypedDict field"),
]


@pytest.mark.parametrize(
    ("schema", "named"),
    _REFUSED_CONSTRUCTS,
    ids=[schema.__name__ for schema, _ in _REFUSED_CONSTRUCTS],
)
def test_a_construct_outside_the_grammar_is_refused_at_registration(schema, named):
    class _Tool(AbstractTool):
        name = "shaped"
        description = "Takes a shaped input."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: BaseModel) -> TextResult:
            return TextResult(result="ok")

    with pytest.raises(ConfigurationError) as caught:
        ToolRegistry().register_tool(_Tool())
    assert str(caught.value).startswith("Tool 'shaped' input_schema is refused: ")
    assert named in str(caught.value)


class _Leaves(BaseModel):
    """Leaf values take any validator but a plain one, and need no JSON Schema of their own."""

    text: Annotated[str, BeforeValidator(_same), AfterValidator(_same)]
    when: datetime.date
    where: pathlib.Path
    size: Annotated[int, Field(ge=0, description="A size.", examples=[1])]
    items: Annotated[List[_Item], AfterValidator(_same)]
    ring: Deque[_Item]
    kept: Dict[str, int] = Field(default_factory=dict)


def test_leaves_with_validators_and_after_validated_containers_are_accepted():
    assert input_schema_keys(_Leaves) == (
        "text",
        "when",
        "where",
        "size",
        "items",
        "ring",
        "kept",
    )


# The published schema is standard JSON Schema.


class _Sub(BaseModel):
    x: int = 0


class _Closed(BaseModel):
    query: str
    sub: _Sub
    tags: List[_Sub] = []


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")

    query: str


def test_every_object_level_states_additional_properties():
    closed = input_json_schema(_Closed)
    assert closed["additionalProperties"] is False
    assert closed["$defs"]["_Sub"]["additionalProperties"] is False
    assert input_json_schema(_Open)["additionalProperties"] is True


def test_a_standard_validator_refuses_what_the_check_refuses():
    given = {"query": "q", "sub": {"x": 1, "y": 2}, "z": 1}
    assert undeclared_input_keys(given, _Closed) == ("z", "sub.y")
    validator = jsonschema.Draft202012Validator(input_json_schema(_Closed))
    assert not validator.is_valid(given)
    assert validator.is_valid({"query": "q", "sub": {"x": 1}})
    assert jsonschema.Draft202012Validator(input_json_schema(_Open)).is_valid(
        {"query": "q", "other": 1}
    )


def test_an_integer_keyed_map_is_valid_standard_json_schema():
    schema = input_json_schema(_IntMap)
    validator = jsonschema.Draft202012Validator(schema)
    assert validator.is_valid({"m": {"1": {"cmd": "a"}, "-2": {"cmd": "b"}}})
    assert not validator.is_valid({"m": {"01": {"cmd": "a"}}})


class _Extras(BaseModel):
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: Dict[str, _Sub]

    query: str


def test_typed_extra_keys_are_read_against_their_schema():
    assert input_json_schema(_Extras)["additionalProperties"] == {
        "$ref": "#/$defs/_Sub"
    }
    assert undeclared_input_keys({"query": "q", "other": {"x": 1}}, _Extras) == ()
    assert undeclared_input_keys(
        {"query": "q", "other": {"x": 1, "zz": 2}}, _Extras
    ) == ("other.zz",)


# Where the schema takes no object, an object's keys are refused.


class _Scalars(BaseModel):
    text: str
    maybe: Optional[int] = None
    either: Union[int, str] = 0
    pick: Literal["a", "b"] = "a"


@pytest.mark.parametrize(
    ("given", "refused"),
    [
        ({"text": {"k": 1}}, ("text.k",)),
        ({"text": "t", "maybe": {"k": 1}}, ("maybe.k",)),
        ({"text": "t", "either": {"k": 1, "j": 2}}, ("either.k", "either.j")),
        ({"text": "t", "pick": {"k": 1}}, ("pick.k",)),
        ({"text": ["a", {"k": 1}]}, ("text.1.k",)),
        ({"text": "t", "either": [[{"k": 1}]]}, ("either.0.0.k",)),
    ],
)
def test_an_object_where_the_schema_takes_a_scalar_has_its_keys_refused(given, refused):
    assert undeclared_input_keys(given, _Scalars) == refused


def _generated():  # type: ignore[no-untyped-def]
    yield {"x": 1}


@pytest.mark.parametrize(
    ("given", "refused"),
    [
        ({"query": "q", "sub": types.MappingProxyType({"x": 1})}, "sub"),
        ({"query": "q", "sub": collections.UserDict(x=1)}, "sub"),
        ({"query": "q", "sub": {"x": 1}, "tags": _generated()}, "tags"),
        ({"query": "q", "sub": _Sub(x=1)}, "sub"),
    ],
)
def test_a_container_that_is_not_json_data_is_refused_never_passed_unread(
    given, refused
):
    paths = undeclared_input_keys(given, _Closed)
    assert len(paths) == 1
    assert paths[0].startswith(f"{refused}.<")
    assert paths[0].endswith(" value>")


def test_a_top_level_mapping_proxy_is_refused():
    assert undeclared_input_keys(types.MappingProxyType({"query": "q"}), _Closed) == (
        "<mappingproxy value>",
    )


# The shared readers.


def test_resolve_ref_follows_a_local_reference_and_names_it():
    defs = {"A": {"$ref": "#/$defs/B"}, "B": {"type": "integer"}}
    assert resolve_ref({"$ref": "#/$defs/A"}, defs) == ({"type": "integer"}, "B")
    assert resolve_ref({"type": "string"}, defs) == ({"type": "string"}, None)
    assert resolve_ref({"$ref": "https://example.com/x"}, defs) == (None, None)


def test_is_json_text_and_the_required_keys():
    schema = input_json_schema(_JsonInput)
    assert is_json_text(schema["properties"]["cfg"])
    assert input_schema_required(_JsonInput) == ("cfg",)
    assert input_schema_required(_Closed) == ("query", "sub")


class _Wire(BaseModel):
    query: str = Field(validation_alias="q")
    cfg: Json[_Cfg]
    ring: Deque[_Sub] = Field(default_factory=collections.deque)
    extra_kind: Optional[_Color] = None


def test_the_wire_dump_writes_every_key_as_validation_reads_it():
    value = _Wire.model_validate({"q": "hi", "cfg": '{"x": 1}', "ring": [{"x": 2}]})
    dumped = input_wire_dump(value)
    assert dumped == {
        "q": "hi",
        "cfg": '{"x": 1}',
        "ring": [{"x": 2}],
        "extra_kind": None,
    }
    assert undeclared_input_keys(dumped, _Wire) == ()
    assert _Wire.model_validate(dumped) == value
