# tests/core/test_tool_input_schema.py
"""The input JSON Schema of a tool: what it names, what it refuses, and what validation refuses against it."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import enum
import pathlib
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
    ModelWrapValidatorHandler,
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

from fairlib.core.errors import ConfigurationError, ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    input_schema_required,
    input_wire_dump,
    is_json_text,
    resolve_ref,
    validate_tool_input,
)
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext


def _refusal(schema: object) -> str:
    with pytest.raises(ConfigurationError) as caught:
        input_json_schema(schema)
    return str(caught.value)


def _verdict(schema: type[BaseModel], given: object) -> str:
    """The refusal validate_tool_input gives, or the empty string when it accepts."""
    try:
        validate_tool_input(schema, given, tool_name="shaped")
    except ToolInputValidationError as exc:
        return str(exc)
    return ""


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
    assert _verdict(_OneChoice, {"filename": "a"}) == ""
    assert "does not declare: 'path'" in _verdict(_OneChoice, {"path": "a"})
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
    assert "does not declare: 'plain.y'" in _verdict(
        _WithPlain, {"plain": {"x": 1, "y": 2}}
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
        m: Dict[key_type, int]  # pyright: ignore[reportInvalidTypeForm]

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
        m: Dict[key_type, int]  # pyright: ignore[reportInvalidTypeForm]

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
        m: Dict[key_type, int]  # pyright: ignore[reportInvalidTypeForm]

    names = input_json_schema(_Map)["properties"]["m"].get("propertyNames", {})
    assert "pattern" not in names
    # A map's key is never undeclared; a key the key type refuses is
    # pydantic's own refusal of that key.
    assert "does not declare" not in _verdict(_Map, {"m": {"anything": 1}})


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
    assert _verdict(_RankMap, {"m": {"1": 1, "2": 2}}) == ""
    assert "'01' is not an integer in plain form" in _verdict(
        _RankMap, {"m": {"01": 1}}
    )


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
    assert _verdict(_IntMap, clean) == ""
    # Validation reads each of these as an integer, so they are refused
    # before two keys could name one entry.
    for key in ("01", "+1", " 2", "x"):
        assert "not an integer in plain form" in _verdict(
            _IntMap, {"m": {key: {"cmd": "a"}}}
        )
    assert "names an integer another key names" in _verdict(
        _IntMap, {"m": {1: {"cmd": "a"}, "1": {"cmd": "b"}}}
    )
    assert "'m.5.sudo'" in _verdict(_IntMap, {"m": {"5": {"cmd": "a", "sudo": 1}}})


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

    assert "_Loop has a json_schema_extra that is callable or sets a keyword" in (
        _refusal(_Loop)
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"title": "T"},
        {"description": "d"},
        {"examples": [1]},
        {"x-ui-widget": "slider"},
    ],
)
def test_a_json_schema_extra_of_annotations_is_published(extra):
    schema = input_json_schema(_named("_Note", t=(int, Field(json_schema_extra=extra))))
    assert schema["properties"]["t"].items() >= extra.items()


@pytest.mark.parametrize(
    "extra",
    [
        {"contains": {"type": "integer"}},
        {"minContains": 1},
        {"dependentRequired": {"a": ["b"]}},
        {"unevaluatedItems": False},
        {"minimum": 3},
        {"pattern": "a+"},
        {"type": "string"},
        lambda schema: None,
    ],
)
@pytest.mark.parametrize("level", ["field", "model"])
def test_a_json_schema_extra_validation_does_not_read_is_refused(extra, level):
    if level == "field":
        schema = _named("_Unread", t=(int, Field(json_schema_extra=extra)))
    else:
        config = ConfigDict(json_schema_extra=extra)
        schema = _named("_Unread", __config__=config, t=(int, ...))
    assert (
        "has a json_schema_extra that is callable or sets a keyword validation "
        "does not read; declare it on the field (Field(ge=...), a type) or "
        "describe it with Field(description=...)"
    ) in _refusal(schema)


def test_the_schema_is_a_copy_the_caller_may_change():
    schema = input_json_schema(_Job)
    schema["properties"].clear()
    assert input_schema_keys(_Job) == ("cmd",)


class _Node(BaseModel):
    name: str
    child: Optional["_Node"] = None


def test_a_dict_that_holds_itself_is_refused_typed():
    given: dict = {"name": "loop"}
    given["child"] = given
    assert "nests deeper than 256 levels or refers to itself" in _verdict(_Node, given)


class _Left(BaseModel):
    tag: str
    next: Optional[Union["_Left", "_Right"]] = None


class _Right(BaseModel):
    tag: str
    next: Optional[Union["_Left", "_Right"]] = None


_Left.model_rebuild()


class _Hostile:
    def __str__(self) -> str:
        raise RuntimeError("no text")

    def __hash__(self) -> int:
        return 1


def test_a_key_that_is_not_text_is_refused_by_its_type():
    assert "a _Hostile dict key is not a JSON key" in _verdict(
        _Job, {"cmd": "a", _Hostile(): 1}
    )


class _Cfg(BaseModel):
    x: int


class _JsonInput(BaseModel):
    cfg: Json[_Cfg]


def test_a_json_text_field_is_decoded_and_its_keys_compared():
    assert _verdict(_JsonInput, {"cfg": '{"x": 1}'}) == ""
    assert "'cfg.junk'" in _verdict(_JsonInput, {"cfg": '{"x": 1, "junk": 2}'})
    # The text is read like any JSON text of a tool input, so a repeated
    # key, or text that is not JSON at all, is refused.
    assert "repeats the key 'x'" in _verdict(_JsonInput, {"cfg": '{"x": 1, "x": 2}'})
    assert "not one JSON" in _verdict(_JsonInput, {"cfg": "not json"})


class _A(BaseModel):
    kind: Literal["a"]
    x: int


class _B(BaseModel):
    kind: Literal["b"]
    y: int


class _Unions(BaseModel):
    tagged: Annotated[Union[_A, _B], Field(discriminator="kind")] = None  # pyright: ignore[reportAssignmentType]
    plain: Union[_A, _B, None] = None


def test_a_discriminated_union_reads_the_member_its_tag_names():
    assert _verdict(_Unions, {"tagged": {"kind": "a", "x": 1}}) == ""
    assert "'tagged.y'" in _verdict(_Unions, {"tagged": {"kind": "a", "x": 1, "y": 2}})


class _WideA(BaseModel):
    kind: Literal["a", "b"]
    x: int = 0


class _WideC(BaseModel):
    kind: Literal["c", "d"]


class _WideTags(BaseModel):
    op: Annotated[Union[_WideA, _WideC], Field(discriminator="kind")]


def test_a_tag_with_several_values_reads_the_member_it_maps_to():
    """The tag names the member, and the member's own keys are the ones it takes."""
    assert _verdict(_WideTags, {"op": {"kind": "a", "x": 1}}) == ""
    assert "'op.x'" in _verdict(_WideTags, {"op": {"kind": "d", "x": 1}})


def test_a_plain_union_reports_the_member_with_the_fewest_errors():
    assert _verdict(_Unions, {"plain": {"kind": "b", "y": 1}}) == ""
    message = _verdict(_Unions, {"plain": {"kind": "a", "x": 1, "y": 2}})
    assert "'plain.y'" in message
    assert "'plain.x'" not in message


def test_when_union_members_tie_each_one_is_read():
    message = _verdict(_Unions, {"plain": {"kind": "c", "z": 1}})
    assert "'plain.z'" in message
    assert message.count("'plain.z'") == 1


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
    def _wrap(
        cls, value: object, handler: ModelWrapValidatorHandler[_WrapModel]
    ) -> _WrapModel:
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
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        return handler(core_schema)


class _Holder(BaseModel):
    inner: _OwnJsonSchema


class _AliasedConfig(TypedDict):
    a: Annotated[int, Field(alias="b")]


def _named(name: str, **fields: object) -> type[BaseModel]:
    from pydantic import create_model

    return create_model(name, **fields)  # pyright: ignore[reportArgumentType, reportCallIssue]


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
    (_TwoExtras, "declares no extra setting of its own (forbid or allow)"),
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
        _named("_Sk", t=(Annotated[int, SkipJsonSchema()], 0)),  # pyright: ignore[reportCallIssue]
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

        async def acall(
            self, tool_input: BaseModel, context: ToolCallContext
        ) -> TextResult:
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
    assert "'sub.y', 'z'" in _verdict(_Closed, given)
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


class _ClosedSub(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: int = 0


class _Extras(BaseModel):
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: Dict[str, _ClosedSub]  # pyright: ignore[reportIncompatibleVariableOverride]

    query: str


def test_typed_extra_keys_are_read_against_their_schema():
    assert input_json_schema(_Extras)["additionalProperties"] == {
        "$ref": "#/$defs/_ClosedSub"
    }
    assert _verdict(_Extras, {"query": "q", "other": {"x": 1}}) == ""
    assert "'other.zz'" in _verdict(_Extras, {"query": "q", "other": {"x": 1, "zz": 2}})


# Where the schema takes no object, pydantic refuses the object at its field.


class _Scalars(BaseModel):
    text: str
    maybe: Optional[int] = None
    either: Union[int, str] = 0
    pick: Literal["a", "b"] = "a"


@pytest.mark.parametrize(
    ("given", "field"),
    [
        ({"text": {"k": 1}}, "text"),
        ({"text": "t", "maybe": {"k": 1}}, "maybe"),
        ({"text": "t", "either": {"k": 1, "j": 2}}, "either"),
        ({"text": "t", "pick": {"k": 1}}, "pick"),
        ({"text": ["a", {"k": 1}]}, "text"),
        ({"text": "t", "either": [[{"k": 1}]]}, "either"),
    ],
)
def test_an_object_where_the_schema_takes_a_scalar_is_refused_at_its_field(
    given, field
):
    message = _verdict(_Scalars, given)
    assert f"'{field}': Input should be" in message
    assert ".k'" not in message


def _generated():
    yield {"x": 1}


@pytest.mark.parametrize(
    ("given", "refused"),
    [
        ({"query": "q", "sub": types.MappingProxyType({"x": 1})}, "mappingproxy"),
        ({"query": "q", "sub": collections.UserDict(x=1)}, "UserDict"),
        ({"query": "q", "sub": {"x": 1}, "tags": _generated()}, "generator"),
        ({"query": "q", "sub": _Sub(x=1)}, None),
    ],
)
def test_a_container_outside_the_input_language_is_refused_and_a_valid_instance_is_read(
    given, refused
):
    message = _verdict(_Closed, given)
    if refused is None:
        assert message == ""
    else:
        assert f"a {refused} value is not a JSON container" in message


def test_a_top_level_mapping_proxy_is_refused():
    assert "a mappingproxy value is not a JSON container" in _verdict(
        _Closed, types.MappingProxyType({"query": "q"})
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
    assert validate_tool_input(_Wire, dumped, tool_name="shaped") == value


# A schema that declares extra="allow" at a level is validated with its
# declared configuration, so every model, TypedDict and dataclass level of
# it declares extra, or registration refuses the level that does not.


class _OpenParentConfig(TypedDict):
    a: int


@dataclasses.dataclass
class _OpenParentData:
    a: int


@pydantic_dataclass
class _OpenParentPydanticData:
    a: int


class _OpenParentModel(BaseModel):
    a: int


class _IgnoringModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    a: int


@pytest.mark.parametrize(
    ("level", "named"),
    [
        (_OpenParentModel, "_OpenParentModel declares no extra setting"),
        (_OpenParentConfig, "_OpenParentConfig declares no extra setting"),
        (_OpenParentData, "_OpenParentData declares no extra setting"),
        (_OpenParentPydanticData, "_OpenParentPydanticData declares no extra setting"),
        (_IgnoringModel, "_IgnoringModel declares no extra setting"),
    ],
    ids=["model", "typed_dict", "dataclass", "pydantic_dataclass", "declared_ignore"],
)
def test_a_level_without_its_own_extra_under_an_allow_schema_is_refused_by_name(
    level, named
):
    open_parent = _named("_OpenParent", inner=(level, ...))
    open_parent.model_config["extra"] = "allow"
    open_parent.model_rebuild(force=True)
    assert named in _refusal(open_parent)


def test_a_schema_that_declares_every_level_registers_with_its_declared_config():
    @pydantic_dataclass(config=ConfigDict(extra="forbid"))
    class _ClosedData:
        a: int

    class _ClosedConfig(TypedDict):
        __pydantic_config__ = ConfigDict(extra="forbid")  # pyright: ignore[reportGeneralTypeIssues]
        b: int

    class _Declared(BaseModel):
        model_config = ConfigDict(extra="allow")

        data: _ClosedData
        config: _ClosedConfig
        sub: _ClosedSub

    schema = input_json_schema(_Declared)
    assert schema["additionalProperties"] is True
    for name in ("_ClosedData", "_ClosedConfig", "_ClosedSub"):
        assert schema["$defs"][name]["additionalProperties"] is False
    given = {"data": {"a": 1}, "config": {"b": 2}, "sub": {"x": 1}, "other": 3}
    assert validate_tool_input(_Declared, given, tool_name="shaped").other == 3  # pyright: ignore[reportAttributeAccessIssue]
    assert "'sub.junk'" in _verdict(_Declared, {**given, "sub": {"x": 1, "junk": 2}})


class _ReadsAttributes(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    x: int


def test_a_level_that_reads_object_attributes_is_refused_at_registration():
    holder = _named("_HoldsAttributes", inner=(_ReadsAttributes, ...))
    assert "_ReadsAttributes reads object attributes (from_attributes=True)" in (
        _refusal(holder)
    )


# Shapes no model JSON can satisfy in bounded time or at all.


class _RecA(BaseModel):
    kind: Literal["a"] = "a"
    children: List[Union[_RecA, _RecB]] = []


class _RecB(BaseModel):
    kind: Literal["b"] = "b"
    children: List[Union[_RecA, _RecB]] = []


class _UntaggedTree(BaseModel):
    tree: Union[_RecA, _RecB]


class _TagA(BaseModel):
    kind: Literal["a"] = "a"
    children: List[Annotated[Union[_TagA, _TagB], Field(discriminator="kind")]] = []


class _TagB(BaseModel):
    kind: Literal["b"] = "b"
    children: List[Annotated[Union[_TagA, _TagB], Field(discriminator="kind")]] = []


class _TaggedTree(BaseModel):
    tree: Annotated[Union[_TagA, _TagB], Field(discriminator="kind")]


class _TopTaggedTree(BaseModel):
    tree: Annotated[Union[_RecA, _RecB], Field(discriminator="kind")]


class _LinkedNode(BaseModel):
    value: int
    next: Optional[_LinkedNode] = None


class _LinkedInput(BaseModel):
    head: _LinkedNode


for _model in (_RecA, _RecB, _TagA, _TagB, _LinkedNode):
    _model.model_rebuild()


@pytest.mark.parametrize(
    "schema", [_UntaggedTree, _TopTaggedTree], ids=["untagged", "tagged_top_only"]
)
def test_an_undiscriminated_recursive_union_is_refused(schema):
    refusal = _refusal(schema)
    assert "Field(discriminator=" in refusal
    assert "children" in refusal


def test_a_linear_or_tagged_recursion_registers():
    assert input_json_schema(_LinkedInput)
    assert input_json_schema(_TaggedTree)


def test_a_deep_tagged_recursive_input_validates_in_bounded_time():
    import time

    tree: dict = {"kind": "a", "children": []}
    for depth in range(63):
        tree = {"kind": "b" if depth % 2 else "a", "children": [tree]}
    started = time.perf_counter()
    validate_tool_input(_TaggedTree, {"tree": tree}, tool_name="deep")
    assert time.perf_counter() - started < 0.1


class _PlainStr(enum.Enum):
    A = "abc"


class _PlainInt(enum.Enum):
    A = 5


class _MixStr(str, enum.Enum):
    A = "abc"


class _MixInt(int, enum.Enum):
    A = 5


class _Str(enum.StrEnum):
    A = "abc"


class _Int(enum.IntEnum):
    A = 5


class _Flags(enum.Flag):
    A = 1


class _IntFlags(enum.IntFlag):
    A = 1


_ENUM_KINDS = {
    "plain_str": _PlainStr,
    "plain_int": _PlainInt,
    "str_mixin": _MixStr,
    "int_mixin": _MixInt,
    "str_enum": _Str,
    "int_enum": _Int,
    "flag": _Flags,
    "int_flag": _IntFlags,
}


@pytest.mark.parametrize("kind", sorted(_ENUM_KINDS))
def test_a_strict_enum_field_is_refused_at_registration(kind):
    member_type = _ENUM_KINDS[kind]
    schema = type(
        f"_Strict_{kind}",
        (BaseModel,),
        {
            "__annotations__": {"v": member_type},
            "v": Field(strict=True),
        },
    )
    refusal = _refusal(schema)
    assert ".v " in refusal
    assert "strict" in refusal


def test_a_strict_model_config_with_an_enum_field_is_refused():
    class _StrictConfig(BaseModel):
        model_config = ConfigDict(strict=True)
        v: _MixStr

    refusal = _refusal(_StrictConfig)
    assert "_StrictConfig.v" in refusal
    assert "strict" in refusal


@pytest.mark.parametrize("member", [_PlainStr.A, _Flags.A], ids=["plain", "flag"])
def test_a_literal_or_tag_of_a_non_scalar_member_is_refused(member):
    schema = type(
        "_LiteralOfMember",
        (BaseModel,),
        {"__annotations__": {"v": Literal[member]}},
    )
    refusal = _refusal(schema)
    assert "_LiteralOfMember.v" in refusal
    assert "Literal" in refusal


@pytest.mark.parametrize(
    ("member", "text"),
    [
        (_MixStr.A, '"abc"'),
        (_MixInt.A, "5"),
        (_Str.A, '"abc"'),
        (_Int.A, "5"),
        (_IntFlags.A, "1"),
    ],
    ids=["str_mixin", "int_mixin", "str_enum", "int_enum", "int_flag"],
)
def test_a_literal_of_a_mixin_member_registers_and_validates_json(member, text):
    schema = type(
        "_LiteralOfMixin",
        (BaseModel,),
        {"__annotations__": {"v": Literal[member]}},
    )
    assert input_json_schema(schema)
    model = validate_tool_input(schema, '{"v": ' + text + "}", tool_name="mixin")
    assert model.v == member  # pyright: ignore[reportAttributeAccessIssue]


# UnlistedKeysInput: the input model of a tool that declared keys the model
# does not list.


def test_unlisted_keys_input_has_no_fields_and_takes_any_key():
    from fairlib.core import tool_input_schema
    from fairlib.core.tool_input_schema import UnlistedKeysInput

    assert UnlistedKeysInput.model_fields == {}
    assert UnlistedKeysInput(a=1, b="x").model_extra == {"a": 1, "b": "x"}  # pyright: ignore[reportCallIssue]
    assert input_json_schema(UnlistedKeysInput).get("additionalProperties") is not False
    assert "UnlistedKeysInput" in tool_input_schema.__all__


def test_unlisted_keys_input_renders_the_declared_line_and_is_no_top_level_export():
    import fairlib
    from fairlib.core.prompts.schema_render import (
        NO_FIELDS_UNLISTED_LINE,
        render_schema_fields,
    )
    from fairlib.core.tool_input_schema import UnlistedKeysInput

    class _Subclass(UnlistedKeysInput):
        pass

    assert render_schema_fields(UnlistedKeysInput) == NO_FIELDS_UNLISTED_LINE
    assert render_schema_fields(_Subclass) == NO_FIELDS_UNLISTED_LINE
    assert _Subclass(k=2).model_extra == {"k": 2}  # pyright: ignore[reportCallIssue]
    assert not hasattr(fairlib, "UnlistedKeysInput")


@pytest.mark.parametrize("extra", ["ignore", "forbid"])
def test_an_unlisted_keys_subclass_that_does_not_allow_extra_keys_is_refused(extra):
    from pydantic import ConfigDict

    from fairlib.core.errors import ConfigurationError
    from fairlib.core.tool_input_schema import UnlistedKeysInput

    with pytest.raises(ConfigurationError) as caught:

        class _Dropping(UnlistedKeysInput):
            model_config = ConfigDict(extra=extra)

    assert str(caught.value) == (
        f"_Dropping subclasses UnlistedKeysInput with extra={extra!r}; an "
        "UnlistedKeysInput passes every key to its tool, so its extra stays "
        "'allow'."
    )
