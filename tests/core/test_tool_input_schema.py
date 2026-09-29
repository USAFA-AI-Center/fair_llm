"""The input JSON Schema of a tool: what it names, what it refuses, and the key walk over it."""

from __future__ import annotations

import dataclasses
import enum
import sys
import time
from typing import Annotated, Callable, Dict, List, Literal, Optional, Union

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    RootModel,
    WithJsonSchema,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass

from fairlib.core.errors import ConfigurationError
from fairlib.core.tool_input_schema import (
    input_json_schema,
    input_schema_keys,
    undeclared_input_keys,
)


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


class _NameAndAlias(BaseModel):
    """The adopter's case: one field reads another field's name as its alias."""

    model_config = ConfigDict(populate_by_name=True)

    src: str = Field(alias="dst")
    dst: str


class _TwoAliases(BaseModel):
    a: int = Field(alias="k")
    b: int = Field(alias="k")


class _ChoiceTakesName(BaseModel):
    a: int = Field(validation_alias=AliasChoices("a1", "b"))
    b: int


@pytest.mark.parametrize(
    ("schema", "spelling"),
    [(_NameAndAlias, "dst"), (_TwoAliases, "k"), (_ChoiceTakesName, "b")],
)
def test_one_key_read_by_two_fields_is_refused_naming_it(schema, spelling):
    assert f"the key {spelling!r} is read by two fields" in _refusal(schema)


def test_a_field_read_from_a_nested_path_is_refused():
    class _Nested(BaseModel):
        a: int = Field(validation_alias=AliasPath("outer", "inner"))

    class _NestedChoice(BaseModel):
        a: int = Field(validation_alias=AliasChoices("a", AliasPath("b", 0)))

    assert "nested path" in _refusal(_Nested)
    assert "nested path" in _refusal(_NestedChoice)


def test_a_one_step_alias_path_is_a_plain_key():
    class _OneStep(BaseModel):
        a: int = Field(validation_alias=AliasPath("x"))

    assert input_schema_keys(_OneStep) == ("x",)
    _OneStep.model_validate({"x": 1})


class _Choices(BaseModel):
    path: str = Field(validation_alias=AliasChoices("filename", "file"))


def test_alias_choices_are_named_by_the_first_and_another_choice_is_refused():
    assert input_schema_keys(_Choices) == ("filename",)
    assert undeclared_input_keys({"filename": "a"}, _Choices) == ()
    assert undeclared_input_keys({"file": "a"}, _Choices) == ("file",)


class _ByNameOnly(BaseModel):
    model_config = ConfigDict(validate_by_alias=False, validate_by_name=True)

    path: str = Field(alias="file")


def test_a_schema_that_does_not_validate_by_alias_is_named_and_read_by_name():
    assert input_schema_keys(_ByNameOnly) == ("path",)
    assert input_json_schema(_ByNameOnly)["required"] == ["path"]
    assert undeclared_input_keys({"path": "a"}, _ByNameOnly) == ()
    assert undeclared_input_keys({"file": "a"}, _ByNameOnly) == ("file",)
    _ByNameOnly.model_validate({"path": "a"})


def test_under_populate_by_name_the_alias_is_the_key_and_the_name_is_refused():
    class _Both(BaseModel):
        model_config = ConfigDict(populate_by_name=True)

        path: str = Field(alias="file")

    assert input_schema_keys(_Both) == ("file",)
    assert undeclared_input_keys({"path": "a"}, _Both) == ("path",)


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
    "key_type", [float, bool, int | None, Literal[1, 2], _Size, tuple]
)
def test_a_map_keyed_by_anything_but_text_or_an_integer_is_refused(key_type):
    class _Map(BaseModel):
        m: Dict[key_type, int]  # type: ignore[valid-type]

    assert "a map's keys must be strings or integers" in _refusal(_Map)


@pytest.mark.parametrize("key_type", [str, _Color, Literal["a", "b"]])
def test_a_map_keyed_by_text_takes_any_key(key_type):
    class _Map(BaseModel):
        m: Dict[key_type, int]  # type: ignore[valid-type]

    names = input_json_schema(_Map)["properties"]["m"].get("propertyNames", {})
    assert names.get("type") != "integer"
    assert undeclared_input_keys({"m": {"anything": 1}}, _Map) == ()


class _IntMap(BaseModel):
    m: Dict[int, _Job]


def test_an_integer_keyed_map_takes_each_plain_integer_once():
    assert input_json_schema(_IntMap)["properties"]["m"]["propertyNames"] == {
        "type": "integer"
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


def test_a_reference_outside_the_schema_is_refused():
    class _Outside(BaseModel):
        x: Annotated[int, WithJsonSchema({"$ref": "https://example.com/x.json"})]

    assert "does not resolve inside it" in _refusal(_Outside)


def test_a_definition_that_only_refers_to_itself_is_refused():
    class _Loop(BaseModel):
        model_config = ConfigDict(
            json_schema_extra={
                "$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}
            }
        )

        x: Annotated[int, WithJsonSchema({"$ref": "#/$defs/A"})]

    with pytest.raises(ConfigurationError, match="_Loop"):
        input_json_schema(_Loop)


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
