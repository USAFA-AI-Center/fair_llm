# <NOT_REVIEWED>
# tests/core/test_action_json_schema.py
"""The planner action schema built from a tool catalog (action_json_schema)."""

from typing import List, Optional

import jsonschema
import pytest
from pydantic import BaseModel, ConfigDict, Field

from fairlib.core.errors import ConfigurationError
from fairlib.core.tool_input_schema import action_json_schema


class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: int


class _Input(BaseModel):
    expression: str = Field(description="What to evaluate.", examples=["1+1"])
    title: Optional[str] = None
    items: List[_Item] = []
    limit: int = 3


def _valid(schema, value):
    return jsonschema.Draft202012Validator(schema).is_valid(value)


def test_a_single_action_tags_each_tool_by_a_one_value_enum_and_adds_final_answer():
    schema = action_json_schema({"calc": _Input}, max_actions=None)
    members = schema["properties"]["action"]["anyOf"]
    tags = [m["properties"]["tool_name"] for m in members]
    assert tags == [
        {"type": "string", "enum": ["calc"]},
        {"type": "string", "enum": ["final_answer"]},
    ]
    assert "const" not in str(tags)
    assert _valid(
        schema,
        {
            "thought": "t",
            "action": {"tool_name": "final_answer", "tool_input": {"text": "x"}},
        },
    )
    assert _valid(
        schema,
        {
            "thought": "t",
            "action": {"tool_name": "calc", "tool_input": {"expression": "1"}},
        },
    )
    assert not _valid(
        schema,
        {
            "thought": "t",
            "action": {"tool_name": "calc", "tool_input": {"expression": "1", "x": 1}},
        },
    )


def test_definitions_are_hoisted_under_the_tool_name_and_annotations_left_out():
    schema = action_json_schema({"calc": _Input}, max_actions=None)
    defs = schema["$defs"]
    assert set(defs) == {"calc", "calc___Item"}
    calc = defs["calc"]
    assert calc["properties"]["items"]["items"] == {"$ref": "#/$defs/calc___Item"}
    text = str(schema)
    assert "'examples'" not in text and "'Expression'" not in text
    # A property named title keeps its schema; a null default is kept, others go.
    assert calc["properties"]["title"]["default"] is None
    assert "default" not in calc["properties"]["limit"]
    assert calc["properties"]["expression"]["description"] == "What to evaluate."


def test_a_batch_takes_tool_actions_up_to_the_limit_or_final_answer_alone():
    schema = action_json_schema({"calc": _Input, "item": _Item}, max_actions=2)
    call = {"tool_name": "item", "tool_input": {"a": 1}}
    final = {"tool_name": "final_answer", "tool_input": {"text": "done"}}
    assert _valid(schema, {"thought": "t", "actions": [call, call]})
    assert not _valid(schema, {"thought": "t", "actions": [call, call, call]})
    assert _valid(schema, {"thought": "t", "actions": [final]})
    assert not _valid(schema, {"thought": "t", "actions": [call, final]})
    assert not _valid(schema, {"thought": "t", "actions": []})


@pytest.mark.parametrize("max_actions", [0, -1, 1.5, True, "2"])
def test_a_batch_limit_that_is_not_a_positive_int_is_refused(max_actions):
    with pytest.raises(ConfigurationError, match="max_actions"):
        action_json_schema({}, max_actions=max_actions)


def test_a_tool_named_final_answer_is_refused():
    with pytest.raises(ConfigurationError, match="adds that action itself"):
        action_json_schema({"final_answer": _Item}, max_actions=None)


def test_two_definitions_taking_one_name_are_refused():
    with pytest.raises(ConfigurationError, match="taken twice"):
        action_json_schema({"calc": _Input, "calc___Item": _Item}, max_actions=None)


def test_an_empty_catalog_offers_final_answer_alone():
    schema = action_json_schema({}, max_actions=None)
    assert "$defs" not in schema
    assert len(schema["properties"]["action"]["anyOf"]) == 1
