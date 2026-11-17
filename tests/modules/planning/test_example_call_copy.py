# tests/modules/planning/test_example_call_copy.py
"""A model that copies a catalog entry's Example call into its reply writes a call the planner reads."""

from __future__ import annotations

import importlib
import json
from typing import List

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError
from fairlib.core.message import FinalAnswer, ToolCallBatch
from fairlib.core.prompts import render_schema_example, render_schema_hint
from fairlib.core.tool_input_schema import FinalAnswerInput
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.planning.key_value_reply import key_value_example_call
from fairlib.modules.planning.react_planner import (
    ReActPlanner,
    ReplyFormat,
    _json_example_call,
)
from tests.core.test_prompt_builder import _SHIPPED_HINTS


class _NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Mixed(BaseModel):
    city: str = Field(description="The city.")
    days: int = Field(default=3, description="How many days.")
    tags: List[str] = Field(description="Labels.")


def _shipped(module: str, name: str) -> type:
    return getattr(importlib.import_module(module), name)


# (tool name, input schema): every shipped input schema under its class
# name, plus the sample shapes a catalog shows.
_SCHEMAS = [
    (name, _shipped(module, name)) for module, name in sorted(_SHIPPED_HINTS)
] + [
    ("get_time", _NoInput),
    ("final_answer", FinalAnswerInput),
    ("forecast", _Mixed),
]


def _kv_planner() -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])),
        tool_registry=ToolRegistry(),
        reply_format=ReplyFormat.KEY_VALUE,
        stream=False,
    )


def _json_planner() -> ReActPlanner:
    return ReActPlanner(
        llm=ChatModel(ScriptedAdapter([])), tool_registry=ToolRegistry(), stream=False
    )


def _kv_call_lines(name: str, schema: type) -> str:
    """The lines under an entry's key-value Example call: line, as the catalog indents them."""
    hint = render_schema_hint(
        schema, tool_name=name, example_call=key_value_example_call
    )
    lines = hint.split("\n")
    label = lines.index("    Example call:")
    return "\n".join(lines[label + 1 :])


def _json_call(name: str, schema: type) -> str:
    """The object after an entry's JSON Example call: label."""
    hint = render_schema_hint(schema, tool_name=name, example_call=_json_example_call)
    return hint.split("\n")[-1].removeprefix("    Example call: ")


def _read(step: object) -> tuple:
    assert isinstance(step, ToolCallBatch)
    ((action),) = step.actions
    return action.tool_name, action.tool_input


@pytest.mark.parametrize(("name", "schema"), _SCHEMAS, ids=[n for n, _ in _SCHEMAS])
def test_the_key_value_call_lines_under_an_action_read_back(name, schema) -> None:
    reply = "Thought: t\nAction:\n" + _kv_call_lines(name, schema)
    step = _kv_planner()._parse_response(reply)
    if name == "final_answer":
        assert isinstance(step, FinalAnswer) and step.text == "[text]"
        return
    assert _read(step) == (name, json.loads(render_schema_example(schema)))


@pytest.mark.parametrize("name", ["echo tool", "ns:get"])
def test_a_legal_name_shape_reads_back_from_the_key_value_call(name) -> None:
    reply = "Thought: t\nAction:\n" + _kv_call_lines(name, _NoInput)
    assert _read(_kv_planner()._parse_response(reply)) == (name, {})


def test_a_copy_that_keeps_the_example_call_label_inside_the_action_is_refused() -> (
    None
):
    hint = render_schema_hint(
        _NoInput, tool_name="get_time", example_call=key_value_example_call
    )
    copied = "\n".join(hint.split("\n")[1:])
    with pytest.raises(PlannerParseError, match="tool_name:"):
        _kv_planner()._parse_response("Thought: t\nAction:\n" + copied)


@pytest.mark.parametrize(
    ("name", "schema"),
    [("get_time", _NoInput), ("forecast", _Mixed), ("final_answer", FinalAnswerInput)],
)
def test_the_json_call_inside_the_reply_envelope_reads_back(name, schema) -> None:
    reply = '{"thought": "t", "action": ' + _json_call(name, schema) + "}"
    step = _json_planner()._parse_response(reply)
    if name == "final_answer":
        assert isinstance(step, FinalAnswer) and step.text == "[text]"
        return
    assert _read(step) == (name, json.loads(render_schema_example(schema)))


@pytest.mark.parametrize("planner", [_json_planner, _kv_planner], ids=["json", "kv"])
def test_a_bare_copied_call_is_refused_naming_its_keys(planner) -> None:
    with pytest.raises(PlannerParseError) as caught:
        planner()._parse_response(_json_call("forecast", _Mixed))
    assert "'tool_name', 'tool_input'" in str(caught.value)
