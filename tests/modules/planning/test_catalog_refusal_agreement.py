# <NOT_REVIEWED>
# tests/modules/planning/test_catalog_refusal_agreement.py
"""The input a catalog entry shows is the input every refusal shows, in every configuration.

For each configuration (key-value, JSON at one action per turn, JSON at
four), each call path (text, constrained) and each sample tool, the
tool_input text of the entry's Example call, of the planner's refusal for
that tool and of the executor's refusal hint is render_schema_example's
text. A reply built from the entry's own Example call in its path's
envelope parses back to that tool and input, every Example call names its
own tool, the format rules name no tool, and the format rules say what a
tool listed with no Example call takes.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, List, Tuple

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import PlannerParseError, ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.prompts import render_schema_example, render_schema_hint
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_input_schema import FinalAnswerInput
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, TextResult, ToolCallContext
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.dispatching import dispatch_one
from tests.modules.planning.scripted_model import reply_adapter, schema_reply_model
from tests.modules.planning.test_final_answer_advertised import _shipped_tool_names


class _CountryInput(BaseModel):
    country: str = Field(description="The country to look up.")


class _ClosedInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _SearchInput(BaseModel):
    query: str = Field(description="What to look for.")
    limit: int = Field(default=3, description="How many results.")


class _OpenInput(BaseModel):
    model_config = ConfigDict(extra="allow")


def _tool(tool_name: str, summary: str, schema: type) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = summary
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input: Any, context: ToolCallContext) -> TextResult:
            return TextResult(result=tool_name)

    return _Tool()


# The registered sample tools: name -> (summary, input schema).
_TOOLS = {
    "lookup_capital": ("Returns the capital city of a country.", _CountryInput),
    "get_time": ("Returns the current time.", _ClosedInput),
    "search": ("Searches the notes.", _SearchInput),
    "record_note": ("Records a note with whatever fields you send.", _OpenInput),
}

# The tools whose entry shows an Example call, final_answer included.
_SCHEMAS = {
    "lookup_capital": _CountryInput,
    "get_time": _ClosedInput,
    "search": _SearchInput,
    FINAL_ANSWER_TOOL: FinalAnswerInput,
}
TOOLS = list(_SCHEMAS)

# The configurations: name -> the ReActPlanner keywords that select it.
_SETTINGS = {
    "key_value": {"reply_format": ReplyFormat.KEY_VALUE},
    "json_action": {},
    "json_action_batch": {"max_actions_per_turn": 4},
}
CONFIGS = list(_SETTINGS)
PATHS = ["text", "constrained"]


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    for name, (summary, schema) in _TOOLS.items():
        registry.register_tool(_tool(name, summary, schema))
    return registry


def _planner(config: str, path: str, reply: str = "{}") -> ReActPlanner:
    # Neither model reports a usage, so a test compares a whole planned step.
    model = (
        schema_reply_model(reply)
        if path == "constrained"
        else ChatModel(reply_adapter(reply))
    )
    planner = ReActPlanner(
        llm=model, tool_registry=_registry(), stream=False, **_SETTINGS[config]
    )
    assert planner._call_path().constrained is (path == "constrained")
    return planner


def _format(config: str, path: str) -> ReplyFormat:
    """The format a call on path shows its calls in: JSON on a constrained call."""
    if config == "key_value" and path == "text":
        return ReplyFormat.KEY_VALUE
    return ReplyFormat.JSON_ACTION


def _system_prompt(planner: ReActPlanner) -> str:
    return planner._prepare_and_build_messages([], "go")[0].text


def _entry(prompt: str, name: str) -> str:
    """The catalog entry of name: its summary line and every indented line under it."""
    lines = prompt.split("\n")
    (start,) = [i for i, line in enumerate(lines) if line.startswith(f"- {name}: ")]
    end = start + 1
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    return "\n".join(lines[start:end])


def _example_call(text: str, fmt: ReplyFormat) -> Tuple[str, str, List[str]]:
    """The one Example call in text: (the tool name, the tool_input text, its lines)."""
    lines = text.split("\n")
    if fmt is ReplyFormat.JSON_ACTION:
        found = [line for line in lines if line.startswith("    Example call: ")]
        assert len(found) == 1, text
        call = found[0][len("    Example call: ") :]
        name = json.loads(call)["tool_name"]
        prefix = '{"tool_name": ' + json.dumps(name) + ', "tool_input": '
        assert call.startswith(prefix) and call.endswith("}"), call
        return name, call[len(prefix) : -1], [call]
    found_at = [i for i, line in enumerate(lines) if line == "    Example call:"]
    assert len(found_at) == 1, text
    name_line, input_line = lines[found_at[0] + 1 : found_at[0] + 3]
    assert name_line.startswith("        tool_name: "), name_line
    assert input_line.startswith("        tool_input: "), input_line
    return (
        name_line[len("        tool_name: ") :],
        input_line[len("        tool_input: ") :],
        [name_line, input_line],
    )


def _input_text(name: str) -> str:
    """The tool_input text every view of name's input shows."""
    schema = _SCHEMAS[name]
    return "{}" if schema is _ClosedInput else render_schema_example(schema)


def _null_input_reply(config: str, path: str, name: str) -> str:
    """A reply that calls name with no tool_input, in the format its path reads."""
    if _format(config, path) is ReplyFormat.KEY_VALUE:
        return f"Thought: t\nAction:\ntool_name: {name}\ntool_input: null"
    action = {"tool_name": name, "tool_input": None}
    if config == "json_action_batch":
        return json.dumps({"thought": "t", "actions": [action]})
    return json.dumps({"thought": "t", "action": action})


def _plan(planner: ReActPlanner) -> Any:
    return asyncio.run(
        planner.aplan(
            [Message.user("go")], Message.user("go"), step=0, generation_options={}
        )
    )


def _executor_hint(name: str) -> str:
    """The executor's refusal hint for name, or the format-neutral hint for final_answer."""
    if name == FINAL_ANSWER_TOOL:
        return render_schema_hint(FinalAnswerInput)
    bad = {"undeclared": 1} if _SCHEMAS[name] is _ClosedInput else {}
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(dispatch_one(ToolExecutor(_registry()), name, bad))
    assert caught.value.schema_hint is not None
    return caught.value.schema_hint


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("config", CONFIGS)
def test_the_catalog_the_refusal_and_the_executor_show_one_input(config, path, tool):
    fmt = _format(config, path)
    expected = _input_text(tool)
    catalog = _entry(_system_prompt(_planner(config, path)), tool)
    assert _example_call(catalog, fmt)[:2] == (tool, expected)

    planner = _planner(config, path, _null_input_reply(config, path, tool))
    with pytest.raises(PlannerParseError) as caught:
        _plan(planner)
    refusal = str(caught.value)
    assert "has no tool_input" in refusal
    assert _example_call(refusal, fmt)[:2] == (tool, expected)

    hint = _executor_hint(tool)
    assert hint == render_schema_hint(_SCHEMAS[tool])
    assert hint.split("\n")[-1] == f"    Example input: {expected}"
    assert "tool_name" not in hint


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("config", CONFIGS)
def test_a_reply_copied_from_the_example_call_parses(config, path, tool):
    fmt = _format(config, path)
    catalog = _entry(_system_prompt(_planner(config, path)), tool)
    _, input_text, lines = _example_call(catalog, fmt)
    if fmt is ReplyFormat.KEY_VALUE:
        reply = "Thought: t\nAction:\n" + "\n".join(lines)
    elif config == "json_action_batch":
        reply = '{"thought": "t", "actions": [' + lines[0] + "]}"
    else:
        reply = '{"thought": "t", "action": ' + lines[0] + "}"
    step = _plan(_planner(config, path, reply))
    if tool == FINAL_ANSWER_TOOL:
        assert step == FinalAnswer(text="[text]", thought=Thought(text="t"))
        return
    assert isinstance(step, ToolCallBatch)
    (action,) = step.actions
    assert (action.tool_name, action.tool_input) == (tool, json.loads(input_text))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("config", CONFIGS)
def test_every_example_call_names_its_own_tool(config, path):
    fmt = _format(config, path)
    prompt = _system_prompt(_planner(config, path))
    for name in TOOLS:
        assert _example_call(_entry(prompt, name), fmt)[0] == name
    # An open tool with no fields shows no example in any form.
    open_entry = _entry(prompt, "record_note")
    assert "Example" not in open_entry
    assert open_entry.split("\n")[1] == "    Input: the tool did not define fields."


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("config", CONFIGS)
def test_the_format_rules_name_no_tool(config, path):
    planner = _planner(config, path)
    instructions = (
        planner._constrained_instructions()
        if path == "constrained"
        else planner._mandatory_instructions()
    )
    text = "\n".join(item.render() for item in instructions)
    names = _shipped_tool_names() | set(_TOOLS)
    named = sorted(name for name in names if re.search(rf"\b{re.escape(name)}\b", text))
    assert named == []
    assert "Example call:" not in text


# What each rule set says a tool listed with no Example call takes.
_NO_EXAMPLE_SENTENCES = {
    "key_value": (
        "tool_input: [The tool_input of that tool's Example call, with your "
        "values; for a tool with no Example call, one JSON object of the keys "
        "you send it.]"
    ),
    "json_action": (
        "'tool_input': the tool_input of that tool's Example call in the tool "
        "list, with your values; a tool listed with no Example call takes one "
        "JSON object of the keys you send it."
    ),
    "json_action_batch": (
        "'tool_input': the tool_input of that tool's Example call in the tool "
        "list, with your values; a tool listed with no Example call takes one "
        "JSON object of the keys you send it."
    ),
}


@pytest.mark.parametrize("config", CONFIGS)
def test_the_format_rules_say_what_a_tool_with_no_example_call_takes(config):
    prompt = _system_prompt(_planner(config, "text"))
    assert prompt.count(_NO_EXAMPLE_SENTENCES[config]) == 1
    assert "'Example call' object" not in prompt


# The whole reply a shape refusal shows, by the reader that refused it.
_JSON_REPLY_SHAPE = (
    '{"thought": "[your reasoning]", "action": {"tool_name": "[tool name]", '
    '"tool_input": [the tool_input of its Example call]}}'
)
_BATCH_REPLY_SHAPE = (
    '{"thought": "[your reasoning]", "actions": [{"tool_name": "[tool name]", '
    '"tool_input": [the tool_input of its Example call]}]}'
)
_KEY_VALUE_REPLY_SHAPE = (
    "Thought: [your reasoning]\nAction:\ntool_name: [tool name]\n"
    "tool_input: [the tool_input of its Example call]"
)


@pytest.mark.parametrize(
    ("config", "reply", "shape"),
    [
        ("key_value", "Just some prose.", _KEY_VALUE_REPLY_SHAPE),
        ("key_value", '{"thought": "t"}', _JSON_REPLY_SHAPE),
        ("json_action", "Just some prose.", _JSON_REPLY_SHAPE),
        ("json_action_batch", "Just some prose.", _BATCH_REPLY_SHAPE),
    ],
    ids=["key_value", "key_value_json_reply", "json_action", "json_action_batch"],
)
def test_a_shape_refusal_shows_the_whole_reply_in_the_format_it_read(
    config, reply, shape
):
    with pytest.raises(PlannerParseError) as caught:
        _plan(_planner(config, "text", reply))
    message = str(caught.value)
    assert message.endswith(shape)
    assert message.count("[your reasoning]") == 1
