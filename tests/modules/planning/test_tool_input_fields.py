# <NOT_REVIEWED>
# tests/modules/planning/test_tool_input_fields.py
"""Text-path tool_input through aplan: one JSON object, passed to the executor with every key."""

from __future__ import annotations

import asyncio
import functools
import json

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileInput
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileInput
from fairlib.modules.planning.react_planner import ReActPlanner, ReplyFormat
from tests.dispatching import dispatch_one
from tests.modules.planning.scripted_model import reply_model


def _tool(tool_name: str, schema: type[BaseModel]) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = f"A tool taking {schema.__name__}."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        def __init__(self) -> None:
            self.received: list[BaseModel] = []

        async def acall(
            self, tool_input: BaseModel, context: ToolCallContext
        ) -> ToolOutput:
            self.received.append(tool_input)
            return TextResult(result="ok")

    return _Tool()


class _ExpressionInput(BaseModel):
    expression: str
    n: int = 1


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    for name, schema in (
        ("grep", GrepInput),
        ("read_file", ReadFileInput),
        ("edit_file", EditFileInput),
        ("shell", ShellInput),
        ("write_file", WriteFileInput),
        ("calc", _ExpressionInput),
        ("echo", StringInput),
    ):
        registry.register_tool(_tool(name, schema))
    return registry


# The configurations: name -> a ReActPlanner constructor that selects it.
_PLANNERS = {
    "key_value": functools.partial(ReActPlanner, reply_format=ReplyFormat.KEY_VALUE),
    "json_action": ReActPlanner,
    "json_action_batch": functools.partial(ReActPlanner, max_actions_per_turn=16),
}


def _plan(kind: str, text: str) -> tuple[FinalAnswer | ToolCallBatch, ReActPlanner]:
    planner = _PLANNERS[kind](
        llm=reply_model(text), tool_registry=_registry(), stream=False
    )
    step = asyncio.run(
        planner.aplan(
            [Message.user("go")], Message.user("go"), step=0, generation_options={}
        )
    )
    return step, planner


def _only_input(step: FinalAnswer | ToolCallBatch) -> object:
    assert isinstance(step, ToolCallBatch)
    assert len(step.actions) == 1
    return step.actions[0].tool_input


@pytest.mark.parametrize("kind", ["key_value"])
@pytest.mark.parametrize(
    ("tool_input", "expected"),
    [
        ('{"path": "a.txt", "start_line": 1}', {"path": "a.txt", "start_line": 1}),
        (
            '{\n  "path": "a.txt",\n  "start_line": 1\n}',
            {"path": "a.txt", "start_line": 1},
        ),
    ],
)
def test_a_tool_input_on_the_line_after_its_label_is_read(kind, tool_input, expected):
    text = f"Thought: read\nAction:\ntool_name: read_file\ntool_input:\n{tool_input}"
    step, _ = _plan(kind, text)
    sent = _only_input(step)
    assert (json.loads(sent) if isinstance(sent, str) else sent) == expected


class _AliasOnlyInput(BaseModel):
    path: str = Field(alias="file")


@pytest.mark.parametrize("kind", ["key_value", "json_action", "json_action_batch"])
def test_a_json_planner_passes_every_key_and_the_executor_refuses_an_undeclared_one(
    kind,
):
    registry = ToolRegistry()
    registry.register_tool(_tool("open", _AliasOnlyInput))
    tool_input = {"file": "a.txt", "extra": 1}
    action = {"tool_name": "open", "tool_input": tool_input}
    if kind == "json_action_batch":
        text = json.dumps({"thought": "t", "actions": [action]})
    else:
        text = json.dumps({"thought": "t", "action": action})
    planner = _PLANNERS[kind](
        llm=reply_model(text), tool_registry=registry, stream=False
    )
    step = asyncio.run(
        planner.aplan(
            [Message.user("go")], Message.user("go"), step=0, generation_options={}
        )
    )
    assert _only_input(step) == tool_input
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInputValidationError, match="'extra'"):
        asyncio.run(dispatch_one(executor, "open", tool_input))
    asyncio.run(dispatch_one(executor, "open", {"file": "a.txt"}))
    assert getattr(registry.get_all_tools()["open"], "received") == [
        _AliasOnlyInput(file="a.txt")
    ]
