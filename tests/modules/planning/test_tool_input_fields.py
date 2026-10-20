# <NOT_REVIEWED>
"""Text-path tool_input through aplan: one JSON object, passed to the executor with every key."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import FinalAnswer, ToolCallBatch
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.edit_file import EditFileInput
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.builtin_tools.write_file import WriteFileInput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.base_text_planner import BaseTextPlanner
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import ReplyModel


def _tool(tool_name: str, schema: type[BaseModel]) -> AbstractTool:
    class _Tool(AbstractTool):
        name = tool_name
        description = f"A tool taking {schema.__name__}."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        def __init__(self) -> None:
            self.received: list[BaseModel] = []

        async def acall(self, tool_input: BaseModel) -> ToolOutput:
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


_PLANNERS = {
    "simple": SimpleReActPlanner,
    "react": ReActPlanner,
    "multi": MultiActionReActPlanner,
}


def _plan(kind: str, text: str) -> tuple[FinalAnswer | ToolCallBatch, BaseTextPlanner]:
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=_registry(), provider="test", stream=False
    )
    step = asyncio.run(planner.aplan([], "go"))
    return step, planner


def _only_input(step: FinalAnswer | ToolCallBatch) -> object:
    assert isinstance(step, ToolCallBatch)
    assert len(step.actions) == 1
    return step.actions[0].tool_input


def _kv_turn(tool_name: str, tool_input: str) -> str:
    return f"Thought: fix\nAction:\ntool_name: {tool_name}\ntool_input: {tool_input}"


@pytest.mark.parametrize("kind", ["simple"])
@pytest.mark.parametrize(
    ("tool_input", "expected"),
    [
        ('{"path": "a.txt", "offset": 1}', {"path": "a.txt", "offset": 1}),
        ('{\n  "path": "a.txt",\n  "offset": 1\n}', {"path": "a.txt", "offset": 1}),
    ],
)
def test_a_tool_input_on_the_line_after_its_label_is_read(kind, tool_input, expected):
    text = f"Thought: read\nAction:\ntool_name: read_file\ntool_input:\n{tool_input}"
    step, _ = _plan(kind, text)
    sent = _only_input(step)
    assert (json.loads(sent) if isinstance(sent, str) else sent) == expected


class _AliasOnlyInput(BaseModel):
    path: str = Field(alias="file")


@pytest.mark.parametrize("kind", ["simple", "react", "multi"])
def test_a_json_planner_passes_every_key_and_the_executor_refuses_an_undeclared_one(
    kind,
):
    registry = ToolRegistry()
    registry.register_tool(_tool("open", _AliasOnlyInput))
    tool_input = {"file": "a.txt", "extra": 1}
    action = {"tool_name": "open", "tool_input": tool_input}
    if kind == "multi":
        text = json.dumps({"thought": "t", "actions": [action]})
    else:
        text = json.dumps({"thought": "t", "action": action})
    planner = _PLANNERS[kind](
        llm=ReplyModel(text), tool_registry=registry, provider="test", stream=False
    )
    step = asyncio.run(planner.aplan([], "go"))
    assert _only_input(step) == tool_input
    executor = ToolExecutor(registry)
    with pytest.raises(ToolInputValidationError, match="'extra'"):
        asyncio.run(executor.aexecute("open", tool_input))
    asyncio.run(executor.aexecute("open", {"file": "a.txt"}))
    assert getattr(registry.get_all_tools()["open"], "received") == [
        _AliasOnlyInput(file="a.txt")
    ]


def test_the_remainder_reader_answers_none_without_a_key_value_block():
    from fairlib.modules.planning.simple_react_kv import (
        simple_react_kv_tool_input_remainder,
    )

    assert simple_react_kv_tool_input_remainder("just prose") is None
    assert simple_react_kv_tool_input_remainder(_kv_turn("x", "y")) == "y"
