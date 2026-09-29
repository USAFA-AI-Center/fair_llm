"""A fenced tool_input is refused, and one quoted string is its value, whichever planner read it."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ToolInputValidationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.message import ToolCallBatch
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionInput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
from tests.modules.planning.scripted_model import ReplyModel


class _Recorder(AbstractTool):
    description = "Records its input."
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str, schema: type[BaseModel]) -> None:
        self.name = name
        self.input_schema = schema
        self.received: list[BaseModel] = []

    async def acall(self, tool_input: BaseModel) -> ToolOutput:
        self.received.append(tool_input)
        return TextResult(result="ran")


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_tool(_Recorder("grep", GrepInput))
    registry.register_tool(_Recorder("echo", StringInput))
    registry.register_tool(_Recorder("run_tests", CodeExecutionInput))
    return registry


def _kv(tool_name: str, tool_input: str) -> str:
    return f"Thought: look\nAction:\ntool_name: {tool_name}\ntool_input: {tool_input}"


def _completion(kind: str, tool_name: str, tool_input: str) -> str:
    """One turn calling tool_name, in the format kind reads (ReAct reads key-value text too)."""
    if kind in ("simple", "react_kv"):
        return _kv(tool_name, tool_input)
    action = {"tool_name": tool_name, "tool_input": tool_input}
    if kind == "react":
        return json.dumps({"thought": "look", "action": action})
    return json.dumps({"thought": "look", "actions": [action]})


_PLANNERS = {
    "simple": SimpleReActPlanner,
    "react_kv": ReActPlanner,
    "react": ReActPlanner,
    "multi": MultiActionReActPlanner,
}


def _dispatch(kind: str, tool_name: str, tool_input: str) -> BaseModel:
    """What the tool receives when kind's planner reads the turn and the executor dispatches it."""
    registry = _registry()
    planner = _PLANNERS[kind](
        llm=ReplyModel(_completion(kind, tool_name, tool_input)),
        tool_registry=registry,
        provider="test",
        stream=False,
    )
    step = asyncio.run(planner.aplan([], "go"))
    assert isinstance(step, ToolCallBatch)
    (action,) = step.actions
    asyncio.run(ToolExecutor(registry).aexecute(action.tool_name, action.tool_input))
    tool = registry.get_all_tools()[tool_name]
    (received,) = getattr(tool, "received")
    return received


_FENCE = "`" * 3
_FENCED = _FENCE + 'json\n{"pattern": "def add"}\n' + _FENCE


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_a_fenced_tool_input_is_refused_with_the_hint(kind):
    with pytest.raises(ToolInputValidationError) as caught:
        _dispatch(kind, "grep", _FENCED)
    assert "wrapped in a code fence" in str(caught.value)
    assert caught.value.schema_hint is not None
    assert "pattern (string, required)" in caught.value.schema_hint


@pytest.mark.parametrize("kind", sorted(_PLANNERS))
def test_one_quoted_string_reaches_a_single_text_tool_unquoted(kind):
    text = '"def add(a, b): return a + b"'
    if kind in ("react", "multi"):
        # A JSON planner's tool_input string is already the decoded value.
        text = "def add(a, b): return a + b"
    received = _dispatch(kind, "echo", text)
    assert received.input == "def add(a, b): return a + b"


@pytest.mark.parametrize("kind", ["simple", "react_kv"])
def test_one_quoted_string_for_several_required_fields_is_refused(kind):
    with pytest.raises(ToolInputValidationError, match="one quoted string"):
        _dispatch(kind, "run_tests", '"def add(a, b): return a + b"')
