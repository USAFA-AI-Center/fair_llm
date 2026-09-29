"""ToolExecutor's tool_input normalization: what is refused with the hint and what is delivered."""

from __future__ import annotations

import asyncio
import json
from typing import Any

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
from fairlib.core.message import Action
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.builtin_tools.grep_tool import GrepInput
from fairlib.modules.action.tools.builtin_tools.read_file import ReadFileInput
from fairlib.modules.action.tools.builtin_tools.safe_calculator import CalculatorInput
from fairlib.modules.action.tools.builtin_tools.shell_tool import ShellInput
from fairlib.modules.action.tools.code_execution_tool import CodeExecutionInput
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.worker_tool import WorkerSubtaskInput


class _PairInput(BaseModel):
    a: str
    b: str


def _recording_tool(tool_name: str, schema: type[BaseModel]) -> Any:
    """A tool on schema that records every validated input it receives."""

    class _Recorder(AbstractTool):
        name = tool_name
        description = f"Records its {schema.__name__} input."
        input_schema = schema
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        def __init__(self) -> None:
            self.received: list[BaseModel] = []

        async def acall(self, tool_input: BaseModel) -> ToolOutput:
            self.received.append(tool_input)
            return TextResult(result="ran")

    return _Recorder()


def _run(schema: type[BaseModel], tool_input: object) -> tuple[Any, str]:
    tool = _recording_tool("probe", schema)
    registry = ToolRegistry()
    registry.register_tool(tool)
    observation = asyncio.run(ToolExecutor(registry).aexecute("probe", tool_input))
    return tool, observation


def _refused(schema: type[BaseModel], tool_input: object) -> ToolInputValidationError:
    tool = _recording_tool("probe", schema)
    registry = ToolRegistry()
    registry.register_tool(tool)
    with pytest.raises(ToolInputValidationError) as caught:
        asyncio.run(ToolExecutor(registry).aexecute("probe", tool_input))
    assert tool.received == []
    assert caught.value.tool_name == "probe"
    assert caught.value.schema_hint is not None
    assert "Example call:" in caught.value.schema_hint
    return caught.value


# Refused with the schema hint; the tool never runs.


def test_a_shell_dict_that_fails_the_schema_is_refused_not_run_as_a_command():
    _refused(ShellInput, {"command": "echo hi", "timeout": 10**400})


@pytest.mark.parametrize(
    "tool_input",
    [{"path": "x", "offset": "ten"}, '{"path": "x", "offset": "ten"}'],
)
def test_a_read_file_object_with_a_bad_field_is_refused(tool_input: object):
    _refused(ReadFileInput, tool_input)


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (ReadFileInput, "path:run_checks.py"),
        (ReadFileInput, "path:."),
        (ReadFileInput, "path='x' offset=0 limit=None"),
        (GrepInput, "pattern: def"),
        (GrepInput, "pattern='**/*.py'"),
        (GrepInput, 'pattern="Traceback|error", path="", glob="**/*.py"'),
        (ShellInput, "timeout=5 sleep 1"),
        (StringInput, "input: hello"),
    ],
)
def test_text_written_as_the_schemas_own_fields_is_refused(schema, text: str):
    error = _refused(schema, text)
    assert "field=value" in str(error)
    assert error.raw_output == text


def test_a_misnamed_dict_for_a_single_field_schema_is_refused():
    _refused(CalculatorInput, {"expr": "2+2"})


def test_a_misnamed_dict_for_a_worker_subtask_is_refused():
    _refused(WorkerSubtaskInput, {"task": "summarize the report"})


def test_a_string_input_object_with_a_non_text_input_is_refused():
    _refused(StringInput, {"input": {"series": [1, 2]}})


def test_a_raw_code_string_for_a_two_field_schema_is_refused():
    _refused(CodeExecutionInput, "def add(a, b):\n    return a + b\n")


def test_a_json_string_for_a_multi_required_schema_keeps_pydantics_message():
    error = _refused(_PairInput, '{"a": "only-a"}')
    assert "b" in str(error)
    assert "Field required" in str(error)


# Delivered.


def test_a_string_input_tool_receives_a_json_object_as_text():
    payload = {"data": {"x": [1, 2], "y": [3, 4]}}
    tool, _ = _run(StringInput, payload)
    assert json.loads(tool.received[0].input) == payload


def test_a_string_input_tool_receives_a_json_object_string_verbatim():
    text = '{"data": {"x": [1, 2]}}'
    tool, _ = _run(StringInput, text)
    assert tool.received[0].input == text


@pytest.mark.parametrize(
    "command",
    ["timeout 5 sleep 1", "command -v python3", "PATH=/x cmd", "ls -la", "FOO=bar ls"],
)
def test_free_text_commands_are_wrapped_verbatim(command: str):
    tool, _ = _run(ShellInput, command)
    assert tool.received[0].command == command
    assert tool.received[0].timeout is None


@pytest.mark.parametrize(
    ("schema", "text", "field"),
    [
        (ReadFileInput, "run_checks.py", "path"),
        (CalculatorInput, "2+2*3", "expression"),
        (CalculatorInput, "x = 3", "expression"),
        (WorkerSubtaskInput, "summarize the report in two lines", "subtask"),
    ],
)
def test_bare_values_are_wrapped_into_the_single_text_target(schema, text, field):
    tool, _ = _run(schema, text)
    assert getattr(tool.received[0], field) == text


def test_a_matching_dict_is_validated_directly():
    tool, _ = _run(ReadFileInput, {"path": "a.py", "offset": 2})
    assert tool.received[0].path == "a.py"
    assert tool.received[0].offset == 2


# What the model reads.


def test_the_batch_observation_of_a_refusal_carries_the_hint():
    tool = _recording_tool("read_file", ReadFileInput)
    registry = ToolRegistry()
    registry.register_tool(tool)
    results = asyncio.run(
        ToolExecutor(registry).aexecute_batch(
            [Action(tool_name="read_file", tool_input="path:run_checks.py")]
        )
    )
    assert tool.received == []
    assert results[0].succeeded is False
    assert "Expected input for" in results[0].observation
    assert "Example call" in results[0].observation


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (CalculatorInput, '{"expression": "integral(1/(x**200 + 1), x, 0, 1")}'),
        (ReadFileInput, "{'path': 'run_checks.py', 'offset': 0"),
        (StringInput, '{"input": "hello"'),
    ],
)
def test_broken_json_keyed_by_a_declared_field_is_refused(schema, text: str):
    error = _refused(schema, text)
    assert "not valid JSON" in str(error)
    assert error.raw_output == text


@pytest.mark.parametrize(
    ("schema", "text", "field"),
    [
        (ShellInput, "{ ls; echo done; }", "command"),
        (StringInput, '{"data": [1, 2', "input"),
        (CalculatorInput, "{2 + 3}", "expression"),
    ],
)
def test_brace_text_that_is_not_a_broken_schema_object_is_wrapped(
    schema, text: str, field: str
):
    tool, _ = _run(schema, text)
    assert getattr(tool.received[0], field) == text


class _AliasedInput(BaseModel):
    """Two required fields, one written under an alias only."""

    file_path: str = Field(alias="path")
    mode: str


@pytest.mark.parametrize("text", ["path=x.py mode=r", "path: x.py\nmode: r"])
def test_text_written_under_a_field_alias_is_refused(text: str):
    error = _refused(_AliasedInput, text)
    assert "field=value" in str(error)
    assert error.schema_hint


def test_broken_json_keyed_by_a_field_alias_is_refused():
    error = _refused(_AliasedInput, '{"path": "x.py", "mode": ')
    assert "not valid JSON" in str(error)
    assert error.schema_hint
