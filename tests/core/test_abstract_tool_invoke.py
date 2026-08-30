"""AbstractTool.invoke matches executor wrap contract."""

import asyncio

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)


class _BoomInput(BaseModel):
    msg: str


class _BoomTool(AbstractTool):
    name = "boom"
    description = "raises"
    input_schema = _BoomInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _BoomInput) -> ToolOutput:
        raise ValueError(tool_input.msg)


def test_acall_propagates_raw_exception() -> None:
    tool = _BoomTool()
    with pytest.raises(ValueError, match="kaboom"):
        asyncio.run(tool.acall(_BoomInput(msg="kaboom")))


def test_invoke_wraps_raw_exception() -> None:
    tool = _BoomTool()
    with pytest.raises(ToolInvocationError) as ei:
        asyncio.run(tool.invoke(_BoomInput(msg="kaboom")))
    assert ei.value.tool_name == "boom"
    assert ei.value.kind is ToolInvocationError.Kind.UNKNOWN


class _OkInput(BaseModel):
    msg: str


class _OkTool(AbstractTool):
    name = "ok"
    description = "returns text"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return TextResult(result=tool_input.msg)


class _BadReturnTool(AbstractTool):
    name = "bad_return"
    description = "returns wrong type"
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return object()  # type: ignore[return-value]


def test_invoke_passes_through_successful_result() -> None:
    tool = _OkTool()
    result = asyncio.run(tool.invoke(_OkInput(msg="hello")))
    assert isinstance(result, TextResult)
    assert result.result == "hello"


def test_invoke_rejects_non_tool_output() -> None:
    tool = _BadReturnTool()
    with pytest.raises(ToolInvocationError, match="non-ToolOutput"):
        asyncio.run(tool.invoke(_OkInput(msg="x")))


class _ParamTool(AbstractTool[_OkInput]):
    name = "param_ok"
    description = "A tool parameterized with its input model."
    input_schema = _OkInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: _OkInput) -> ToolOutput:
        return TextResult(result=tool_input.msg)


def test_a_parameterized_subclass_runs_and_subscripts() -> None:
    # AbstractTool is generic in its input model; a parameterized subclass
    # behaves identically at runtime and the subscription itself is usable.
    result = asyncio.run(_ParamTool().invoke(_OkInput(msg="typed")))
    assert isinstance(result, TextResult)
    assert result.result == "typed"
    assert issubclass(_ParamTool, AbstractTool)
    assert AbstractTool[_OkInput] is not None
