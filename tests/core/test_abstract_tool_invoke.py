"""AbstractTool.invoke matches executor wrap contract (capstone #10)."""

import asyncio

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult, ToolOutput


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
