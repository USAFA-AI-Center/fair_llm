# <NOT_REVIEWED>
# tests/core/test_tool_run_start.py
"""The run boundary on the tool contract: on_run_start and ToolExecutor.run."""

import asyncio
from typing import List

import pytest
from pydantic import BaseModel

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
)


class _Input(BaseModel):
    text: str


class _PlainTool(AbstractTool):
    name = "plain"
    description = "Keeps no run-scoped state."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self) -> None:
        self.calls = 0

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        self.calls += 1
        return TextResult(result=tool_input.text)


def test_on_run_start_by_default_does_nothing():
    tool = _PlainTool()
    tool.calls = 3
    assert asyncio.run(tool.on_run_start(ToolRunContext(run_id="r1"))) is None
    assert tool.calls == 3


@pytest.mark.asyncio
async def test_run_calls_every_registered_tool_in_registration_order():
    started: List[tuple] = []

    def recording(tool_name: str) -> AbstractTool:
        class _Recording(_PlainTool):
            name = tool_name

            async def on_run_start(self, context: ToolRunContext) -> None:
                started.append((self.name, context.run_id))

        return _Recording()

    registry = ToolRegistry()
    for tool_name in ("zeta", "alpha", "mid"):
        registry.register_tool(recording(tool_name))
    registry.register_tool(_PlainTool())
    async with ToolExecutor(registry).run(run_id="run-7"):
        pass
    assert started == [("zeta", "run-7"), ("alpha", "run-7"), ("mid", "run-7")]
