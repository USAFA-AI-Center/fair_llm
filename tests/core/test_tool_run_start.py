# <NOT_REVIEWED>
"""The run boundary on the tool contract: on_run_start and AbstractToolExecutor.start_run."""

from typing import List

from pydantic import BaseModel

from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.types import SideEffect, TextResult, ToolOutput, ToolRunContext
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry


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

    async def acall(self, tool_input: _Input) -> ToolOutput:
        self.calls += 1
        return TextResult(result=tool_input.text)


def test_on_run_start_by_default_does_nothing():
    tool = _PlainTool()
    tool.calls = 3
    assert tool.on_run_start(ToolRunContext(run_id="r1")) is None
    assert tool.calls == 3


def test_start_run_calls_every_registered_tool_in_registration_order():
    started: List[tuple] = []

    def recording(tool_name: str) -> AbstractTool:
        class _Recording(_PlainTool):
            name = tool_name

            def on_run_start(self, context: ToolRunContext) -> None:
                started.append((self.name, context.run_id))

        return _Recording()

    registry = ToolRegistry()
    for tool_name in ("zeta", "alpha", "mid"):
        registry.register_tool(recording(tool_name))
    registry.register_tool(_PlainTool())
    ToolExecutor(registry).start_run(ToolRunContext(run_id="run-7"))
    assert started == [("zeta", "run-7"), ("alpha", "run-7"), ("mid", "run-7")]
