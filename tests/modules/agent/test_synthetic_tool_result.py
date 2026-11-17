# tests/modules/agent/test_synthetic_tool_result.py
import asyncio

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import synthetic_tool_observation
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect, StringInput, ToolCallContext, ToolOutput
from tests.dispatching import dispatch_batch, dispatch_one


def test_a_dispatched_call_without_a_result_says_no_result_exists():
    obs = synthetic_tool_observation("calc", "result withheld")
    assert obs == (
        "Tool 'calc' gave no result: result withheld. "
        "There is no result from it; do not state or guess one."
    )


def test_the_observation_never_describes_history_plumbing():
    obs = synthetic_tool_observation("calc", "why")
    assert "pairing" not in obs
    assert "synthetic" not in obs.lower()


class _NoneRenderOutput(ToolOutput):
    # A deliberate Liskov violation for a misbehaving tool double.
    def render(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return None


class _NoneRenderTool(AbstractTool):
    name = "null_render"
    description = "Returns a ToolOutput whose render() is None."
    input_schema = StringInput
    output_schema = _NoneRenderOutput
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return _NoneRenderOutput()


def _executor_with(*tools) -> ToolExecutor:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return ToolExecutor(registry)


def test_executor_none_render_raises_typed_failure():
    ex = _executor_with(_NoneRenderTool())
    with pytest.raises(ToolInvocationError) as excinfo:
        asyncio.run(dispatch_one(ex, "null_render", {"input": "hello"}))
    assert "no result from it" in str(excinfo.value).lower()
    assert "Tool 'null_render' gave no result" in str(excinfo.value)
    assert excinfo.value.tool_name == "null_render"


def test_executor_batch_none_render_marks_failure():
    ex = _executor_with(_NoneRenderTool())
    results = asyncio.run(
        dispatch_batch(
            ex, [Action(tool_name="null_render", tool_input={"input": "hi"})]
        )
    )
    assert len(results) == 1
    assert "no result from it" in results[0].observation.lower()
    assert "Tool 'null_render' gave no result" in results[0].observation
    assert results[0].succeeded is False
