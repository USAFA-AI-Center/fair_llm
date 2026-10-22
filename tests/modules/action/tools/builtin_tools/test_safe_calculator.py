# <NOT_REVIEWED>
"""SafeCalculatorTool refuses arithmetic it cannot do with a typed error."""

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    CalculatorInput,
    SafeCalculatorTool,
)


@pytest.mark.asyncio
async def test_division_by_zero_is_a_tool_invocation_error() -> None:
    tool = SafeCalculatorTool()
    with pytest.raises(ToolInvocationError) as caught:
        await tool.acall(CalculatorInput(expression="10 / 0"))
    assert caught.value.tool_name == "safe_calculator"
    assert "10 / 0" in str(caught.value)
    assert "division by zero" in str(caught.value)


@pytest.mark.asyncio
async def test_a_valid_expression_still_evaluates() -> None:
    result = await SafeCalculatorTool().acall(CalculatorInput(expression="10 / 2"))
    assert result.result == "The result of '10 / 2' is 5.0"
