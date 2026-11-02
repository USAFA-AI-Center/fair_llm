# <NOT_REVIEWED>
"""SafeCalculatorTool returns a typed number and refuses, with a typed error,
arithmetic it cannot do."""

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.action.tools.builtin_tools.safe_calculator import (
    CalculatorInput,
    CalculatorResult,
    SafeCalculatorTool,
)
from tests.tool_context import call_context


@pytest.mark.asyncio
async def test_division_by_zero_is_a_tool_invocation_error() -> None:
    tool = SafeCalculatorTool()
    with pytest.raises(ToolInvocationError) as caught:
        await tool.acall(CalculatorInput(expression="10 / 0"), call_context(tool))
    assert caught.value.tool_name == "safe_calculator"
    assert "10 / 0" in str(caught.value)
    assert "division by zero" in str(caught.value)


@pytest.mark.asyncio
async def test_a_valid_expression_still_evaluates() -> None:
    result = await SafeCalculatorTool().acall(
        CalculatorInput(expression="10 / 2"), call_context(SafeCalculatorTool())
    )
    assert result.render() == "The result of '10 / 2' is 5.0"


@pytest.mark.asyncio
async def test_an_int_result_is_a_typed_int_and_renders_without_a_decimal() -> None:
    result = await SafeCalculatorTool().acall(
        CalculatorInput(expression="86 + 409"), call_context(SafeCalculatorTool())
    )
    assert type(result) is CalculatorResult
    assert result.expression == "86 + 409"
    assert result.value == 495 and type(result.value) is int
    assert result.render() == "The result of '86 + 409' is 495"


@pytest.mark.asyncio
async def test_a_float_result_is_a_typed_float_and_renders_as_today() -> None:
    result = await SafeCalculatorTool().acall(
        CalculatorInput(expression="86.40 + 23.10"), call_context(SafeCalculatorTool())
    )
    assert type(result) is CalculatorResult
    assert result.value == 86.40 + 23.10 and type(result.value) is float
    assert result.render() == f"The result of '86.40 + 23.10' is {86.40 + 23.10}"


def test_the_calculator_declares_its_typed_output() -> None:
    assert SafeCalculatorTool.output_schema is CalculatorResult


@pytest.mark.asyncio
@pytest.mark.parametrize("expression", ["True + 1", "-False", "2 * (True)"])
async def test_a_bool_constant_is_refused(expression: str) -> None:
    with pytest.raises(ToolInvocationError, match="Only numeric constants"):
        await SafeCalculatorTool().acall(
            CalculatorInput(expression=expression), call_context(SafeCalculatorTool())
        )
