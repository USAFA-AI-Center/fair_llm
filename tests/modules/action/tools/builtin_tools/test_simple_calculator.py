# tests/modules/action/tools/builtin_tools/test_simple_calculator.py
"""SimpleCalculatorTool returns a typed number and refuses, with a typed error,
arithmetic it cannot do."""

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.action.tools.builtin_tools.simple_calculator import (
    CalculatorInput,
    CalculatorResult,
    SimpleCalculatorTool,
)
from tests.tool_context import call_context


@pytest.mark.asyncio
async def test_division_by_zero_is_a_tool_invocation_error() -> None:
    tool = SimpleCalculatorTool()
    with pytest.raises(ToolInvocationError) as caught:
        await tool.acall(CalculatorInput(expression="10 / 0"), call_context(tool))
    assert caught.value.tool_name == "simple_calculator"
    assert "10 / 0" in str(caught.value)
    assert "division by zero" in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expression", "value", "kind", "shown"),
    [
        ("10 / 2", 5, int, "5"),
        ("1024 / 256", 4, int, "4"),
        ("144 / 12 + 50", 62, int, "62"),
        ("2.0 * 3", 6, int, "6"),
        ("7 / 2", 3.5, float, "3.5"),
        ("1e300 * 1", 1e300, float, "1e+300"),
        ("9007199254740992 / 1", 2.0**53, float, "9007199254740992.0"),
        ("-8 / 2", -4, int, "-4"),
        ("1e308 * 10", float("inf"), float, "inf"),
    ],
)
async def test_a_whole_number_result_is_an_int_and_any_other_a_float(
    expression: str, value: float, kind: type, shown: str
) -> None:
    result = await SimpleCalculatorTool().acall(
        CalculatorInput(expression=expression), call_context(SimpleCalculatorTool())
    )
    assert isinstance(result, CalculatorResult)
    assert result.value == value and type(result.value) is kind
    assert result.render() == f"The result of '{expression}' is {shown}"


@pytest.mark.asyncio
async def test_an_int_result_is_a_typed_int_and_renders_without_a_decimal() -> None:
    result = await SimpleCalculatorTool().acall(
        CalculatorInput(expression="86 + 409"), call_context(SimpleCalculatorTool())
    )
    assert type(result) is CalculatorResult
    assert result.expression == "86 + 409"
    assert result.value == 495 and type(result.value) is int
    assert result.render() == "The result of '86 + 409' is 495"


@pytest.mark.asyncio
async def test_a_float_result_is_a_typed_float_and_renders_as_today() -> None:
    result = await SimpleCalculatorTool().acall(
        CalculatorInput(expression="86.40 + 23.10"),
        call_context(SimpleCalculatorTool()),
    )
    assert type(result) is CalculatorResult
    assert result.value == 86.40 + 23.10 and type(result.value) is float
    assert result.render() == f"The result of '86.40 + 23.10' is {86.40 + 23.10}"


def test_the_calculator_declares_its_typed_output() -> None:
    assert SimpleCalculatorTool.output_schema is CalculatorResult


@pytest.mark.asyncio
@pytest.mark.parametrize("expression", ["True + 1", "-False", "2 * (True)"])
async def test_a_bool_constant_is_refused(expression: str) -> None:
    with pytest.raises(ToolInvocationError, match="Only numeric constants"):
        await SimpleCalculatorTool().acall(
            CalculatorInput(expression=expression), call_context(SimpleCalculatorTool())
        )
