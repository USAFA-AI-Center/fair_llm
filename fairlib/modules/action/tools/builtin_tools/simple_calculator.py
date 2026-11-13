# <REVIEWED_APPROVED>
# fairlib/modules/action/tools/builtin_tools/simple_calculator.py

import ast
import operator as op

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exception_text
from fairlib.core.types import SideEffect, Taint, ToolCallContext, ToolOutput


class CalculatorInput(BaseModel):
    """The arithmetic expression to evaluate."""

    expression: str = Field(
        description="An arithmetic expression, e.g. '10 + 5 * (2 - 3)'."
    )


class CalculatorResult(ToolOutput):
    """The value an expression evaluated to, with the expression itself.

    value is an int when the result is a whole number and a float otherwise,
    so 1024 / 256 renders 4, never 4.0.
    """

    expression: str
    value: int | float

    def render(self) -> str:
        return f"The result of '{self.expression}' is {self.value}"


class SimpleCalculatorTool(AbstractTool):
    """
    Evaluates arithmetic expressions by walking their AST, so no code is
    executed. Supports +, -, *, /, and parentheses.
    """

    name = "simple_calculator"
    description = (
        "Evaluate a basic arithmetic expression. Supports +, -, *, / operators "
        "and parentheses."
    )
    input_schema = CalculatorInput
    output_schema = CalculatorResult
    side_effect = SideEffect.READ_ONLY
    # Its results hold only the model's expression and the value computed.
    output_taint = Taint.CLEAN

    def __init__(self):
        self._operators = {
            ast.Add: op.add,
            ast.Sub: op.sub,
            ast.Mult: op.mul,
            ast.Div: op.truediv,
            ast.USub: op.neg,
            ast.UAdd: op.pos,
        }

    async def acall(
        self, tool_input: CalculatorInput, context: ToolCallContext
    ) -> ToolOutput:
        """Evaluate the expression and return its value as a CalculatorResult."""
        expression = tool_input.expression
        try:
            expr_ast = ast.parse(expression, mode="eval")
            result = self._eval(expr_ast.body)
        except ToolInvocationError:
            raise
        except (SyntaxError, ArithmeticError) as e:
            reason = exception_text(e)
            raise ToolInvocationError(
                f"Could not evaluate expression '{expression}': {reason}",
                tool_name=self.name,
                raw_output=reason,
            ) from e
        if isinstance(result, float) and result.is_integer() and abs(result) < 2**53:
            result = int(result)
        return CalculatorResult(expression=expression, value=result)

    def _eval(self, node):
        """Recursively evaluate an AST node, allowing only numbers and the supported operators."""
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left)
            right = self._eval(node.right)
            operator_type = type(node.op)
            if operator_type in self._operators:
                return self._operators[operator_type](left, right)
            else:
                raise ToolInvocationError(
                    f"Unsupported operator: {operator_type}", tool_name=self.name
                )

        elif isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand)
            operator_type = type(node.op)
            if operator_type in self._operators:
                return self._operators[operator_type](operand)
            else:
                raise ToolInvocationError(
                    f"Unsupported unary operator: {operator_type}", tool_name=self.name
                )

        elif isinstance(node, ast.Constant):
            # bool is a subclass of int, so a True or False constant is refused here.
            if isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool
            ):
                return node.value
            else:
                raise ToolInvocationError(
                    "Only numeric constants are allowed", tool_name=self.name
                )

        else:
            raise ToolInvocationError(
                f"Unsupported expression node: {type(node).__name__}",
                tool_name=self.name,
            )
