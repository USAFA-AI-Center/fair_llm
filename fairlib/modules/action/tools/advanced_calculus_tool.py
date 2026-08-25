# action/tools/builtin_tools/advanced_calculus_tool.py

from pydantic import BaseModel, Field
from sympy import diff, integrate, symbols, sympify
from sympy.core.sympify import SympifyError

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)


class CalculusInput(BaseModel):
    """A symbolic calculus command."""

    expression: str = Field(
        description="A calculus command such as 'derivative(x**2, x)' or 'integral(x**2, x, 0, 1)'."
    )


class AdvancedCalculusTool(AbstractTool):
    """
    Symbolic differentiation and integration of single-variable expressions
    using SymPy.

    Commands are derivative(expr, var), integral(expr, var), and
    integral(expr, var, lower, upper). Expressions use Python-style math
    syntax, for example derivative(x**2 + sin(x), x).
    """

    name = "advanced_calculus_tool"
    description = (
        "A tool for computing derivatives and integrals using symbolic math. "
        "Supports:\n"
        "  - Derivatives: 'derivative(expr, x)'\n"
        "  - Indefinite integrals: 'integral(expr, x)'\n"
        "  - Definite integrals: 'integral(expr, x, a, b)'\n"
        "Examples:\n"
        "  derivative(x**2, x)\n"
        "  integral(sin(x), x)\n"
        "  integral(x**2, x, 0, 2)"
    )
    input_schema = CalculusInput
    output_schema = TextResult
    # Symbolic computation only; no I/O, no mutation.
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: CalculusInput) -> ToolOutput:
        """Run the calculus command and wrap its result in a TextResult.

        The symbolic computation reports unsupported commands and failed
        evaluations as descriptive observation text, which the agent reads and
        reacts to, so those are returned as TextResult rather than raised.
        """
        return TextResult(result=self._compute(tool_input.expression))

    def _compute(self, expression: str) -> str:
        """
        Parse and run a calculus command string.

        Args:
            expression: The command, such as 'derivative(x**2, x)' or
                'integral(x**2, x, 0, 1)'.

        Returns:
            The result of the symbolic computation, or an error message.
        """
        try:
            expression = expression.strip()

            if expression.startswith("derivative("):
                return self._handle_derivative(expression)
            elif expression.startswith("integral("):
                return self._handle_integral(expression)
            else:
                return "Error: Unsupported command. Use 'derivative(...)' or 'integral(...)'."
        except Exception as e:
            return f"Error: Failed to compute expression. Details: {e}"

    def _handle_derivative(self, command: str) -> str:
        """
        Compute a derivative from a 'derivative(expr, var)' command.

        Returns:
            The derivative, or an error message.
        """
        try:
            inner = command[len("derivative(") : -1]

            expr_str, var_str = [s.strip() for s in inner.split(",")]

            var = symbols(var_str)

            expr = sympify(expr_str)

            derivative = diff(expr, var)

            # A result still wrapped in Derivative(...) means SymPy could not evaluate it.
            if str(derivative).startswith("Derivative("):
                return f"Error: Failed to compute derivative of {expr_str}. The expression may contain unsupported functions."

            return f"The derivative of {expr_str} with respect to {var_str} is: {derivative}"

        except (ValueError, SympifyError) as e:
            return f"Error parsing derivative expression. Details: {e}"

    def _handle_integral(self, command: str) -> str:
        """
        Compute an indefinite or definite integral from an 'integral(...)' command.

        Returns:
            The integral, or an error message.
        """
        try:
            inner = command[len("integral(") : -1]

            parts = [s.strip() for s in inner.split(",")]

            expr_str, var_str = parts[0], parts[1]
            var = symbols(var_str)

            expr = sympify(expr_str)

            if len(parts) == 2:
                result = integrate(expr, var)
                # A result still wrapped in Integral(...) means SymPy could not evaluate it.
                if str(result).startswith("Integral("):
                    return f"Error: Failed to compute integral of {expr_str}. The expression may contain unsupported functions."
                return f"The indefinite integral of {expr_str} with respect to {var_str} is: {result}"
            elif len(parts) == 4:
                a = sympify(parts[2])
                b = sympify(parts[3])
                result = integrate(expr, (var, a, b))
                if str(result).startswith("Integral("):
                    return f"Error: Failed to compute integral of {expr_str}. The expression may contain unsupported functions."
                return f"The definite integral of {expr_str} from {a} to {b} with respect to {var_str} is: {result}"
            else:
                return "Error: Invalid number of arguments for 'integral'. Expected 2 or 4."

        except (ValueError, SympifyError) as e:
            return f"Error parsing integral expression. Details: {e}"
