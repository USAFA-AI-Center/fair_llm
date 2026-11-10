# <NOT_REVIEWED>
# fairlib/modules/action/tools/advanced_calculus_tool.py
import ast
import asyncio
import math
from typing import Callable, Dict, Literal, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import bounded, exception_text, exception_type_name
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.sandbox import IsolationLevel
from fairlib.core.types import SideEffect, Taint, ToolCallContext, ToolOutput

try:
    import sympy
    from sympy import diff, integrate
except ImportError:
    missing_extra_error(extra="math", purpose="AdvancedCalculusTool", package="sympy")


class CalculusInput(BaseModel):
    """A derivative or an integral of one expression in one variable.

    A JSON number in a field is read as its text, so a bound sent as 0 is
    the bound 0, and space around a field's text is ignored.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True, str_strip_whitespace=True)

    operation: Literal["derivative", "integral"] = Field(description="What to compute.")
    expression: str = Field(
        description="The function in Python math syntax, e.g. 'x**2 + sin(x)'."
    )
    variable: str = Field(
        description="The variable to differentiate or integrate by, e.g. 'x'."
    )
    lower: Optional[str] = Field(
        default=None,
        description=(
            "Lower bound of a definite integral, e.g. '0'. Give lower and "
            "upper together; omit both for an indefinite integral or a "
            "derivative."
        ),
    )
    upper: Optional[str] = Field(
        default=None,
        description="Upper bound of a definite integral, e.g. 'pi' or 'oo'.",
    )

    @model_validator(mode="after")
    def _bounds_fit_the_operation(self) -> "CalculusInput":
        """Refuse one bound without the other, and bounds on a derivative."""
        if (self.lower is None) != (self.upper is None):
            raise PydanticCustomError(
                "calculus_one_bound",
                "lower and upper are given together for a definite integral, "
                "or not at all",
            )
        if self.operation == "derivative" and self.lower is not None:
            raise PydanticCustomError(
                "calculus_derivative_bounds",
                "a derivative takes no bounds; omit lower and upper",
            )
        return self


class CalculusResult(ToolOutput):
    """A computed derivative or integral, with the input it answers.

    value is SymPy's text for the result. lower and upper are SymPy's text
    for the bounds of a definite integral, and None otherwise.
    """

    operation: Literal["derivative", "integral"]
    expression: str
    variable: str
    lower: Optional[str] = None
    upper: Optional[str] = None
    value: str

    def render(self) -> str:
        respect = f"with respect to {self.variable} is: {self.value}"
        if self.operation == "derivative":
            return f"The derivative of {self.expression} {respect}"
        if self.lower is None or self.upper is None:
            return f"The indefinite integral of {self.expression} {respect}"
        return (
            f"The definite integral of {self.expression} from {self.lower} "
            f"to {self.upper} {respect}"
        )


# The whole grammar an expression may use. Anything outside these tables
# (attribute access, subscripts, keyword arguments, lambdas, comprehensions,
# strings, names called as functions that are not listed) is rejected before
# any SymPy object is built, so model-authored text never reaches an eval.
_BINARY_OPERATORS: Dict[
    Type[ast.operator], Callable[[sympy.Expr, sympy.Expr], sympy.Expr]
] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}

_UNARY_OPERATORS: Dict[Type[ast.unaryop], Callable[[sympy.Expr], sympy.Expr]] = {
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: +a,
}

_CONSTANTS: Dict[str, sympy.Expr] = {
    "pi": sympy.pi,
    "E": sympy.E,
    "oo": sympy.oo,
}

# Names SymPy prints for its own constants. A symbol with one of these names
# would render exactly like the constant (a variable named zoo prints as
# complex infinity, one named I as the imaginary unit), so a result could not
# be read back; such a name is refused as a symbol or a variable. The names
# in _CONSTANTS are the constants themselves.
_SYMPY_CONSTANT_NAMES = frozenset(
    str(value)
    for value in (
        sympy.zoo,
        sympy.nan,
        sympy.I,
        sympy.EulerGamma,
        sympy.Catalan,
        sympy.GoldenRatio,
        sympy.TribonacciConstant,
    )
)

_FUNCTIONS: Dict[str, Callable[..., sympy.Expr]] = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "cot": sympy.cot,
    "sec": sympy.sec,
    "csc": sympy.csc,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "acot": sympy.acot,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "asinh": sympy.asinh,
    "acosh": sympy.acosh,
    "atanh": sympy.atanh,
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    # sqrt takes a second SymPy control parameter; the allowlist admits one argument.
    "sqrt": lambda a: sympy.sqrt(a),
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
}

# The most characters of a model's dotted name a refusal quotes back.
_DOTTED_NAME_CHARS = 80


class AdvancedCalculusTool(AbstractTool):
    """Symbolic derivatives and integrals of one expression in one variable, with SymPy.

    The expression and the bounds are read with the ast module and built into
    SymPy objects over a fixed allowlist; SymPy's own string parser
    (sympify) falls back to eval, so it never sees the model-authored text.

    Every failure is raised, never returned as text: text outside the grammar
    or a variable that is not a plain name is a ToolInputValidationError, and
    a result SymPy could not finish or that has no value is a
    ToolInvocationError of the unknown kind.

    The tool declares IsolationLevel.BOUNDED: with compute bounds configured
    (limits.compute, or a security manager's compute_bounds) every call runs
    in a bounded child, which stops a runaway computation at its bound (a
    resource bound, not isolation). With none configured it runs in-process.
    """

    name = "advanced_calculus_tool"
    description = (
        "Computes the derivative or the integral of a function of one variable "
        "with symbolic math. An integral with lower and upper bounds is "
        "definite; without them it is indefinite."
    )
    input_schema = CalculusInput
    output_schema = CalculusResult
    # Symbolic computation only; no I/O, no mutation.
    side_effect = SideEffect.READ_ONLY
    isolation = IsolationLevel.BOUNDED
    # Its results hold only the model's expression and the value computed.
    output_taint = Taint.CLEAN

    async def acall(
        self, tool_input: CalculusInput, context: ToolCallContext
    ) -> ToolOutput:
        """Compute the derivative or integral on a worker thread, so the event loop stays free.

        Raises:
            ToolInputValidationError: a field is outside the expression
                grammar, or the variable is not a plain name.
            ToolInvocationError: SymPy could not compute a value.
        """
        return await asyncio.to_thread(self._compute, tool_input)

    def _compute(self, request: CalculusInput) -> CalculusResult:
        """Parse the fields, compute with SymPy, and return the typed result."""
        try:
            variable = self._parse_variable(request.variable)
            expression = self._parse_expression(request.expression)
            lower: Optional[str] = None
            upper: Optional[str] = None
            if request.operation == "derivative":
                value = diff(expression, variable)
            elif request.lower is None or request.upper is None:
                value = integrate(expression, variable)
            else:
                a = self._parse_expression(request.lower)
                b = self._parse_expression(request.upper)
                lower, upper = str(a), str(b)
                value = integrate(expression, (variable, a, b))
            computed = self._computed(value, request.operation, request.expression)
            return CalculusResult(
                operation=request.operation,
                expression=request.expression,
                variable=request.variable,
                lower=lower,
                upper=upper,
                value=str(computed),
            )
        except (MemoryError, ToolInvocationError):
            # A typed failure is already the tool's own; exhaustion is never
            # a tool error here: in the bounded child it is the memory bound,
            # in-process the executor makes it a typed tool failure.
            raise
        except Exception as e:
            detail = exception_text(e) or exception_type_name(e)
            raise ToolInvocationError(
                f"Failed to compute the expression. Details: {detail}",
                tool_name=self.name,
                raw_output=detail,
                kind=ToolInvocationError.Kind.UNKNOWN,
                retryable=False,
            ) from e

    def _failure(self, message: str) -> ToolInvocationError:
        return ToolInvocationError(
            message,
            tool_name=self.name,
            kind=ToolInvocationError.Kind.UNKNOWN,
            retryable=False,
        )

    def _computed(self, value: sympy.Expr, what: str, expr_str: str) -> sympy.Expr:
        """Return a SymPy result that has a value, raising for one that does not.

        The check looks anywhere in the result: an unevaluated Integral or
        Derivative (such as the Derivative(re(x), x) inside the derivative of
        abs(x)) did not finish; an AccumBounds bounds an integral that
        oscillates without converging (sin(x) from 0 to oo); nan or zoo is no
        value (1/x from -1 to 1). An infinite oo or -oo is a value.
        """
        if value.has(sympy.Integral, sympy.Derivative):
            raise self._failure(
                f"Could not compute the {what} of {expr_str}: SymPy found no "
                "closed form, or the expression uses functions it cannot handle."
            )
        if value.has(sympy.AccumBounds):
            raise self._failure(
                f"The {what} of {expr_str} does not converge: it oscillates, "
                "and SymPy gives only bounds on its limit points, not a value."
            )
        if value.has(sympy.nan, sympy.zoo):
            raise self._failure(
                f"The {what} of {expr_str} has no value: SymPy's result is "
                "undefined (nan) or complex infinity (zoo)."
            )
        return value

    def _parse_variable(self, var_str: str) -> sympy.Symbol:
        """Return the Symbol for a variable name; the name must be a plain identifier."""
        if (
            not var_str.isidentifier()
            or var_str in _CONSTANTS
            or var_str in _SYMPY_CONSTANT_NAMES
        ):
            raise ToolInputValidationError(
                f"'{var_str}' is not a variable name", tool_name=self.name
            )
        return sympy.Symbol(var_str)

    def _parse_expression(self, expr_str: str) -> sympy.Expr:
        """Translate expression text into a SymPy expression over the allowlist.

        Raises ToolInputValidationError for text that is not a Python
        expression, that the parser or the walker cannot hold (nesting depth,
        source size), or that uses a construct outside the allowlist.
        """
        try:
            tree = ast.parse(expr_str, mode="eval")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            # The parser reports source too deep for its stack as a
            # MemoryError of its own; that is a rejection of the text, not
            # exhaustion.
            raise self._not_an_expression(e) from e
        try:
            return self._build(tree.body)
        except MemoryError:
            # Most SymPy construction runs under this clause; exhaustion
            # leaves the tool so the child reports its memory bound.
            raise
        except (ValueError, RecursionError) as e:
            raise self._not_an_expression(e) from e

    def _not_an_expression(self, cause: BaseException) -> ToolInputValidationError:
        return ToolInputValidationError(
            "Not a valid expression: "
            f"{exception_text(cause) or exception_type_name(cause)}",
            tool_name=self.name,
        )

    def _build(self, node: ast.expr) -> sympy.Expr:
        """Recursively build the SymPy object for one allowlisted AST node."""
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](
                self._build(node.left), self._build(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](self._build(node.operand))

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolInputValidationError(
                    "Only numeric constants are allowed", tool_name=self.name
                )
            if isinstance(node.value, int):
                return sympy.Integer(node.value)
            if not math.isfinite(node.value):
                raise ToolInputValidationError(
                    "Only finite numeric constants are allowed", tool_name=self.name
                )
            return sympy.Float(node.value)

        if isinstance(node, ast.Name):
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            if node.id in _SYMPY_CONSTANT_NAMES:
                raise ToolInputValidationError(
                    f"'{node.id}' is the name SymPy prints for one of its "
                    "constants and cannot name a symbol; the constants are "
                    f"{', '.join(sorted(_CONSTANTS))}.",
                    tool_name=self.name,
                )
            return sympy.Symbol(node.id)

        if isinstance(node, ast.Attribute):
            dotted = bounded(ast.unparse(node), _DOTTED_NAME_CHARS)
            if node.attr in _CONSTANTS:
                raise ToolInputValidationError(
                    f"'{dotted}' is not supported: write the constant by its "
                    f"bare name, as {node.attr}.",
                    tool_name=self.name,
                )
            raise ToolInputValidationError(
                f"'{dotted}' is not supported: write a name bare, without a dot.",
                tool_name=self.name,
            )

        if isinstance(node, ast.Call):
            func = node.func
            supported = f"Supported functions: {', '.join(sorted(_FUNCTIONS))}"
            if isinstance(func, ast.Attribute):
                dotted = bounded(ast.unparse(func), _DOTTED_NAME_CHARS)
                if func.attr in _FUNCTIONS:
                    raise ToolInputValidationError(
                        f"'{dotted}' is not supported: write the function by its "
                        f"bare name, as {func.attr}(...).",
                        tool_name=self.name,
                    )
                raise ToolInputValidationError(
                    f"'{dotted}' is not supported: call a function by its bare "
                    f"name. {supported}",
                    tool_name=self.name,
                )
            if not isinstance(func, ast.Name):
                raise ToolInputValidationError(
                    "Only a function named by its bare name can be called. "
                    f"{supported}",
                    tool_name=self.name,
                )
            if func.id not in _FUNCTIONS:
                raise ToolInputValidationError(
                    f"Unsupported function '{func.id}'. {supported}",
                    tool_name=self.name,
                )
            if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                raise ToolInputValidationError(
                    f"'{func.id}' takes positional arguments only",
                    tool_name=self.name,
                )
            arguments = [self._build(arg) for arg in node.args]
            try:
                return _FUNCTIONS[func.id](*arguments)
            except TypeError as e:
                raise ToolInputValidationError(
                    f"'{func.id}' was called with the wrong number of arguments",
                    tool_name=self.name,
                ) from e

        raise ToolInputValidationError(
            f"Unsupported expression syntax: {type(node).__name__}",
            tool_name=self.name,
        )
