import ast
import asyncio
import math
import sys
import threading
from typing import Callable, Dict, Optional, Type

import sympy
from pydantic import BaseModel, Field
from sympy import diff, integrate, symbols

from fairlib.core.errors import (
    ConfigurationError,
    SandboxUnavailableError,
    ToolInputValidationError,
    ToolInvocationError,
)
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import exception_text, exception_type_name, type_name
from fairlib.core.sandbox import (
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    bounded_entry_point,
)
from fairlib.core.security_context import current_security_manager

_LOG10_2 = math.log10(2)

# The bounded child's entry point, a caller constant that is never derived
# from input. The child interpreter runs with -I, so the name resolves
# through the installed package.
ENTRY_POINT = "fairlib.modules.action.tools.advanced_calculus_tool:compute_expression"

# The one serialization point for SymPy's process-wide caches when the tool
# evaluates on a worker thread; the GraphingTool's plot lock is the precedent.
_COMPUTE_LOCK = threading.Lock()


class CalculusInput(BaseModel):
    """A symbolic calculus command."""

    expression: str = Field(
        description="A calculus command such as 'derivative(x**2, x)' or 'integral(x**2, x, 0, 1)'."
    )


# The whole grammar an expression may use. Anything outside these tables
# (attribute access, subscripts, keyword arguments, lambdas, comprehensions,
# strings, names called as functions that are not listed) is rejected before
# any SymPy object is built, so model-authored text never reaches an eval.
# Power is handled by AdvancedCalculusTool._power, which bounds the size of
# the numbers involved before SymPy computes anything.
_BINARY_OPERATORS: Dict[
    Type[ast.operator], Callable[[sympy.Expr, sympy.Expr], sympy.Expr]
] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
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


def _log10_magnitude(value: sympy.Rational) -> float:
    """log10 of the larger of a rational's numerator and denominator, from the
    integer's logarithm, so no integer-to-text conversion (which the
    interpreter itself limits) is ever attempted on a large value."""
    magnitude = max(abs(int(value.p)), abs(int(value.q)))
    return math.log10(magnitude) if magnitude > 1 else 0.0


def _float_log10_magnitude(value: sympy.Float) -> float:
    """log10 of a Float's magnitude, from its binary exponent, so a value far
    beyond a Python float's range is still measurable; inf when the logarithm
    itself is beyond a float."""
    _, _, exponent, bits = value._mpf_
    try:
        return float(exponent + bits) * _LOG10_2
    except OverflowError:
        return math.inf


def _largest_log10(value: sympy.Expr) -> float:
    """log10 of the largest number, rational or float, anywhere in a built
    value, 0.0 when it holds none. This is the one measure of "the numbers
    in this expression" that every size check uses, so a coefficient SymPy
    distributes or folds is measured wherever it ends up."""
    return max(
        [_log10_magnitude(r) for r in value.atoms(sympy.Rational)]
        + [_float_log10_magnitude(f) for f in value.atoms(sympy.Float)],
        default=0.0,
    )


def _exponent_over_limit(exponent: sympy.Expr, limit: int) -> bool:
    """True when the magnitude of a numeric exponent exceeds the digit limit.
    A Float exponent is measured from its binary exponent, so a float
    exponent of ten to the 4004 is refused exactly as the integer one is."""
    if exponent.is_Rational:
        return abs(int(exponent)) > limit
    if isinstance(exponent, sympy.Float):
        return _float_log10_magnitude(exponent) > math.log10(limit)
    return False


class AdvancedCalculusTool(AbstractTool):
    """
    Symbolic differentiation and integration of single-variable expressions
    using SymPy.

    Commands are derivative(expr, var), integral(expr, var), and
    integral(expr, var, lower, upper). Expressions use Python-style math
    syntax, for example derivative(x**2 + sin(x), x).

    Expressions are parsed with the ast module and translated node by node
    into SymPy objects over a fixed allowlist of operators, constants, and
    functions. SymPy's own string parser (sympify) is never called: it falls
    back to eval, and the expression text is model-authored.

    The size of every number the tool handles is bounded by the
    interpreter's own integer-literal digit limit (sys.get_int_max_str_digits,
    0 meaning no limit). One measure, the largest number (rational or
    float) anywhere in a value, is applied to every value the walker builds
    after SymPy builds it: a value holding a number with more digits than
    the limit, or a power whose exponent's integer part exceeds it (however
    SymPy composed or distributed it), is refused before any further
    computation. A power is also estimated from the largest number in its
    base before it is evaluated, a definite integral before integrating, and
    a result the interpreter cannot render within the limit is the same
    refusal. The rule bounds the size of the numbers SymPy builds and
    renders; the algorithmic cost of a symbolic computation on small numbers
    is SymPy's own.

    Where evaluation runs depends on the compute bounds. Under default
    settings (no limits.compute and no bounds= argument) the expression is
    evaluated on a worker thread under one process-wide lock, so the event
    loop stays free and the result is the in-process text. With bounds
    configured, from limits.compute or passed as bounds=, evaluation runs in
    a bounded child through the security manager, the ambient one bound for
    the dispatch or the one passed as security_manager=; a tripped bound
    surfaces as ResourceExhaustedError at the tool boundary. Configured
    bounds and no manager is SandboxUnavailableError: the tool never
    evaluates in-process under bounds it cannot enforce. The bounded child
    is a resource bound, not isolation: it runs as the same user with the
    same reach, and it is fairlib's own code that runs there.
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

    def __init__(
        self,
        *,
        bounds: Optional[ComputeBounds] = None,
        security_manager: Optional[AbstractSecurityManager] = None,
    ) -> None:
        """
        Args:
            bounds: A per-call opinion on the compute bounds, clamped to
                limits.compute at every call; None means the settings apply
                as they stand. The all-zero value is an opinion too and
                cannot widen past a configured ceiling.
            security_manager: The manager that runs the bounded child when
                no manager is bound for the dispatch. The ambient manager,
                which the executor and the agent bind, is consulted first.
        """
        if bounds is not None and type(bounds) is not ComputeBounds:
            raise ConfigurationError(
                f"bounds must be a ComputeBounds or None, not a {type_name(bounds)}."
            )
        if security_manager is not None and not isinstance(
            security_manager, AbstractSecurityManager
        ):
            raise ConfigurationError(
                "security_manager must be an AbstractSecurityManager or None, "
                f"not a {type_name(security_manager)}."
            )
        self._bounds = bounds
        self._security_manager = security_manager
        # Set only through _for_bounded_child, per tool instance: with it a
        # MemoryError leaves _compute and _parse_expression instead of being
        # rendered as error text, so the child reports the memory bound.
        self._memory_bounded = False

    @classmethod
    def _for_bounded_child(cls, memory_bounded: bool) -> "AdvancedCalculusTool":
        """The tool one call of the bounded entry point evaluates with.

        The flag lives on this instance alone, never on the module or the
        class, so a tool built afterwards in the same process renders a
        MemoryError as error text as it always has.
        """
        tool = cls()
        tool._memory_bounded = memory_bounded
        return tool

    async def acall(self, tool_input: CalculusInput) -> ToolOutput:
        """Run the calculus command and wrap its result in a TextResult.

        The symbolic computation reports unsupported commands, rejected
        syntax, and failed evaluations as descriptive observation text, which
        the agent reads and reacts to, so those are returned as TextResult
        rather than raised.

        With no effective bounds the expression is evaluated on a worker
        thread under the module lock. A thread cannot be cancelled: under
        default settings a runaway expression keeps its thread busy and
        blocks interpreter exit, the cost of running unbounded. With
        effective bounds the expression is evaluated in a bounded child;
        ResourceBoundExceededError, SandboxWorkerError and
        SandboxUnavailableError propagate unchanged, and the dispatch
        boundary reports the first as ResourceExhaustedError with this
        tool's name.
        """
        expression = tool_input.expression
        effective = ComputeBounds.effective(self._bounds)
        manager = current_security_manager()
        if manager is None:
            manager = self._security_manager
        if effective.is_unbounded():
            return TextResult(
                result=await asyncio.to_thread(self._compute_locked, expression)
            )
        if manager is None:
            raise self._sandbox_unavailable()
        # The per-call opinion goes to the manager, not the effective value:
        # the manager clamps to the settings itself, and clamping is
        # idempotent, so both sides hold the run to the same bounds.
        result = await manager.arun_bounded(
            ENTRY_POINT,
            {"expression": expression, "memory_bounded": effective.memory_bytes != 0},
            bounds=self._bounds,
        )
        return TextResult(result=self._render_result(result))

    def _sandbox_unavailable(self) -> SandboxUnavailableError:
        """The refusal for configured bounds with no manager to enforce them."""
        sources = []
        if self._bounds is not None and not self._bounds.is_unbounded():
            sources.append("bounds= passed to the tool")
        if not ComputeBounds.from_settings().is_unbounded():
            sources.append("limits.compute")
        return SandboxUnavailableError(
            f"{self.name} has compute bounds configured ({' and '.join(sources)}) "
            "and no security manager is bound to run the bounded child. Bind one "
            "on the ToolExecutor or pass security_manager= to the tool; the tool "
            "never evaluates in-process under configured bounds.",
            required=IsolationLevel.BOUNDED,
            available=(),
        )

    def _compute_locked(self, expression: str) -> str:
        """Evaluate under the module lock, one expression at a time."""
        with _COMPUTE_LOCK:
            return self._compute(expression)

    def _render_result(self, result: BoundedResult) -> str:
        """The observation text for what the bounded child produced.

        A raise inside the child is the tool's own error text, as it would
        be in-process. The child is not trusted to have returned text: a
        completed value of any other type is refused as a ToolInvocationError.
        """
        if result.raised is not None:
            return (
                "Error: Failed to compute expression. Details: "
                f"{result.raised.text or result.raised.type_name}"
            )
        if type(result.value) is not str:
            raise ToolInvocationError(
                "The bounded child returned a "
                f"{type_name(result.value)} where the calculus entry point "
                "returns text.",
                tool_name=self.name,
            )
        return result.value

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
        except MemoryError as e:
            # Under a memory bound the child reports the bound; otherwise
            # the exhaustion is error text like any other failure.
            if self._memory_bounded:
                raise
            return (
                "Error: Failed to compute expression. Details: "
                f"{exception_text(e) or exception_type_name(e)}"
            )
        except Exception as e:
            return (
                "Error: Failed to compute expression. Details: "
                f"{exception_text(e) or exception_type_name(e)}"
            )

    def _handle_derivative(self, command: str) -> str:
        """
        Compute a derivative from a 'derivative(expr, var)' command.

        Returns:
            The derivative, or an error message.
        """
        try:
            inner = command[len("derivative(") : -1]

            expr_str, var_str = [s.strip() for s in inner.split(",")]

            var = self._parse_variable(var_str)

            expr = self._parse_expression(expr_str)

            derivative = self._text(diff(expr, var))

            # A result still wrapped in Derivative(...) means SymPy could not evaluate it.
            if derivative.startswith("Derivative("):
                return f"Error: Failed to compute derivative of {expr_str}. The expression may contain unsupported functions."

            return f"The derivative of {expr_str} with respect to {var_str} is: {derivative}"

        except (ValueError, ToolInputValidationError) as e:
            return f"Error parsing derivative expression. Details: {exception_text(e)}"

    def _handle_integral(self, command: str) -> str:
        """
        Compute an indefinite or definite integral from an 'integral(...)' command.

        Returns:
            The integral, or an error message.
        """
        try:
            inner = command[len("integral(") : -1]

            parts = [s.strip() for s in inner.split(",")]

            if len(parts) not in (2, 4):
                return "Error: Invalid number of arguments for 'integral'. Expected 2 or 4."

            expr_str, var_str = parts[0], parts[1]
            var = self._parse_variable(var_str)

            expr = self._parse_expression(expr_str)

            if len(parts) == 2:
                result = self._text(integrate(expr, var))
                # A result still wrapped in Integral(...) means SymPy could not evaluate it.
                if result.startswith("Integral("):
                    return f"Error: Failed to compute integral of {expr_str}. The expression may contain unsupported functions."
                return f"The indefinite integral of {expr_str} with respect to {var_str} is: {result}"

            a = self._parse_expression(parts[2])
            b = self._parse_expression(parts[3])
            self._check_definite_size(expr, a, b)
            result = self._text(integrate(expr, (var, a, b)))
            if result.startswith("Integral("):
                return f"Error: Failed to compute integral of {expr_str}. The expression may contain unsupported functions."
            return f"The definite integral of {expr_str} from {self._text(a)} to {self._text(b)} with respect to {var_str} is: {result}"

        except (ValueError, ToolInputValidationError) as e:
            return f"Error parsing integral expression. Details: {exception_text(e)}"

    def _parse_variable(self, var_str: str) -> sympy.Symbol:
        """Return the Symbol for a variable name; the name must be a plain identifier."""
        if not var_str.isidentifier() or var_str in _CONSTANTS:
            raise ToolInputValidationError(
                f"'{var_str}' is not a variable name", tool_name=self.name
            )
        return symbols(var_str)

    def _parse_expression(self, expr_str: str) -> sympy.Expr:
        """Translate expression text into a SymPy expression over the allowlist.

        Raises ToolInputValidationError for text that is not a Python
        expression, that the parser or the walker cannot hold (nesting depth,
        source size), or that uses a construct outside the allowlist.
        """
        try:
            tree = ast.parse(expr_str, mode="eval")
            return self._build(tree.body)
        except MemoryError as e:
            # Most SymPy construction runs under this clause; under a memory
            # bound the exhaustion leaves the tool so the child reports it.
            if self._memory_bounded:
                raise
            raise self._not_an_expression(e) from e
        except (SyntaxError, ValueError, RecursionError) as e:
            raise self._not_an_expression(e) from e

    def _not_an_expression(self, cause: BaseException) -> ToolInputValidationError:
        return ToolInputValidationError(
            "Not a valid expression: "
            f"{exception_text(cause) or exception_type_name(cause)}",
            tool_name=self.name,
        )

    def _too_large(self, what: str) -> ToolInputValidationError:
        return ToolInputValidationError(
            f"{what} is too large to evaluate (the limit is "
            f"{sys.get_int_max_str_digits()} digits)",
            tool_name=self.name,
        )

    def _text(self, value: sympy.Expr) -> str:
        """Render a SymPy value, refusing one the interpreter cannot convert
        within the digit limit; the estimates on the way in keep evaluation
        cheap, and this keeps the result within the same rule."""
        try:
            return str(value)
        except ValueError as e:
            raise self._too_large("The result") from e

    def _check_size(self, value: sympy.Expr) -> sympy.Expr:
        """Return value, refusing a built value that holds a number beyond
        the digit limit anywhere in it, or a power whose exponent's integer
        part exceeds it.

        The check runs on the value SymPy produced, not on the operands, so an
        exponent SymPy composed from bounded parts ((x**4300)**4300,
        exp(n*log(x))) or a coefficient it distributed (a power of c times x
        becomes that power of c times that power of x) is measured after the
        fact.
        """
        limit = sys.get_int_max_str_digits()
        if not limit:
            return value
        if _largest_log10(value) >= limit:
            raise self._too_large("A number in the expression")
        for power in value.atoms(sympy.Pow):
            if _exponent_over_limit(power.exp, limit):
                raise self._too_large("An exponent in the expression")
        return value

    def _power(self, base: sympy.Expr, exponent: sympy.Expr) -> sympy.Expr:
        """Raise base to exponent within the digit limit.

        SymPy evaluates a numeric power eagerly, so 9**9**9 would otherwise
        spend the process computing a 370-million-digit integer; it extracts
        the integer part of a rational exponent the same way, and it
        distributes a power over a coefficient (a power of c times x becomes
        that power of c times that power of x). An exponent whose integer
        part exceeds the limit is refused whatever the base (an irrational
        base such as sqrt(2) still yields an exact integer power, and a
        symbolic base meets the exponent again under integration), and the
        power is estimated as exponent times the digits of the largest number
        in the base before it is evaluated.
        """
        limit = sys.get_int_max_str_digits()
        if limit and isinstance(exponent, (sympy.Rational, sympy.Float)):
            if _exponent_over_limit(exponent, limit):
                raise self._too_large("An exponent in the expression")
            if float(abs(exponent)) * _largest_log10(base) >= limit:
                raise self._too_large("A power in the expression")
        return self._check_size(base**exponent)

    def _check_definite_size(
        self, expr: sympy.Expr, lower: sympy.Expr, upper: sympy.Expr
    ) -> None:
        """Refuse a definite integral whose value would exceed the digit limit.

        Integrating raises the expression's largest power by one and
        evaluates it at the bounds, so the result's digits are estimated as
        that power plus one times the logarithm of the largest number in
        either bound, plus the digits of the largest number in the
        expression.
        """
        limit = sys.get_int_max_str_digits()
        if not limit:
            return
        bound_log10 = max(_largest_log10(lower), _largest_log10(upper))
        top_power = max(
            (
                abs(int(p.exp))
                for p in expr.atoms(sympy.Pow)
                if p.exp.is_Rational or isinstance(p.exp, sympy.Float)
            ),
            default=1,
        )
        estimate = (top_power + 1) * bound_log10 + _largest_log10(expr)
        if estimate >= limit:
            raise self._too_large("The definite integral")

    def _build(self, node: ast.expr) -> sympy.Expr:
        """Recursively build the SymPy object for one allowlisted AST node."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self._power(self._build(node.left), self._build(node.right))

        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return self._check_size(
                _BINARY_OPERATORS[type(node.op)](
                    self._build(node.left), self._build(node.right)
                )
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return self._check_size(
                _UNARY_OPERATORS[type(node.op)](self._build(node.operand))
            )

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolInputValidationError(
                    "Only numeric constants are allowed", tool_name=self.name
                )
            if isinstance(node.value, int):
                return self._check_size(sympy.Integer(node.value))
            if not math.isfinite(node.value):
                raise ToolInputValidationError(
                    "Only finite numeric constants are allowed", tool_name=self.name
                )
            return sympy.Float(node.value)

        if isinstance(node, ast.Name):
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            return sympy.Symbol(node.id)

        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Name):
                raise ToolInputValidationError(
                    f"Unsupported call target: {type(func).__name__}",
                    tool_name=self.name,
                )
            if func.id not in _FUNCTIONS:
                raise ToolInputValidationError(
                    f"Unsupported function '{func.id}'. Supported functions: "
                    f"{', '.join(sorted(_FUNCTIONS))}",
                    tool_name=self.name,
                )
            if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                raise ToolInputValidationError(
                    f"'{func.id}' takes positional arguments only",
                    tool_name=self.name,
                )
            arguments = [self._build(arg) for arg in node.args]
            try:
                result = _FUNCTIONS[func.id](*arguments)
            except TypeError as e:
                raise ToolInputValidationError(
                    f"'{func.id}' was called with the wrong number of arguments",
                    tool_name=self.name,
                ) from e
            return self._check_size(result)

        raise ToolInputValidationError(
            f"Unsupported expression syntax: {type(node).__name__}",
            tool_name=self.name,
        )


@bounded_entry_point
def compute_expression(expression: str, memory_bounded: bool = False) -> str:
    """Evaluate one calculus command in a bounded child; the entry point ENTRY_POINT names.

    Returns the text a plain AdvancedCalculusTool renders in-process. With
    memory_bounded True a MemoryError propagates out of both places the
    tool renders it as error text, so the child reports the memory bound
    instead of a completed error; with it False the text is the in-process
    text byte for byte.
    """
    return AdvancedCalculusTool._for_bounded_child(memory_bounded)._compute(expression)
