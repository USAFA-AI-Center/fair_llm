# <NOT_REVIEWED>
import ast
import asyncio
import math
import sys
import threading
from typing import Callable, Dict, Optional, Type

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.sandbox import IsolationLevel

try:
    import sympy
    from sympy import diff, integrate, symbols
except ImportError:
    missing_extra_error(extra="math", purpose="AdvancedCalculusTool", package="sympy")

_LOG10_2 = math.log10(2)

# The one serialization point for SymPy's process-wide caches when the tool
# evaluates on a worker thread.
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


def _split_arguments(inner: str) -> Optional[list[str]]:
    """Split a command's argument text at its top-level commas.

    A comma inside parentheses or brackets belongs to a nested call such as
    log(x, 2), so it does not end an argument; the nested text is then the
    expression grammar's to accept or refuse. None when the brackets do not
    balance, which means the command's own closing parenthesis does not end
    the text (text follows the call, or the call is not closed).
    """
    arguments: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(inner):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif char == "," and depth == 0:
            arguments.append(inner[start:index].strip())
            start = index + 1
    if depth != 0:
        return None
    arguments.append(inner[start:].strip())
    return arguments


class AdvancedCalculusTool(AbstractTool):
    """
    Symbolic differentiation and integration of single-variable expressions
    using SymPy.

    Commands are derivative(expr, var), integral(expr, var), and
    integral(expr, var, lower, upper). Expressions use Python-style math
    syntax, for example derivative(x**2 + sin(x), x).

    Every failure is raised, never returned as text: a command the tool
    cannot read (an unsupported command, the wrong number of arguments, text
    outside the expression grammar, a symbol named like a SymPy constant, a
    number beyond the size limit) is a ToolInputValidationError, and an
    expression SymPy cannot evaluate (an Integral or Derivative left anywhere
    in the result), a result with no value (nan, complex infinity, or the
    bounds of an integral that oscillates without converging), or an
    error inside SymPy, is a ToolInvocationError of the unknown kind. Both
    carry the tool's name, so the executor reports the call as failed.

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

    The expression is evaluated on a worker thread under one process-wide
    lock, so the event loop stays free. The tool declares
    IsolationLevel.BOUNDED, so once the executor holds a security manager
    with compute bounds configured (limits.compute, or the manager's own
    compute_bounds=) every dispatch runs in the bounded child, where the
    tool is rebuilt from this class and evaluates the same way; a tripped
    bound surfaces as ResourceExhaustedError at the tool boundary. The tool
    itself holds no sandbox code. A MemoryError is never rendered as error
    text: it leaves the tool, so the child reports its memory bound and an
    in-process run reports a typed tool failure. The bounded child is a
    resource bound, not isolation: it runs as the same user with the same
    reach, and it is fairlib's own code that runs there.
    """

    name = "advanced_calculus_tool"
    # The description shows whole commands only. A signature with placeholder
    # arguments is copied by a model as field names, and the one field is
    # expression.
    description = (
        "Computes derivatives and integrals with symbolic math. The expression "
        "field holds one whole command, for example derivative(x**2, x) for a "
        "derivative, integral(sin(x), x) for an indefinite integral, or "
        "integral(x**2, x, 0, 2) for the definite integral from 0 to 2. The "
        "function, the variable and any bounds are written inside the "
        "command, never as separate fields."
    )
    input_schema = CalculusInput
    output_schema = TextResult
    # Symbolic computation only; no I/O, no mutation.
    side_effect = SideEffect.READ_ONLY
    # Runs in the bounded child once a manager with compute bounds is bound
    # to the executor; in-process until then.
    isolation = IsolationLevel.BOUNDED

    async def acall(self, tool_input: CalculusInput) -> ToolOutput:
        """Run the calculus command and wrap its result in a TextResult.

        Raises:
            ToolInputValidationError: the command is unsupported, has the
                wrong number of arguments, or holds an expression outside the
                grammar or the size limit.
            ToolInvocationError: SymPy could not evaluate the expression.

        The expression is evaluated on a worker thread under the module
        lock. A thread cannot be cancelled: with no bounds configured a
        runaway expression keeps its thread busy and blocks interpreter
        exit, the cost of running unbounded. Under configured bounds the
        executor runs this same method inside the bounded child.
        """
        return TextResult(
            result=await asyncio.to_thread(self._compute_locked, tool_input.expression)
        )

    def _compute_locked(self, expression: str) -> str:
        """Evaluate under the module lock, one expression at a time."""
        with _COMPUTE_LOCK:
            return self._compute(expression)

    def _compute(self, expression: str) -> str:
        """
        Parse and run a calculus command string.

        Args:
            expression: The command, such as 'derivative(x**2, x)' or
                'integral(x**2, x, 0, 1)'.

        Returns:
            The result of the symbolic computation.

        Raises:
            ToolInputValidationError: the command cannot be read.
            ToolInvocationError: the computation failed.
        """
        try:
            expression = expression.strip()

            if expression.startswith("derivative("):
                return self._handle_derivative(expression)
            if expression.startswith("integral("):
                return self._handle_integral(expression)
            raise ToolInputValidationError(
                "Unsupported command. Use 'derivative(...)' or 'integral(...)'.",
                tool_name=self.name,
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

    def _not_computed(self, what: str, expr_str: str) -> ToolInvocationError:
        """The failure for an expression SymPy returned unevaluated."""
        return ToolInvocationError(
            f"Could not compute the {what} of {expr_str}: SymPy found no "
            "closed form, or the expression uses functions it cannot handle.",
            tool_name=self.name,
            kind=ToolInvocationError.Kind.UNKNOWN,
            retryable=False,
        )

    def _computed(self, value: sympy.Expr, what: str, expr_str: str) -> sympy.Expr:
        """Return a SymPy result that has a value, raising for one that does not.

        The check is structural, anywhere in the result: an Integral or a
        Derivative SymPy left unevaluated (whole or as a part, such as the
        Derivative(re(x), x) inside the derivative of abs(x)) is a
        computation that did not finish; an AccumBounds is SymPy's bound on
        the limit points of an integral that oscillates and does not
        converge, as for the integral of sin(x) from 0 to oo; and nan or zoo
        (complex infinity) is no value at all, as for the integral of 1/x
        from -1 to 1. An infinite oo or -oo is a value: the integral diverges
        to it.
        """
        if value.has(sympy.Integral, sympy.Derivative):
            raise self._not_computed(what, expr_str)
        if value.has(sympy.AccumBounds):
            raise ToolInvocationError(
                f"The {what} of {expr_str} does not converge: it oscillates, "
                "and SymPy gives only bounds on its limit points, not a value.",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.UNKNOWN,
                retryable=False,
            )
        if value.has(sympy.nan, sympy.zoo):
            raise ToolInvocationError(
                f"The {what} of {expr_str} has no value: SymPy's result is "
                "undefined (nan) or complex infinity (zoo).",
                tool_name=self.name,
                kind=ToolInvocationError.Kind.UNKNOWN,
                retryable=False,
            )
        return value

    def _arguments(self, command: str, name: str, example: str) -> list[str]:
        """The top-level arguments of a name(...) command that is the whole text."""
        arguments = (
            _split_arguments(command[len(name) + 1 : -1])
            if command.endswith(")")
            else None
        )
        if arguments is None:
            raise ToolInputValidationError(
                f"{name}(...) must be the whole command: one call whose closing "
                f"parenthesis ends the text, for example {example}.",
                tool_name=self.name,
            )
        return arguments

    def _handle_derivative(self, command: str) -> str:
        """
        Compute a derivative from a 'derivative(expr, var)' command.

        Returns:
            The derivative.
        """
        arguments = self._arguments(command, "derivative", "derivative(x**2, x)")
        if len(arguments) != 2:
            raise ToolInputValidationError(
                "derivative takes an expression and a variable, for example "
                "derivative(x**2, x).",
                tool_name=self.name,
            )
        expr_str, var_str = arguments

        var = self._parse_variable(var_str)
        expr = self._parse_expression(expr_str)
        derivative = self._text(self._computed(diff(expr, var), "derivative", expr_str))

        return (
            f"The derivative of {expr_str} with respect to {var_str} is: {derivative}"
        )

    def _handle_integral(self, command: str) -> str:
        """
        Compute an indefinite or definite integral from an 'integral(...)' command.

        Returns:
            The integral.
        """
        parts = self._arguments(command, "integral", "integral(sin(x), x)")
        if len(parts) not in (2, 4):
            raise ToolInputValidationError(
                "Invalid number of arguments for 'integral'. Expected 2 or 4: "
                "integral(expression, variable) or "
                "integral(expression, variable, lower, upper).",
                tool_name=self.name,
            )

        expr_str, var_str = parts[0], parts[1]
        var = self._parse_variable(var_str)
        expr = self._parse_expression(expr_str)

        if len(parts) == 2:
            result = self._text(
                self._computed(integrate(expr, var), "integral", expr_str)
            )
            return f"The indefinite integral of {expr_str} with respect to {var_str} is: {result}"

        a = self._parse_expression(parts[2])
        b = self._parse_expression(parts[3])
        self._check_definite_size(expr, a, b)
        result = self._text(
            self._computed(integrate(expr, (var, a, b)), "integral", expr_str)
        )
        return f"The definite integral of {expr_str} from {self._text(a)} to {self._text(b)} with respect to {var_str} is: {result}"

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
        return symbols(var_str)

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
            if node.id in _SYMPY_CONSTANT_NAMES:
                raise ToolInputValidationError(
                    f"'{node.id}' is the name SymPy prints for one of its "
                    "constants and cannot name a symbol; the constants are "
                    f"{', '.join(sorted(_CONSTANTS))}.",
                    tool_name=self.name,
                )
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
