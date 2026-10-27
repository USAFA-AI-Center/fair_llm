# <NOT_REVIEWED>
import asyncio
import threading
import time
from contextlib import suppress
from typing import Optional

import pytest
import sympy
from pydantic import ValidationError
from sympy import simplify, sympify

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.modules.action.tools.advanced_calculus_tool import (
    AdvancedCalculusTool,
    CalculusInput,
    CalculusResult,
)


def _derivative(expression: str, variable: str = "x") -> CalculusInput:
    return CalculusInput(
        operation="derivative", expression=expression, variable=variable
    )


def _integral(
    expression: str,
    variable: str = "x",
    lower: Optional[str] = None,
    upper: Optional[str] = None,
) -> CalculusInput:
    return CalculusInput(
        operation="integral",
        expression=expression,
        variable=variable,
        lower=lower,
        upper=upper,
    )


def _result(request: CalculusInput) -> CalculusResult:
    """Run the tool over the typed contract and return its typed output."""
    output = asyncio.run(AdvancedCalculusTool().acall(request))
    assert type(output) is CalculusResult
    return output


def _refusal(request: CalculusInput) -> ToolInvocationError:
    """Run the tool over the typed contract and return the failure it raises."""
    with pytest.raises(ToolInvocationError) as info:
        _result(request)
    assert info.value.tool_name == "advanced_calculus_tool"
    return info.value


def _same(value: str, expected: str) -> bool:
    """Whether SymPy's text for a result equals the expected expression."""
    return simplify(sympify(value) - sympify(expected)) == 0


_DERIVATIVES = [
    ("x**2", "2*x"),
    ("x**3", "3*x**2"),
    ("sin(x)", "cos(x)"),
    ("cos(x)", "-sin(x)"),
    ("exp(x)", "exp(x)"),
    ("log(x)", "1/x"),
    ("x**2 + 2*x + 1", "2*x + 2"),
    ("sin(x)**2", "2*sin(x)*cos(x)"),
    ("x*sin(x)", "x*cos(x) + sin(x)"),
    ("exp(x)*sin(x)", "exp(x)*sin(x) + exp(x)*cos(x)"),
    ("pi*x", "pi"),
    ("E*x", "E"),
    ("tan(x)", "tan(x)**2 + 1"),
    ("cot(x)", "-cot(x)**2 - 1"),
    ("sec(x)", "tan(x)*sec(x)"),
    ("csc(x)", "-cot(x)*csc(x)"),
    ("log(x**2)", "2/x"),
    ("exp(x**2)", "2*x*exp(x**2)"),
    ("x**5", "5*x**4"),
    ("3*x**4 + 2*x**3 + x**2 + x + 1", "12*x**3 + 6*x**2 + 2*x + 1"),
    ("0", "0"),
    ("1", "0"),
    ("x", "1"),
    (
        "sin(x)*cos(x)*exp(x)",
        "sin(x)*cos(x)*exp(x) + cos(x)**2*exp(x) - sin(x)**2*exp(x)",
    ),
    ("log(x, 2)", "1/(x*log(2))"),
    ("sqrt(x)", "1/(2*sqrt(x))"),
    ("sinh(x) + cosh(x)", "sinh(x) + cosh(x)"),
    ("ln(x)", "1/x"),
    ("-x**2 + +x", "1 - 2*x"),
    ("2*pi*E*x", "2*E*pi"),
]

_INDEFINITE = [
    ("x", "x**2/2"),
    ("x**2", "x**3/3"),
    ("sin(x)", "-cos(x)"),
    ("cos(x)", "sin(x)"),
    ("exp(x)", "exp(x)"),
    ("1/x", "log(x)"),
    ("x**2 + 2*x + 1", "x**3/3 + x**2 + x"),
    ("sin(x)*cos(x)", "sin(x)**2/2"),
    ("x*exp(x)", "x*exp(x) - exp(x)"),
    ("pi", "pi*x"),
    ("E", "E*x"),
    ("sec(x)**2", "tan(x)"),
    ("csc(x)**2", "-cos(x)/sin(x)"),
    ("1/(x + 1)", "log(x + 1)"),
    ("x**5", "x**6/6"),
    ("3*x**4 + 2*x**3 + x**2 + x + 1", "3*x**5/5 + x**4/2 + x**3/3 + x**2/2 + x"),
    ("0", "0"),
    ("1", "x"),
    ("x*sin(x)", "-x*cos(x) + sin(x)"),
    ("2*sin(x)*cos(x)", "sin(x)**2"),
]

_DEFINITE = [
    ("x", "0", "1", "1/2"),
    ("x**2", "0", "2", "8/3"),
    ("sin(x)", "0", "pi", "2"),
    ("cos(x)", "0", "pi/2", "1"),
    ("x**2 + 2*x + 1", "0", "1", "7/3"),
    ("exp(x)", "0", "1", "E - 1"),
    ("sin(x)**2", "0", "pi", "pi/2"),
    ("pi", "0", "1", "pi"),
    ("E", "0", "1", "E"),
    ("1/x", "1", "E", "1"),
    ("log(x, E)", "1", "2", "2*log(2) - 1"),
    ("Abs(x)", "0", "1", "1/2"),
    ("1/(1 + x**2)", "-oo", "oo", "pi"),
    ("0.5*x", "0", "2", "1.0"),
    ("x**(1/2)", "0", "4", "16/3"),
]


class TestTheComputation:
    def test_tool_attributes(self):
        tool = AdvancedCalculusTool()
        assert tool.name == "advanced_calculus_tool"
        assert "derivative" in tool.description
        assert "integral" in tool.description
        assert tool.input_schema is CalculusInput
        assert tool.output_schema is CalculusResult

    @pytest.mark.parametrize("expression, expected", _DERIVATIVES)
    def test_a_derivative(self, expression, expected):
        result = _result(_derivative(expression))
        assert _same(result.value, expected), (expression, result.value)

    @pytest.mark.parametrize("expression, expected", _INDEFINITE)
    def test_an_indefinite_integral(self, expression, expected):
        result = _result(_integral(expression))
        assert _same(result.value, expected), (expression, result.value)

    @pytest.mark.parametrize("expression, lower, upper, expected", _DEFINITE)
    def test_a_definite_integral(self, expression, lower, upper, expected):
        result = _result(_integral(expression, lower=lower, upper=upper))
        assert _same(result.value, expected), (expression, result.value)

    def test_the_variable_names_the_symbol_differentiated(self):
        assert _result(_derivative("t**2 + x", variable="t")).value == "2*t"
        assert _result(_derivative("t**2 + x", variable="x")).value == "1"

    def test_a_large_exponent_computes(self):
        started = time.perf_counter()
        assert _result(_derivative("x**5000")).value == "5000*x**4999"
        assert _result(_derivative("x**(10**10)")).value == "10000000000*x**9999999999"
        assert time.perf_counter() - started < 5.0

    def test_a_large_definite_integral_computes(self):
        value = _result(_integral("x**4300", lower="0", upper="2")).value
        assert value == str(sympy.Integer(2) ** 4301 / 4301)

    def test_a_result_past_the_interpreters_digit_limit_is_a_typed_failure(self):
        """Rendering is where the interpreter's limit applies; it is a typed tool failure."""
        error = _refusal(_derivative("10**4298*x**4300"))
        assert type(error) is ToolInvocationError
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert str(error).startswith("Failed to compute the expression. Details: ")

    def test_an_expression_sympy_cannot_evaluate_is_a_typed_failure(self):
        """No closed form is a failed computation, not a validation error."""
        for request in (_integral("x**x"), _integral("x**x", lower="0", upper="1")):
            error = _refusal(request)
            assert type(error) is ToolInvocationError, request
            assert error.kind is ToolInvocationError.Kind.UNKNOWN
            assert error.retryable is False
            assert "Could not compute the integral of x**x" in str(error)

    def test_no_failure_is_a_successful_observation(self):
        for request in (
            _derivative("limit(x, x, 0)"),
            _derivative("x**"),
            _integral("x**x"),
        ):
            with pytest.raises(ToolInvocationError):
                _result(request)

    @pytest.mark.parametrize(
        "request_",
        [
            _integral("1/x", lower="-1", upper="1"),
            _integral("tan(x)", lower="0", upper="pi"),
            _integral("1/(x - 1)", lower="0", upper="2"),
            _integral("1/0"),
            _derivative("x/0"),
        ],
    )
    def test_a_result_with_no_value_is_a_typed_failure(self, request_):
        """nan or complex infinity in SymPy's result is no value, never success."""
        error = _refusal(request_)
        assert type(error) is ToolInvocationError, request_
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert "has no value" in str(error), str(error)

    @pytest.mark.parametrize("expression", ["sin(x)", "cos(x)", "exp(x)*sin(x)"])
    def test_an_oscillating_integral_does_not_converge(self, expression):
        """AccumBounds in SymPy's result is bounds on limit points, not a value."""
        error = _refusal(_integral(expression, lower="0", upper="oo"))
        assert type(error) is ToolInvocationError, expression
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert "does not converge" in str(error), str(error)
        assert "AccumBounds" not in str(error)

    @pytest.mark.parametrize("expression", ["abs(x)", "Abs(x)**2 + x"])
    def test_a_partly_unevaluated_result_is_a_typed_failure(self, expression):
        """An Integral or Derivative anywhere in the result is no finished value."""
        error = _refusal(_derivative(expression))
        assert type(error) is ToolInvocationError, expression
        assert "Could not compute the derivative" in str(error), str(error)

    def test_a_partly_unevaluated_integral_is_found_structurally(self, monkeypatch):
        """An Integral inside a sum SymPy returns is refused like a bare one."""
        from fairlib.modules.action.tools import advanced_calculus_tool as module

        x = sympy.Symbol("x")
        monkeypatch.setattr(
            module, "integrate", lambda *_args: x + sympy.Integral(x**x, x)
        )
        error = _refusal(_integral("x"))
        assert "Could not compute the integral of x" in str(error)

    @pytest.mark.parametrize(
        "request_",
        [
            _integral("sin(x)/x", lower="0", upper="zoo"),
            _integral("nan*x"),
            _derivative("I*x"),
            _derivative("GoldenRatio*x"),
            _integral("TribonacciConstant*x"),
        ],
    )
    def test_a_name_sympy_prints_for_a_constant_is_refused(self, request_):
        """A symbol named like a SymPy constant would render as that constant."""
        error = _refusal(request_)
        assert type(error) is ToolInputValidationError, request_

    @pytest.mark.parametrize(
        "expression, lower, upper, expected",
        [
            ("1/x", "0", "1", "oo"),
            ("exp(x)", "0", "oo", "oo"),
            ("sin(x)/x", "0", "oo", "pi/2"),
        ],
    )
    def test_a_divergent_or_improper_integral_keeps_its_value(
        self, expression, lower, upper, expected
    ):
        """An integral that diverges to infinity has that value."""
        assert _result(_integral(expression, lower=lower, upper=upper)).value == (
            expected
        )


class TestTheFields:
    """The input schema carries the operation, the function, the variable and the bounds."""

    @pytest.mark.parametrize("given", [{"lower": "0"}, {"upper": "1"}])
    def test_the_bounds_are_given_together(self, given):
        with pytest.raises(ValidationError, match="lower and upper are given together"):
            CalculusInput(operation="integral", expression="x", variable="x", **given)

    def test_a_derivative_takes_no_bounds(self):
        with pytest.raises(ValidationError, match="derivative takes no bounds"):
            CalculusInput(
                operation="derivative",
                expression="x",
                variable="x",
                lower="0",
                upper="1",
            )

    def test_json_number_bounds_are_read_as_text(self):
        request = CalculusInput.model_validate(
            {
                "operation": "integral",
                "expression": "x",
                "variable": "x",
                "lower": 0,
                "upper": 2.5,
            }
        )
        assert (request.lower, request.upper) == ("0", "2.5")
        assert _result(request).value == "3.12500000000000"

    def test_a_bool_bound_is_refused(self):
        with pytest.raises(ValidationError):
            CalculusInput.model_validate(
                {
                    "operation": "integral",
                    "expression": "x",
                    "variable": "x",
                    "lower": True,
                    "upper": 1,
                }
            )

    @pytest.mark.parametrize("operation", ["limit", "solve", "Derivative", ""])
    def test_an_unknown_operation_is_refused(self, operation):
        with pytest.raises(ValidationError, match="operation"):
            CalculusInput(operation=operation, expression="x", variable="x")

    @pytest.mark.parametrize("field", ["operation", "expression", "variable"])
    def test_operation_expression_and_variable_are_required(self, field):
        given = {"operation": "derivative", "expression": "x", "variable": "x"}
        del given[field]
        with pytest.raises(ValidationError, match=field):
            CalculusInput.model_validate(given)

    def test_space_around_a_field_is_ignored(self):
        result = _result(
            CalculusInput(
                operation="integral",
                expression="  x  ",
                variable=" x ",
                lower=" 0 ",
                upper="1  ",
            )
        )
        assert result.value == "1/2"
        assert (result.expression, result.variable) == ("x", "x")

    @pytest.mark.parametrize("variable", ["1", "pi", "E", "oo", "a b", "x.y", ""])
    def test_the_variable_is_a_plain_identifier(self, variable):
        error = _refusal(_derivative("x**2", variable=variable))
        assert type(error) is ToolInputValidationError
        assert "is not a variable name" in str(error)

    @pytest.mark.parametrize("variable", ["zoo", "nan", "I", "GoldenRatio"])
    def test_a_sympy_constant_name_is_not_a_variable(self, variable):
        error = _refusal(_derivative("x**2", variable=variable))
        assert type(error) is ToolInputValidationError
        assert "is not a variable name" in str(error)

    def test_a_bound_uses_the_expression_grammar(self):
        assert _result(_integral("1", lower="1/2", upper="pi")).value == "-1/2 + pi"
        error = _refusal(_integral("x", lower="0", upper="f(1)"))
        assert type(error) is ToolInputValidationError
        assert "Unsupported function 'f'" in str(error)


class TestTheResult:
    def test_a_derivative_renders_its_sentence(self):
        result = CalculusResult(
            operation="derivative", expression="x**2", variable="x", value="2*x"
        )
        assert result.render() == "The derivative of x**2 with respect to x is: 2*x"

    def test_an_indefinite_integral_renders_its_sentence(self):
        result = CalculusResult(
            operation="integral", expression="x", variable="x", value="x**2/2"
        )
        assert result.render() == (
            "The indefinite integral of x with respect to x is: x**2/2"
        )

    def test_a_definite_integral_renders_its_sentence(self):
        result = CalculusResult(
            operation="integral",
            expression="x",
            variable="x",
            lower="0",
            upper="pi",
            value="pi**2/2",
        )
        assert result.render() == (
            "The definite integral of x from 0 to pi with respect to x is: pi**2/2"
        )

    def test_the_tool_fills_every_field(self):
        result = _result(_integral("x**2", lower="0", upper="2"))
        assert result == CalculusResult(
            operation="integral",
            expression="x**2",
            variable="x",
            lower="0",
            upper="2",
            value="8/3",
        )

    def test_the_bounds_are_sympys_text_for_them(self):
        result = _result(_integral("1", lower="2/4", upper="pi*1"))
        assert (result.lower, result.upper) == ("1/2", "pi")
        assert result.render() == (
            "The definite integral of 1 from 1/2 to pi with respect to x is: -1/2 + pi"
        )


class TestExpressionAllowlist:
    """The expression grammar is a fixed allowlist walked over the ast; nothing is eval'd."""

    @pytest.fixture(autouse=True)
    def _tool(self, tmp_path):
        self.tool = AdvancedCalculusTool()
        # A path that must never come into existence.
        self.marker = tmp_path / "pwned"

    def _refusal(self, request: CalculusInput) -> str:
        """The message of the validation error the tool raises for request."""
        with pytest.raises(ToolInputValidationError) as info:
            asyncio.run(self.tool.acall(request))
        assert info.value.tool_name == self.tool.name
        return str(info.value)

    def test_code_in_any_field_is_rejected_not_executed(self):
        payload = f"__import__('os').system('touch {self.marker}')"
        for request in (
            _derivative(payload),
            _integral(payload),
            _integral("x", lower="0", upper=payload),
            _integral("x", lower=payload, upper="1"),
        ):
            result = self._refusal(request)
            assert "Unsupported call target: Attribute" in result, (request, result)
        assert not self.marker.exists()

    @pytest.mark.parametrize(
        "expression, detail",
        [
            ("open('/etc/passwd').read()", "Unsupported call target: Attribute"),
            ("().__class__.__bases__[0]", "Unsupported expression syntax: Subscript"),
            ("(lambda: 1)()", "Unsupported call target: Lambda"),
            ("[1][0]", "Unsupported expression syntax: Subscript"),
            ("'abc'", "Only numeric constants are allowed"),
            ("True + x", "Only numeric constants are allowed"),
            ("x if 1 else 2", "Unsupported expression syntax: IfExp"),
            ("x // 2", "Unsupported expression syntax: BinOp"),
            ("x @ x", "Unsupported expression syntax: BinOp"),
            ("f(x)", "Unsupported function 'f'"),
            ("sin(*x)", "'sin' takes positional arguments only"),
            ("sin(1, 2)", "'sin' was called with the wrong number of arguments"),
            ("Abs()", "'Abs' was called with the wrong number of arguments"),
            ("sqrt(4, 0)", "'sqrt' was called with the wrong number of arguments"),
            ("x +", "Not a valid expression"),
            ("import os", "Not a valid expression"),
            ("-" * 2000 + "x", "Not a valid expression"),
            ("-" * 100000 + "1", "Not a valid expression"),
        ],
    )
    def test_constructs_outside_the_allowlist_are_typed_rejections(
        self, expression, detail
    ):
        with pytest.raises(ToolInputValidationError) as info:
            self.tool._parse_expression(expression)
        assert detail in str(info.value)
        assert info.value.tool_name == self.tool.name
        # Through the tool, the same rejection is raised typed.
        assert detail in self._refusal(_derivative(expression))

    def test_keyword_arguments_are_rejected(self):
        with pytest.raises(
            ToolInputValidationError, match="'log' takes positional arguments only"
        ):
            self.tool._parse_expression("log(x, base=2)")

    def test_constant_lookup_is_by_membership_not_truthiness(self, monkeypatch):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        monkeypatch.setitem(module._CONSTANTS, "zero", sympy.Integer(0))
        value = self.tool._parse_expression("zero")
        assert value == 0 and not isinstance(value, sympy.Symbol)

    def test_ordinary_numbers_and_floats_evaluate(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("0.5*x") == sympy.Float(0.5) * x
        assert parse("x**2.5") == x ** sympy.Float(2.5)
        assert parse("x**(-3.5)") == x ** sympy.Float(-3.5)
        assert parse("sqrt(4)") == 2
        assert parse("1.5**2") == sympy.Float(1.5) ** 2
        assert parse("1e300*x") == sympy.Float(1e300) * x
        assert parse("(2*x)**3") == 8 * x**3
        assert parse("(x/3)**100") == x**100 / 3**100
        assert parse("(1/2)**4000") == sympy.Rational(1, 2) ** 4000
        assert parse("9**4000 + 9**4000") == 2 * 9**4000
        assert parse("9**5000") == 9**5000
        assert parse("x**4300") == x**4300
        assert parse("pi**4000") == sympy.pi**4000

    def test_fractional_and_composed_exponents(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("x**(1/2)") == sympy.sqrt(x)
        assert parse("2**(1/2)") == sympy.sqrt(2)
        assert parse("9**(3/2)") == 27
        assert parse("(x**2150)**2") == x**4300
        assert parse("x**2000*x**2000") == x**4000
        assert parse("exp(3*log(x))") == x**3

    @pytest.mark.parametrize("literal", ["1e400", "-1e400", "1e309*2"])
    def test_non_finite_float_literals_are_rejected(self, literal):
        with pytest.raises(
            ToolInputValidationError, match="Only finite numeric constants"
        ):
            self.tool._parse_expression(literal)
        assert "Only finite numeric constants" in self._refusal(
            _integral("x**2", lower="0", upper=literal)
        )

    def test_parser_limit_rejections_name_the_cause(self):
        for expression in ("-" * 2000 + "x", "-" * 100000 + "1"):
            with pytest.raises(ToolInputValidationError) as info:
                self.tool._parse_expression(expression)
            message = str(info.value)
            assert message.startswith("Not a valid expression: ")
            assert len(message) > len("Not a valid expression: ")

    def test_compute_catch_all_names_a_messageless_exception(self, monkeypatch):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        def broken(*_args):
            raise RuntimeError()

        monkeypatch.setattr(module, "diff", broken)
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(self.tool.acall(_derivative("x")))
        assert type(info.value) is ToolInvocationError
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
        assert str(info.value).endswith("Details: RuntimeError")
        assert type(info.value.__cause__) is RuntimeError

    def test_sympify_is_not_imported(self):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        assert not hasattr(module, "sympify")
        assert not hasattr(module, "parse_expr")


# Where evaluation runs. Under default settings the tool evaluates on a worker
# thread; with bounds configured it evaluates in a bounded child through the
# security manager, and refuses without one. Every test below that spawns a
# child goes through the real worker; every process a test starts leads its
# own group and is force-killed when the test ends. Nothing here limits,
# signals or confines the pytest process.

from fairlib.core.agent_config import parse_agent_document
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import ResourceExhaustedError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.interfaces.llm import ModelDescription
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    IsolationLevel,
)
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.factory import AgentFactory
from fairlib.modules.security.basic_security_manager import BasicSecurityManager
from tests.modules.conftest import _wait_group_gone, linux_only

# One input of each outcome the tool has: a derivative, an indefinite and a
# definite integral it answers; an unsupported function and a syntax error
# (validation failures); and an integral with no closed form (a failed
# computation).
_EXPRESSIONS = [
    _derivative("x**2 + sin(x)"),
    _integral("x**2"),
    _integral("x**2", lower="0", upper="2"),
    _derivative("solve(x**2)"),
    _derivative("x**"),
    _integral("x**x"),
]

_SIMPLE = _derivative("x**2")

# Still integrating after 20 s in-process.
_LONG_RUNNING = _integral("1/(x**200+1)", lower="0", upper="1")


def _wire(request: CalculusInput) -> dict:
    """The tool_input a model sends for request."""
    return request.model_dump(exclude_none=True)


def _outcome(run) -> tuple:
    """What one evaluation produced: its text, or its typed failure's kind and message."""
    try:
        return ("answer", run())
    except ToolInvocationError as error:
        return ("failure", error.kind, str(error))


def _in_process(request: CalculusInput) -> tuple:
    return _outcome(lambda: AdvancedCalculusTool()._compute(request).render())


def _evaluate(tool: AdvancedCalculusTool, request: CalculusInput) -> tuple:
    return _outcome(lambda: asyncio.run(tool.acall(request)).render())


class _StubModel:
    """Constructor-compatible stand-in for the factory; never invoked."""

    # The chat-model contract's bound budget: none is bound.
    cost_budget = None

    def bind_event_bus(self, bus) -> None:
        pass

    def describe_config(self):
        return ModelDescription(
            adapter="_StubModel",
            model_name="stub-model",
            provider="mal",
            adapter_kwargs={},
        )


class TestUnboundedDefaults:
    @pytest.mark.parametrize("request_", _EXPRESSIONS)
    def test_defaults_are_byte_identical_to_the_in_process_call(self, request_):
        assert _evaluate(AdvancedCalculusTool(), request_) == _in_process(request_)

    def test_the_loop_is_free_while_the_thread_evaluates(self, monkeypatch):
        def slow(self, request):
            time.sleep(1.0)
            return CalculusResult(
                operation="derivative", expression="x", variable="x", value="done"
            )

        monkeypatch.setattr(AdvancedCalculusTool, "_compute", slow)

        async def run() -> tuple[str, int]:
            ticks = 0

            async def heartbeat() -> None:
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.1)
                    ticks += 1

            beat = asyncio.create_task(heartbeat())
            try:
                output = await AdvancedCalculusTool().acall(_SIMPLE)
            finally:
                beat.cancel()
                with suppress(asyncio.CancelledError):
                    await beat
            assert isinstance(output, CalculusResult)
            return output.value, ticks

        value, ticks = asyncio.run(run())
        assert value == "done"
        assert ticks >= 3

    def test_concurrent_calls_run_on_their_own_threads_at_once(self, monkeypatch):
        """A slow call does not hold back another: each runs on its own thread."""
        loop_thread = threading.get_ident()
        threads: list[int] = []
        # Both calls must be inside the tool at the same time to pass.
        together = threading.Barrier(2, timeout=5)

        def tracked(self, request):
            threads.append(threading.get_ident())
            together.wait()
            return CalculusResult(
                operation=request.operation,
                expression=request.expression,
                variable=request.variable,
                value=request.expression,
            )

        monkeypatch.setattr(AdvancedCalculusTool, "_compute", tracked)

        async def run():
            tool = AdvancedCalculusTool()
            return await asyncio.gather(
                tool.acall(_derivative("a")), tool.acall(_derivative("b"))
            )

        outputs = asyncio.run(run())
        assert [output.render() for output in outputs] == [
            "The derivative of a with respect to x is: a",
            "The derivative of b with respect to x is: b",
        ]
        assert len(set(threads)) == 2
        assert loop_thread not in threads


class TestTheDeclaration:
    def test_the_tool_declares_bounded_and_takes_no_sandbox_arguments(self):
        tool = AdvancedCalculusTool()
        assert tool.isolation is IsolationLevel.BOUNDED
        assert tool.bounded_construction() == {}
        assert not hasattr(tool, "_bounds")
        assert not hasattr(tool, "_security_manager")

    def test_the_policy_answers_none_while_nothing_is_configured(self):
        assert BasicSecurityManager().compute_bounds_for(AdvancedCalculusTool()) is None

    def test_the_policy_answers_the_ceiling_once_configured(self, compute):
        compute(wall_seconds=30)
        dispatch = BasicSecurityManager().compute_bounds_for(AdvancedCalculusTool())
        assert dispatch is not None
        assert dispatch.bounds == ComputeBounds(wall_seconds=30)
        assert dispatch.required is IsolationLevel.BOUNDED


class TestAMemoryErrorInProcess:
    def test_exhaustion_while_evaluating_is_a_typed_tool_failure(self, monkeypatch):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        def exhausted(*_args):
            raise MemoryError()

        monkeypatch.setattr(module, "diff", exhausted)
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(AdvancedCalculusTool().invoke(_SIMPLE))
        assert info.value.tool_name == "advanced_calculus_tool"
        assert type(info.value.__cause__) is MemoryError

    def test_the_parsers_own_stack_limit_is_a_rejection_not_exhaustion(self):
        with pytest.raises(ToolInputValidationError, match="Not a valid expression"):
            AdvancedCalculusTool()._parse_expression("-" * 100000 + "1")

    def test_exhaustion_while_parsing_is_a_typed_tool_failure(self, monkeypatch):
        def exhausted(self, node):
            raise MemoryError()

        monkeypatch.setattr(AdvancedCalculusTool, "_build", exhausted)
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(AdvancedCalculusTool().invoke(_SIMPLE))
        assert type(info.value.__cause__) is MemoryError


def _executor(manager) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_tool(AdvancedCalculusTool())
    return ToolExecutor(registry, security_manager=manager)


def _dispatch(executor: ToolExecutor, request: CalculusInput) -> str:
    return asyncio.run(executor.aexecute("advanced_calculus_tool", _wire(request)))


def _dispatched(executor: ToolExecutor, request: CalculusInput) -> tuple:
    return _outcome(lambda: _dispatch(executor, request))


class TestTheExecutorReadsTheFields:
    def test_a_model_written_call_with_number_bounds_is_answered(self):
        observation = asyncio.run(
            _executor(None).aexecute(
                "advanced_calculus_tool",
                {
                    "operation": "integral",
                    "expression": "x**2 + 1",
                    "variable": "x",
                    "lower": 0,
                    "upper": 2,
                },
            )
        )
        assert observation == (
            "The definite integral of x**2 + 1 from 0 to 2 with respect to x is: 14/3"
        )

    @pytest.mark.parametrize(
        "tool_input, detail",
        [
            (
                {
                    "operation": "integral",
                    "expression": "x",
                    "variable": "x",
                    "lower": 0,
                },
                "lower and upper are given together",
            ),
            (
                {
                    "operation": "derivative",
                    "expression": "x",
                    "variable": "x",
                    "lower": 0,
                    "upper": 1,
                },
                "derivative takes no bounds",
            ),
            (
                {"operation": "limit", "expression": "x", "variable": "x"},
                "'operation'",
            ),
            ({"operation": "derivative", "expression": "x"}, "'variable'"),
            ({"expression": "derivative(x**2, x)"}, "'operation'"),
        ],
    )
    def test_a_call_the_schema_refuses_never_reaches_the_tool(
        self, monkeypatch, tool_input, detail
    ):
        calls: list[CalculusInput] = []
        monkeypatch.setattr(
            AdvancedCalculusTool,
            "_compute",
            lambda self, request: calls.append(request),
        )
        bus = AgentEventBus()
        posts: list[ToolCallPostEvent] = []
        bus.subscribe(ToolCallPostEvent, posts.append)
        registry = ToolRegistry()
        registry.register_tool(AdvancedCalculusTool())
        executor = ToolExecutor(registry, events=bus)
        call = Action(tool_name="advanced_calculus_tool", tool_input=tool_input)
        [result] = asyncio.run(executor.aexecute_batch([call]))
        assert calls == []
        assert result.succeeded is False
        assert type(result.error) is ToolInputValidationError
        assert result.error.tool_name == "advanced_calculus_tool"
        assert result.error.kind is ToolInvocationError.Kind.VALIDATION
        assert detail in result.observation, result.observation
        # The refusal shows the fields and an example input to copy.
        assert "variable (string, required)" in result.observation
        assert '"operation": "derivative"' in result.observation
        [post] = posts
        assert post.succeeded is False


class TestTheBoundedChild:
    def test_a_simple_expression_renders_the_same_text(self, work_root, spawned):
        manager = BasicSecurityManager(compute_bounds=ComputeBounds(wall_seconds=30))
        assert _dispatched(_executor(manager), _SIMPLE) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    @pytest.mark.parametrize("request_", _EXPRESSIONS)
    def test_every_kind_of_answer_crosses_the_child(self, work_root, spawned, request_):
        manager = BasicSecurityManager(compute_bounds=ComputeBounds(wall_seconds=30))
        assert _dispatched(_executor(manager), request_) == _in_process(request_)
        assert len(spawned) == 1

    def test_the_settings_alone_send_the_tool_to_the_child(
        self, work_root, spawned, compute
    ):
        compute(wall_seconds=30)
        assert _dispatched(_executor(BasicSecurityManager()), _SIMPLE) == _in_process(
            _SIMPLE
        )
        assert len(spawned) == 1

    def test_no_manager_and_configured_bounds_is_a_typed_refusal(
        self, work_root, spawned, compute
    ):
        compute(wall_seconds=30)
        with pytest.raises(ToolInvocationError, match="no security manager"):
            _dispatch(_executor(None), _SIMPLE)
        assert len(spawned) == 0

    def test_a_worker_clone_with_a_bag_runs_it_in_the_child(
        self, work_root, spawned, compute
    ):
        compute(wall_seconds=30)
        clone = BasicSecurityManager().with_capability_bag(
            CapabilityBag.from_grants(tools=["advanced_calculus_tool"])
        )
        # The bag travels to the child with the dispatch.
        assert _dispatched(_executor(clone), _SIMPLE) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    def test_a_factory_built_agent_reaches_the_child(self, work_root, spawned, compute):
        compute(wall_seconds=30)
        factory = AgentFactory(
            _StubModel(), tool_classes={"AdvancedCalculusTool": AdvancedCalculusTool}
        )
        agent = factory.from_document(
            parse_agent_document(
                {"prompts": {}, "agent": {"tools": ["AdvancedCalculusTool"]}}
            )
        )
        observation = asyncio.run(
            agent.tool_executor.aexecute("advanced_calculus_tool", _wire(_SIMPLE))
        )
        assert ("answer", observation) == _in_process(_SIMPLE)
        assert len(spawned) == 1


class TestAnOverrunThroughTheExecutor:
    @pytest.mark.parametrize(
        "bounds, accepted",
        [
            (ComputeBounds(wall_seconds=3), {Bound.WALL}),
            (ComputeBounds(wall_seconds=3, cpu_seconds=2), {Bound.CPU, Bound.WALL}),
        ],
    )
    def test_the_bound_is_resource_exhausted_with_the_tools_name(
        self, work_root, spawned, bounds, accepted
    ):
        registry = ToolRegistry()
        registry.register_tool(AdvancedCalculusTool())
        bus = AgentEventBus()
        posts: list[ToolCallPostEvent] = []
        bus.subscribe(ToolCallPostEvent, posts.append)
        executor = ToolExecutor(
            registry,
            security_manager=BasicSecurityManager(compute_bounds=bounds),
            events=bus,
        )
        call = Action(
            tool_name="advanced_calculus_tool", tool_input=_wire(_LONG_RUNNING)
        )
        started = time.monotonic()
        [result] = asyncio.run(executor.aexecute_batch([call]))
        assert time.monotonic() - started < 3 + 30
        assert result.succeeded is False
        error = result.error
        assert type(error) is ResourceExhaustedError
        assert error.tool_name == "advanced_calculus_tool"
        assert error.bound in accepted
        # The limit crosses the tool boundary with the bound: the wall's 3.0
        # or, when the CPU clock trips first, its 2.0.
        assert error.limit == {Bound.WALL: 3.0, Bound.CPU: 2.0}[error.bound]
        assert error.retryable is False
        assert error.kind is ToolInvocationError.Kind.RESOURCE_EXHAUSTED
        assert f"'{error.bound.value}' resource bound" in result.observation
        [post] = posts
        assert post.succeeded is False
        assert type(post.error) is ResourceExhaustedError
        assert post.error.bound is error.bound
        assert f"'{error.bound.value}' resource bound" in post.observation
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []


# Measured on a 48-core Linux host: the calculus child's address-space floor
# is between 88 and 96 MiB (the trivial derivative completes at 96 MiB and
# trips MEMORY at 88), and this integral trips MEMORY within 6 s at every
# ceiling from 96 to 192 MiB, and reaches the wall clock at 224 MiB, so the
# ceiling below sits in the middle of that band.
_MEMORY_HUNGRY = _integral("x**4000*sin(x)")
_MEMORY_CEILING = 144 * 1024 * 1024


@linux_only
@pytest.mark.usefixtures("bounded_pool")
class TestAMemoryTripThroughTheChild:
    def test_the_trip_is_the_memory_bound_not_a_completed_error(
        self, work_root, spawned, compute
    ):
        compute(memory_bytes=_MEMORY_CEILING, wall_seconds=30)
        started = time.monotonic()
        with pytest.raises(ResourceExhaustedError) as info:
            _dispatch(_executor(BasicSecurityManager()), _MEMORY_HUNGRY)
        assert time.monotonic() - started < 60
        assert info.value.bound is Bound.MEMORY
        assert info.value.limit == _MEMORY_CEILING
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []
