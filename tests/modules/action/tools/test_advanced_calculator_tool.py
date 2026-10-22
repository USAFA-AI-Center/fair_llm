# <NOT_REVIEWED>
import asyncio
import time

import pytest
import sympy
from sympy import expand, simplify

from fairlib.core.errors import ToolInputValidationError, ToolInvocationError
from fairlib.modules.action.tools.advanced_calculus_tool import (
    AdvancedCalculusTool,
    CalculusInput,
)


class TestAdvancedCalculusTool:
    """Test cases for the AdvancedCalculusTool class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.calculus_tool = AdvancedCalculusTool()

    def _use(self, expression: str) -> str:
        """Run the tool over the typed contract and return the rendered observation."""
        output = asyncio.run(
            self.calculus_tool.acall(CalculusInput(expression=expression))
        )
        return output.render()

    def _refusal(self, expression: str) -> ToolInvocationError:
        """Run the tool over the typed contract and return the failure it raises."""
        with pytest.raises(ToolInvocationError) as info:
            self._use(expression)
        assert info.value.tool_name == "advanced_calculus_tool"
        return info.value

    def _extract_expression(self, result: str) -> str:
        """Extract the mathematical expression from the tool result."""
        if "is:\n" in result:
            return result.split("is:\n")[1].strip()
        if " is: " in result:
            return result.split(" is: ", 1)[1].strip()
        return result

    def _compare_expressions(self, result: str, expected: str) -> bool:
        """Compare two symbolic expressions for equality."""
        try:
            result_expr = self._extract_expression(result)
            # Convert to SymPy expressions and simplify
            result_sympy = simplify(result_expr)
            expected_sympy = simplify(expected)
            # Expand both expressions to handle different forms
            result_expanded = expand(result_sympy)
            expected_expanded = expand(expected_sympy)
            return result_expanded == expected_expanded
        except Exception:
            # If parsing fails, fall back to string comparison
            return expected in result

    def test_tool_attributes(self):
        """Test that the tool has the correct name and description."""
        assert self.calculus_tool.name == "advanced_calculus_tool"
        assert "derivative" in self.calculus_tool.description
        assert "integral" in self.calculus_tool.description

    def test_derivative_basic(self):
        """Test basic derivative calculations."""
        test_cases = [
            ("derivative(x**2, x)", "2*x"),
            ("derivative(x**3, x)", "3*x**2"),
            ("derivative(sin(x), x)", "cos(x)"),
            ("derivative(cos(x), x)", "-sin(x)"),
            ("derivative(exp(x), x)", "exp(x)"),
            ("derivative(log(x), x)", "1/x"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_derivative_complex(self):
        """Test complex derivative calculations."""
        test_cases = [
            ("derivative(x**2 + 2*x + 1, x)", "2*x + 2"),
            ("derivative(sin(x)**2, x)", "2*sin(x)*cos(x)"),
            ("derivative(x*sin(x), x)", "x*cos(x) + sin(x)"),
            ("derivative(exp(x)*sin(x), x)", "exp(x)*sin(x) + exp(x)*cos(x)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_indefinite_integral_basic(self):
        """Test basic indefinite integral calculations."""
        test_cases = [
            ("integral(x, x)", "x**2/2"),
            ("integral(x**2, x)", "x**3/3"),
            ("integral(sin(x), x)", "-cos(x)"),
            ("integral(cos(x), x)", "sin(x)"),
            ("integral(exp(x), x)", "exp(x)"),
            ("integral(1/x, x)", "log(x)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_indefinite_integral_complex(self):
        """Test complex indefinite integral calculations."""
        test_cases = [
            ("integral(x**2 + 2*x + 1, x)", "x**3/3 + x**2 + x"),
            ("integral(sin(x)*cos(x), x)", "sin(x)**2/2"),
            ("integral(x*exp(x), x)", "x*exp(x) - exp(x)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_definite_integral_basic(self):
        """Test basic definite integral calculations."""
        test_cases = [
            ("integral(x, x, 0, 1)", "1/2"),
            ("integral(x**2, x, 0, 2)", "8/3"),
            ("integral(sin(x), x, 0, pi)", "2"),
            ("integral(cos(x), x, 0, pi/2)", "1"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_definite_integral_complex(self):
        """Test complex definite integral calculations."""
        test_cases = [
            ("integral(x**2 + 2*x + 1, x, 0, 1)", "7/3"),
            ("integral(exp(x), x, 0, 1)", "E - 1"),
            ("integral(sin(x)**2, x, 0, pi)", "pi/2"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_derivative_error_handling(self):
        """Test error handling for invalid derivative expressions."""
        invalid_expressions = [
            "derivative(invalid_function(x), x)",
            "derivative(x**2, x, extra_param)",
            "derivative()",
            "derivative(x**2)",
            "derivative(x**2, x, y, z)",
        ]

        for expression in invalid_expressions:
            error = self._refusal(expression)
            assert type(error) is ToolInputValidationError, expression
            assert error.kind is ToolInvocationError.Kind.VALIDATION

    def test_integral_error_handling(self):
        """Test error handling for invalid integral expressions."""
        invalid_expressions = [
            "integral(invalid_function(x), x)",
            "integral(x**2, x, 0, 1, extra_param)",
            "integral()",
            "integral(x**2)",
            "integral(x**2, x, 0, 1, 2, 3)",
        ]

        for expression in invalid_expressions:
            error = self._refusal(expression)
            assert type(error) is ToolInputValidationError, expression
            assert error.kind is ToolInvocationError.Kind.VALIDATION

    def test_unsupported_commands(self):
        """Test handling of unsupported commands."""
        unsupported_commands = [
            "limit(x**2, x, 0)",
            "sum(x**2, x, 1, 10)",
            "solve(x**2 - 1, x)",
            "factor(x**2 - 1)",
            "expand((x + 1)**2)",
        ]

        for command in unsupported_commands:
            error = self._refusal(command)
            assert type(error) is ToolInputValidationError
            assert "Unsupported command" in str(error)

    def test_whitespace_handling(self):
        """Test that the tool handles whitespace correctly."""
        expressions_with_whitespace = [
            "  derivative(x**2, x)  ",
            "derivative(  x**2  ,  x  )",
            "  integral(x, x, 0, 1)  ",
            "integral(  x  ,  x  ,  0  ,  1  )",
        ]

        for expression in expressions_with_whitespace:
            result = self._use(expression)
            assert "Error" not in result

    def test_mathematical_constants(self):
        """Test handling of mathematical constants."""
        test_cases = [
            ("derivative(pi*x, x)", "pi"),
            ("derivative(E*x, x)", "E"),
            ("integral(pi, x)", "pi*x"),
            ("integral(E, x)", "E*x"),
            ("integral(pi, x, 0, 1)", "pi"),
            ("integral(E, x, 0, 1)", "E"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_trigonometric_functions(self):
        """Test trigonometric function derivatives and integrals."""
        test_cases = [
            ("derivative(tan(x), x)", "tan(x)**2 + 1"),
            ("derivative(cot(x), x)", "-cot(x)**2 - 1"),
            ("derivative(sec(x), x)", "tan(x)*sec(x)"),
            ("derivative(csc(x), x)", "-cot(x)*csc(x)"),
            ("integral(sec(x)**2, x)", "tan(x)"),
            ("integral(csc(x)**2, x)", "-cos(x)/sin(x)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_logarithmic_functions(self):
        """Test logarithmic function derivatives and integrals."""
        test_cases = [
            ("derivative(log(x), x)", "1/x"),
            ("derivative(log(x**2), x)", "2/x"),
            ("integral(1/x, x)", "log(x)"),
            ("integral(1/(x + 1), x)", "log(x + 1)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_exponential_functions(self):
        """Test exponential function derivatives and integrals."""
        test_cases = [
            ("derivative(exp(x), x)", "exp(x)"),
            ("derivative(exp(x**2), x)", "2*x*exp(x**2)"),
            ("integral(exp(x), x)", "exp(x)"),
            ("integral(x*exp(x), x)", "x*exp(x) - exp(x)"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_polynomial_functions(self):
        """Test polynomial function derivatives and integrals."""
        test_cases = [
            ("derivative(x**5, x)", "5*x**4"),
            (
                "derivative(3*x**4 + 2*x**3 + x**2 + x + 1, x)",
                "12*x**3 + 6*x**2 + 2*x + 1",
            ),
            ("integral(x**5, x)", "x**6/6"),
            (
                "integral(3*x**4 + 2*x**3 + x**2 + x + 1, x)",
                "3*x**5/5 + x**4/2 + x**3/3 + x**2/2 + x",
            ),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_definite_integral_with_constants(self):
        """Test definite integrals with mathematical constants."""
        test_cases = [
            ("integral(sin(x), x, 0, pi)", "2"),
            ("integral(cos(x), x, 0, pi/2)", "1"),
            ("integral(exp(x), x, 0, 1)", "E - 1"),
            ("integral(1/x, x, 1, E)", "1"),
        ]

        for expression, expected in test_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        edge_cases = [
            ("derivative(0, x)", "0"),
            ("derivative(1, x)", "0"),
            ("derivative(x, x)", "1"),
            ("integral(0, x)", "0"),
            ("integral(1, x)", "x"),
            ("integral(x, x)", "x**2/2"),
        ]

        for expression, expected in edge_cases:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_complex_expressions(self):
        """Test complex mathematical expressions."""
        complex_expressions = [
            (
                "derivative(sin(x)*cos(x)*exp(x), x)",
                "sin(x)*cos(x)*exp(x) + cos(x)**2*exp(x) - sin(x)**2*exp(x)",
            ),
            ("integral(sin(x)*cos(x), x)", "sin(x)**2/2"),
            ("integral(x*sin(x), x)", "-x*cos(x) + sin(x)"),
        ]

        for expression, expected in complex_expressions:
            result = self._use(expression)
            assert "Error" not in result
            assert self._compare_expressions(result, expected), (
                f"Expected {expected} in result: {result}"
            )

    def test_error_messages(self):
        """Every failure is a typed error whose message names the problem."""
        error = self._refusal("derivative(x**2)")
        assert "derivative takes an expression and a variable" in str(error)

        error = self._refusal("integral(x**2, x, 0)")
        assert "Invalid number of arguments for 'integral'" in str(error)

        error = self._refusal("derivative(invalid_function(x), x)")
        assert "Unsupported function 'invalid_function'" in str(error)

    def test_a_comma_inside_a_nested_call_does_not_split_the_command(self):
        result = self._use("derivative(log(x, 2), x)")
        assert self._compare_expressions(result, "1/(x*log(2))"), result
        result = self._use("integral(log(x, E), x, 1, 2)")
        assert self._compare_expressions(result, "2*log(2) - 1"), result

    def test_text_after_the_closing_parenthesis_is_refused_as_such(self):
        for command in (
            "integral(sin(x), x) + C",
            "derivative(x**2, x) * 2",
            "derivative(x**2, x",
            "integral(sin(x)), x)",
        ):
            error = self._refusal(command)
            assert type(error) is ToolInputValidationError, command
            assert "must be the whole command" in str(error), (command, str(error))

    def test_an_expression_sympy_cannot_evaluate_is_a_typed_failure(self):
        """No closed form is a failed computation, not a validation error."""
        for command in ("integral(x**x, x)", "integral(x**x, x, 0, 1)"):
            error = self._refusal(command)
            assert type(error) is ToolInvocationError, command
            assert error.kind is ToolInvocationError.Kind.UNKNOWN
            assert error.retryable is False
            assert "Could not compute the integral of x**x" in str(error)

    def test_no_failure_is_a_successful_observation(self):
        """A failed command never renders as a TextResult."""
        for command in (
            "limit(x, x, 0)",
            "derivative(x**2)",
            "integral(x**x, x)",
            "derivative(9**9**9, x)",
        ):
            with pytest.raises(ToolInvocationError):
                self._use(command)

    @pytest.mark.parametrize(
        "command",
        [
            "integral(1/x, x, -1, 1)",
            "integral(tan(x), x, 0, pi)",
            "integral(1/(x - 1), x, 0, 2)",
            "integral(1/0, x)",
            "derivative(x/0, x)",
        ],
    )
    def test_a_result_with_no_value_is_a_typed_failure(self, command):
        """nan or complex infinity in SymPy's result is no value, never success."""
        error = self._refusal(command)
        assert type(error) is ToolInvocationError, command
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert "has no value" in str(error), str(error)

    @pytest.mark.parametrize(
        "command",
        [
            "integral(sin(x), x, 0, oo)",
            "integral(cos(x), x, 0, oo)",
            "integral(exp(x)*sin(x), x, 0, oo)",
        ],
    )
    def test_an_oscillating_integral_does_not_converge(self, command):
        """AccumBounds in SymPy's result is bounds on limit points, not a value."""
        error = self._refusal(command)
        assert type(error) is ToolInvocationError, command
        assert error.kind is ToolInvocationError.Kind.UNKNOWN
        assert "does not converge" in str(error), str(error)
        assert "AccumBounds" not in str(error)

    @pytest.mark.parametrize(
        "command, what",
        [
            ("derivative(abs(x), x)", "derivative"),
            ("derivative(Abs(x)**2 + x, x)", "derivative"),
        ],
    )
    def test_a_partly_unevaluated_result_is_a_typed_failure(self, command, what):
        """An Integral or Derivative anywhere in the result is no finished value."""
        error = self._refusal(command)
        assert type(error) is ToolInvocationError, command
        assert f"Could not compute the {what}" in str(error), str(error)

    def test_a_partly_unevaluated_integral_is_found_structurally(self, monkeypatch):
        """An Integral inside a sum SymPy returns is refused like a bare one."""
        from fairlib.modules.action.tools import advanced_calculus_tool as module

        x = sympy.Symbol("x")
        monkeypatch.setattr(
            module,
            "integrate",
            lambda *_args: x + sympy.Integral(x**x, x),
        )
        error = self._refusal("integral(x, x)")
        assert "Could not compute the integral of x" in str(error)

    @pytest.mark.parametrize(
        "command",
        [
            "integral(sin(x)/x, x, 0, zoo)",
            "integral(nan*x, x)",
            "derivative(I*x, x)",
            "derivative(x**2, zoo)",
            "derivative(GoldenRatio*x, x)",
            "integral(TribonacciConstant*x, x)",
        ],
    )
    def test_a_name_sympy_prints_for_a_constant_is_refused(self, command):
        """A symbol named like a SymPy constant would render as that constant."""
        error = self._refusal(command)
        assert type(error) is ToolInputValidationError, command

    @pytest.mark.parametrize(
        "command, expected",
        [
            ("integral(1/x, x, 0, 1)", "oo"),
            ("integral(exp(x), x, 0, oo)", "oo"),
            ("integral(sin(x)/x, x, 0, oo)", "pi/2"),
        ],
    )
    def test_a_divergent_or_improper_integral_keeps_its_value(self, command, expected):
        """An integral that diverges to infinity has that value."""
        assert self._use(command).endswith(f"is: {expected}")


class TestExpressionAllowlist:
    """The expression grammar is a fixed allowlist walked over the ast; nothing is eval'd."""

    @pytest.fixture(autouse=True)
    def _tool(self, tmp_path):
        self.tool = AdvancedCalculusTool()
        # A path that must never come into existence.
        self.marker = tmp_path / "pwned"

    def _use(self, expression: str) -> str:
        output = asyncio.run(self.tool.acall(CalculusInput(expression=expression)))
        return output.render()

    def _refusal(self, expression: str) -> str:
        """The message of the validation error the tool raises for expression."""
        with pytest.raises(ToolInputValidationError) as info:
            self._use(expression)
        assert info.value.tool_name == self.tool.name
        return str(info.value)

    def test_code_in_an_expression_is_rejected_not_executed(self):
        payload = f"__import__('os').system('touch {self.marker}')"
        for command in (
            f"derivative({payload}, x)",
            f"integral({payload}, x)",
            f"integral(x, x, 0, {payload})",
            f"integral(x, x, {payload}, 1)",
        ):
            result = self._refusal(command)
            assert "Unsupported call target: Attribute" in result, (command, result)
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
        assert detail in self._refusal(f"derivative({expression}, x)")

    def test_keyword_arguments_are_rejected(self):
        with pytest.raises(
            ToolInputValidationError, match="'log' takes positional arguments only"
        ):
            self.tool._parse_expression("log(x, base=2)")

    @pytest.mark.parametrize("var", ["1", "pi", "E", "a b", "x.y", ""])
    def test_variable_must_be_a_plain_identifier(self, var):
        result = self._refusal(f"derivative(x**2, {var})")
        assert "is not a variable name" in result

    def test_allowlisted_functions_and_constants_build_sympy_objects(self):
        cases = [
            ("derivative(sqrt(x), x)", "1/(2*sqrt(x))"),
            ("derivative(sinh(x) + cosh(x), x)", "sinh(x) + cosh(x)"),
            ("derivative(ln(x), x)", "1/x"),
            ("integral(Abs(x), x, 0, 1)", "1/2"),
            ("derivative(-x**2 + +x, x)", "1 - 2*x"),
            ("integral(1/(1 + x**2), x, -oo, oo)", "pi"),
            ("integral(0.5*x, x, 0, 2)", "1.0"),
            ("derivative(2*pi*E*x, x)", "2*E*pi"),
        ]
        for expression, expected in cases:
            result = self._use(expression)
            assert "Error" not in result, result
            assert simplify(result.split(" is: ", 1)[1].strip()) == simplify(
                expected
            ), (expression, result)

    def test_constant_lookup_is_by_membership_not_truthiness(self, monkeypatch):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        monkeypatch.setitem(module._CONSTANTS, "zero", sympy.Integer(0))
        value = self.tool._parse_expression("zero")
        assert value == 0 and not isinstance(value, sympy.Symbol)

    @pytest.mark.parametrize(
        "expression",
        [
            "9**9**9",
            "2**(10**10)",
            "(9**4000)**9999",
            "9**-387420489",
            "(1/9)**387420489",
            "sqrt(2)**(10**10)",
            "x**(10**10)",
            "(9**4000)*(9**4000)",
            "((9**4000)*(9**4000))**2",
            "(10**4299*x)**4300",
            "(x/10**4299)**4300",
            "(10**4299+x)**4300",
            "((10**2000*x)**2000)**2",
            "Abs(10**4299*x)**4300",
            "(2*10**4299*x*y)**4300",
            "x*10**4299*10**4299",
            "2**(10**10/3)",
            "3**(10**9/7)",
            "sqrt(2)**(10**10/3)",
            "x**(10**7/3)",
            "10**(10**300/7)",
        ],
    )
    def test_huge_numbers_are_refused_before_evaluation(self, expression):
        started = time.perf_counter()
        with pytest.raises(ToolInputValidationError, match="too large to evaluate"):
            self.tool._parse_expression(expression)
        assert time.perf_counter() - started < 1.0
        observation = self._refusal(f"derivative({expression}*x, x)")
        assert "too large to evaluate" in observation
        assert "set_int_max_str_digits" not in observation

    @pytest.mark.parametrize(
        "command",
        [
            "derivative(x*exp(1e308**13), x)",
            "derivative(x*2**(10**4299*1.0), x)",
            "derivative(x*sinh(1e308**20), x)",
            "derivative(x*(10**4299*1.0)*(10**4299*1.0), x)",
            "integral(exp(1e308**20)*x, x, 0, 1)",
            "derivative(x*1e308**15, x)",
            "integral(x**4300, x, 0, 1e308)",
            "integral(x**(1e308**13), x, 0, 2)",
            "integral(x**(1.0*10**7), x, 0, 2)",
            "integral(exp(1e308**13*log(x)), x, 0, 2)",
            "integral(x**(1e308**13)*x**(1e308**13), x, 0, 2)",
            "derivative(2**(1.0*10**7), x)",
        ],
    )
    def test_float_magnitude_is_measured_like_a_rational(self, command):
        # A float carries an arbitrary binary exponent; its magnitude is read
        # from that exponent, so a float past the limit is refused the same
        # way an integer is, before any conversion is paid.
        started = time.perf_counter()
        observation = self._refusal(command)
        assert time.perf_counter() - started < 1.0
        assert "too large to evaluate" in observation, observation
        assert "set_int_max_str_digits" not in observation

    def test_ordinary_floats_still_evaluate(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("0.5*x") == sympy.Float(0.5) * x
        assert parse("x**2.5") == x ** sympy.Float(2.5)
        assert parse("x**(-3.5)") == x ** sympy.Float(-3.5)
        assert parse("sqrt(4)") == 2
        assert parse("1.5**2") == sympy.Float(1.5) ** 2
        assert parse("1e300*x") == sympy.Float(1e300) * x
        assert parse("2.0**4000") == sympy.Float(2.0) ** 4000
        assert "1.0" in self._use("integral(0.5*x, x, 0, 2)")

    def test_ordinary_numbers_evaluate(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("(2*x)**3") == 8 * x**3
        assert parse("(x/3)**100") == x**100 / 3**100
        assert parse("(x+1)**4300") == (x + 1) ** 4300
        assert parse("x*10**4299") == x * 10**4299
        assert parse("(1/2)**4000") == sympy.Rational(1, 2) ** 4000
        assert parse("2**100") == 2**100
        assert parse("9**4000") == 9**4000
        assert parse("(9**4000)**1") == 9**4000
        assert parse("9**4000 + 9**4000") == 2 * 9**4000
        assert parse("x**4300") == sympy.Symbol("x") ** 4300
        assert parse("2.0**4000") == sympy.Float(2.0) ** 4000
        assert parse("pi**4000") == sympy.pi**4000

    def test_definite_integral_size_is_estimated_before_integration(self):
        result = self._use("integral(x**4300, x, 0, 2)")
        assert "Error" not in result and f"{str(2**4301)[:12]}" in result
        # Each case names the guard that refuses it, so removing one guard
        # (and letting the render guard catch the same input later) fails.
        for command, refusal in (
            ("integral(x**4300, x, 0, 9**4000)", "The definite integral"),
            ("integral(x**(4000/3), x, 0, 9**1000)", "The definite integral"),
            ("integral(9**4000*x**4000, x, 0, 10)", "The definite integral"),
            ("integral(9**4000*x, x, 0, 9**1000)", "The definite integral"),
            ("integral(x**(10**7), x, 0, 2)", "An exponent in the expression"),
            ("integral(x**100000, x, 0, 9)", "An exponent in the expression"),
            ("integral(x, x, 0, 10**(10**300/7))", "An exponent in the expression"),
        ):
            started = time.perf_counter()
            observation = self._refusal(command)
            assert time.perf_counter() - started < 1.0
            assert f"{refusal} is too large to evaluate" in observation, observation
            assert "set_int_max_str_digits" not in observation

    @pytest.mark.parametrize(
        "expression",
        [
            "(x**4300)**4300",
            "((x+1)**4300)**4300",
            "exp(10**7*log(x))",
            "x**4300*x**4300",
            "exp(4300*log(x))*exp(4300*log(x))",
            "-(x**4300)**4300",
            "sqrt((x**4300)**4300)",
        ],
    )
    def test_exponents_sympy_composes_are_measured_after_composition(self, expression):
        started = time.perf_counter()
        with pytest.raises(ToolInputValidationError, match="too large to evaluate"):
            self.tool._parse_expression(expression)
        assert time.perf_counter() - started < 1.0
        observation = self._refusal(f"integral({expression}, x, 0, 1)")
        assert "too large to evaluate" in observation

    @pytest.mark.parametrize(
        "expression",
        [
            "exp(10**7*log(x))",
            "x**4300*x**4300",
            "exp(4300*log(x))*exp(4300*log(x))",
            "-(x**4300*x**4300)",
        ],
    )
    def test_composed_exponents_off_the_power_path_are_measured(self, expression):
        # These never pass through _power, so only the Pow-atom check on the
        # built value can refuse them; the wording pins that check.
        with pytest.raises(
            ToolInputValidationError, match="An exponent in the expression"
        ):
            self.tool._parse_expression(expression)

    def test_composed_exponents_within_the_limit_still_work(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("(x**2150)**2") == x**4300
        assert parse("x**2000*x**2000") == x**4000
        assert parse("(x**4300)**(1/2)") == sympy.sqrt(x**4300)
        assert parse("exp(3*log(x))") == x**3
        assert "sin(x)**2" in self._use("integral(2*sin(x)*cos(x), x)")

    def test_a_result_beyond_the_limit_is_the_tools_own_refusal(self):
        # No input estimate predicts a derivative's coefficient; rendering is
        # where the interpreter's limit bites, and the tool owns that message.
        observation = self._refusal("derivative(10**4298*x**4300, x)")
        assert "The result is too large to evaluate" in observation
        assert "set_int_max_str_digits" not in observation
        with pytest.raises(ToolInputValidationError, match="The result is too large"):
            self.tool._text(sympy.Integer(10) ** 5000)

    @pytest.mark.parametrize("literal", ["1e400", "-1e400", "1e309*2"])
    def test_non_finite_float_literals_are_rejected(self, literal):
        with pytest.raises(
            ToolInputValidationError, match="Only finite numeric constants"
        ):
            self.tool._parse_expression(literal)
        assert "Only finite numeric constants" in self._refusal(
            f"integral(x**2, x, 0, {literal})"
        )

    def test_parser_limit_rejections_name_the_cause(self):
        for expression in ("-" * 2000 + "x", "-" * 100000 + "1"):
            with pytest.raises(ToolInputValidationError) as info:
                self.tool._parse_expression(expression)
            message = str(info.value)
            assert message.startswith("Not a valid expression: ")
            assert len(message) > len("Not a valid expression: ")

    def test_compute_catch_all_names_a_messageless_exception(self, monkeypatch):
        def broken(command):
            raise RuntimeError()

        monkeypatch.setattr(self.tool, "_handle_derivative", broken)
        with pytest.raises(ToolInvocationError) as info:
            self._use("derivative(x, x)")
        assert type(info.value) is ToolInvocationError
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
        assert str(info.value).endswith("Details: RuntimeError")
        assert type(info.value.__cause__) is RuntimeError

    def test_fractional_exponents_still_work(self):
        parse = self.tool._parse_expression
        x = sympy.Symbol("x")
        assert parse("x**(1/2)") == sympy.sqrt(x)
        assert parse("2**(1/2)") == sympy.sqrt(2)
        assert parse("9**(3/2)") == 27
        assert "16/3" in self._use("integral(x**(1/2), x, 0, 4)")

    def test_size_bound_follows_the_interpreter_limit(self, monkeypatch):
        import sys as _sys

        monkeypatch.setattr(_sys, "get_int_max_str_digits", lambda: 0)
        assert self.tool._parse_expression("9**5000") == 9**5000
        monkeypatch.setattr(_sys, "get_int_max_str_digits", lambda: 10)
        with pytest.raises(ToolInputValidationError, match="the limit is 10 digits"):
            self.tool._parse_expression("9**11")
        assert self.tool._parse_expression("9**10") == 9**10

    def test_sympify_is_not_imported(self):
        import fairlib.modules.action.tools.advanced_calculus_tool as module

        assert not hasattr(module, "sympify")
        assert not hasattr(module, "parse_expr")


# Where evaluation runs. Under default settings the tool evaluates on a worker
# thread under one lock; with bounds configured it evaluates in a bounded
# child through the security manager, and refuses without one. Every test
# below that spawns a child goes through the real worker; every process a
# test starts leads its own group and is force-killed when the test ends.
# Nothing here limits, signals or confines the pytest process.

import threading
from contextlib import suppress

from fairlib.core.agent_config import parse_agent_document
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ResourceExhaustedError,
    ToolInvocationError,
)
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

# One expression of each outcome the tool has: a derivative, an indefinite
# and a definite integral it answers; an unsupported command, a syntax error
# and a power the digit limit refuses (validation failures); and an integral
# with no closed form (a failed computation).
_EXPRESSIONS = [
    "derivative(x**2 + sin(x), x)",
    "integral(x**2, x)",
    "integral(x**2, x, 0, 2)",
    "solve(x**2, x)",
    "derivative(x**, x)",
    "derivative(9**9**9, x)",
    "integral(x**x, x)",
]

_SIMPLE = "derivative(x**2, x)"

# Passes every size guard and is still integrating after 20 s in-process.
_LONG_RUNNING = "integral(1/(x**200+1), x, 0, 1)"


def _outcome(run) -> tuple:
    """What one evaluation produced: its text, or its typed failure's kind and message."""
    try:
        return ("answer", run())
    except ToolInvocationError as error:
        return ("failure", error.kind, str(error))


def _in_process(expression: str) -> tuple:
    return _outcome(lambda: AdvancedCalculusTool()._compute(expression))


def _evaluate(tool: AdvancedCalculusTool, expression: str) -> tuple:
    return _outcome(
        lambda: asyncio.run(tool.acall(CalculusInput(expression=expression))).result
    )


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
    @pytest.mark.parametrize("expression", _EXPRESSIONS)
    def test_defaults_are_byte_identical_to_the_in_process_call(self, expression):
        assert _evaluate(AdvancedCalculusTool(), expression) == _in_process(expression)

    def test_the_loop_is_free_while_the_thread_evaluates(self, monkeypatch):
        def slow(self, expression):
            time.sleep(1.0)
            return "done"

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
                output = await AdvancedCalculusTool().acall(
                    CalculusInput(expression=_SIMPLE)
                )
            finally:
                beat.cancel()
                with suppress(asyncio.CancelledError):
                    await beat
            return output.result, ticks

        result, ticks = asyncio.run(run())
        assert result == "done"
        assert ticks >= 3

    def test_concurrent_calls_run_off_the_loop_and_never_overlap(self, monkeypatch):
        loop_thread = threading.get_ident()
        state = {"inside": False, "overlap": False}
        threads: list[int] = []

        def tracked(self, expression):
            threads.append(threading.get_ident())
            if state["inside"]:
                state["overlap"] = True
            state["inside"] = True
            time.sleep(0.2)
            state["inside"] = False
            return expression

        monkeypatch.setattr(AdvancedCalculusTool, "_compute", tracked)

        async def run():
            tool = AdvancedCalculusTool()
            return await asyncio.gather(
                tool.acall(CalculusInput(expression="a")),
                tool.acall(CalculusInput(expression="b")),
            )

        outputs = asyncio.run(run())
        assert [output.result for output in outputs] == ["a", "b"]
        assert len(threads) == 2
        assert loop_thread not in threads
        assert state["overlap"] is False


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
        def exhausted(self, command):
            raise MemoryError()

        monkeypatch.setattr(AdvancedCalculusTool, "_handle_derivative", exhausted)
        with pytest.raises(ToolInvocationError) as info:
            asyncio.run(
                AdvancedCalculusTool().invoke(CalculusInput(expression=_SIMPLE))
            )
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
            asyncio.run(
                AdvancedCalculusTool().invoke(CalculusInput(expression=_SIMPLE))
            )
        assert type(info.value.__cause__) is MemoryError


def _executor(manager) -> ToolExecutor:
    registry = ToolRegistry()
    registry.register_tool(AdvancedCalculusTool())
    return ToolExecutor(registry, security_manager=manager)


def _dispatch(executor: ToolExecutor, expression: str) -> str:
    return asyncio.run(
        executor.aexecute("advanced_calculus_tool", {"expression": expression})
    )


def _dispatched(executor: ToolExecutor, expression: str) -> tuple:
    return _outcome(lambda: _dispatch(executor, expression))


class TestTheBoundedChild:
    def test_a_simple_expression_renders_the_same_text(self, work_root, spawned):
        manager = BasicSecurityManager(compute_bounds=ComputeBounds(wall_seconds=30))
        assert _dispatched(_executor(manager), _SIMPLE) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    @pytest.mark.parametrize("expression", _EXPRESSIONS)
    def test_every_kind_of_answer_crosses_the_child(
        self, work_root, spawned, expression
    ):
        manager = BasicSecurityManager(compute_bounds=ComputeBounds(wall_seconds=30))
        assert _dispatched(_executor(manager), expression) == _in_process(expression)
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
            agent.tool_executor.aexecute(
                "advanced_calculus_tool", {"expression": _SIMPLE}
            )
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
            tool_name="advanced_calculus_tool",
            tool_input={"expression": _LONG_RUNNING},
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
_MEMORY_HUNGRY = "integral(x**4000*sin(x), x)"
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
