import asyncio
import time

import pytest
import sympy
from sympy import expand, simplify

from fairlib.core.errors import ToolInputValidationError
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
            result = self._use(expression)
            assert "Error" in result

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
            result = self._use(expression)
            assert "Error" in result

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
            result = self._use(command)
            assert "Unsupported command" in result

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
        """Test that error messages are informative."""
        # Test malformed derivative
        result = self._use("derivative(x**2)")
        assert "Error" in result
        assert "parsing" in result or "Failed to compute" in result

        # Test malformed integral
        result = self._use("integral(x**2, x, 0)")
        assert "Error" in result
        assert "Invalid number of arguments" in result or "Failed to compute" in result

        # Test invalid function
        result = self._use("derivative(invalid_function(x), x)")
        assert "Error" in result
        assert "Failed to compute" in result or "parsing" in result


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

    def test_code_in_an_expression_is_rejected_not_executed(self):
        payload = f"__import__('os').system('touch {self.marker}')"
        for command in (
            f"derivative({payload}, x)",
            f"integral({payload}, x)",
            f"integral(x, x, 0, {payload})",
            f"integral(x, x, {payload}, 1)",
        ):
            result = self._use(command)
            assert result.startswith("Error parsing"), (command, result)
            assert "Unsupported call target: Attribute" in result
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
        # Through the tool, the same rejection is an error observation.
        assert "Error parsing" in self._use(f"derivative({expression}, x)")

    def test_keyword_arguments_are_rejected(self):
        with pytest.raises(
            ToolInputValidationError, match="'log' takes positional arguments only"
        ):
            self.tool._parse_expression("log(x, base=2)")

    @pytest.mark.parametrize("var", ["1", "pi", "E", "a b", "x.y", ""])
    def test_variable_must_be_a_plain_identifier(self, var):
        result = self._use(f"derivative(x**2, {var})")
        assert "Error parsing" in result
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
        observation = self._use(f"derivative({expression}*x, x)")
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
        observation = self._use(command)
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
            observation = self._use(command)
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
        observation = self._use(f"integral({expression}, x, 0, 1)")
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
        observation = self._use("derivative(10**4298*x**4300, x)")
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
        assert "Only finite numeric constants" in self._use(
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
        def exhausted(command):
            raise MemoryError()

        monkeypatch.setattr(self.tool, "_handle_derivative", exhausted)
        observation = self._use("derivative(x, x)")
        assert observation.endswith("Details: MemoryError")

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

import ast
import os
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import fairlib.core.config as config_mod
import fairlib.modules.action.tools.advanced_calculus_tool as calculus_module
import fairlib.modules.security.basic_security_manager as manager_mod
from fairlib.core.agent_config import parse_agent_document
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    ConfigurationError,
    ResourceBoundExceededError,
    ResourceExhaustedError,
    SandboxUnavailableError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ToolCallPostEvent
from fairlib.core.interfaces.llm import ModelDescription
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.message import Action
from fairlib.core.sandbox import (
    Bound,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    RaisedInChild,
    is_bounded_entry_point,
)
from fairlib.core.security_context import security_manager_scope
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.advanced_calculus_tool import (
    ENTRY_POINT,
    compute_expression,
)
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.factory import AgentFactory
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

# Generous on purpose: a loaded machine must not fail a test that is about
# what happened, not how fast.
PATIENCE_SECONDS = 60.0

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="bounded runs are verified on Linux only: they need POSIX rlimits, "
    "process groups and /proc",
)

# One expression of each kind the tool answers: a derivative, an indefinite
# and a definite integral, an unsupported command, a syntax error and a power
# the digit limit refuses.
_EXPRESSIONS = [
    "derivative(x**2 + sin(x), x)",
    "integral(x**2, x)",
    "integral(x**2, x, 0, 2)",
    "solve(x**2, x)",
    "derivative(x**, x)",
    "derivative(9**9**9, x)",
]

_SIMPLE = "derivative(x**2, x)"

# Passes every size guard and is still integrating after 20 s in-process.
_LONG_RUNNING = "integral(1/(x**200+1), x, 0, 1)"


def _stat_fields(pid: int) -> Optional[list[str]]:
    """The fields of /proc/pid/stat after the command name: state, ppid, pgrp, ..."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return text.rsplit(")", 1)[1].split()


def _group_members(pgid: int) -> list[int]:
    """Every live process whose process group is pgid."""
    members = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        fields = _stat_fields(int(name))
        if fields is not None and fields[0] != "Z" and int(fields[2]) == pgid:
            members.append(int(name))
    return members


def _wait_group_gone(pgid: int, timeout: float = PATIENCE_SECONDS) -> list[int]:
    deadline = time.monotonic() + timeout
    members = _group_members(pgid)
    while members and time.monotonic() < deadline:
        time.sleep(0.05)
        members = _group_members(pgid)
    return members


@pytest.fixture
def work_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Put every work directory under the test's directory and demand none is left."""
    root = tmp_path / "work"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    yield root
    assert sorted(item.name for item in root.iterdir()) == []


@pytest.fixture
def bounded_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give one test a fresh process-wide pool; shut it down waiting after.

    The manager's pool is process-wide and created lazily, so a test that
    ran a child through it would otherwise leave that pool's idle threads
    to every later test in the session.
    """
    monkeypatch.setattr(manager_mod, "_POOL_THREADS", 4)
    monkeypatch.setattr(manager_mod, "_POOL", None)
    yield
    pool = manager_mod._POOL
    if pool is not None:
        pool.shutdown(wait=True)


@pytest.fixture
def spawned(
    monkeypatch: pytest.MonkeyPatch, bounded_pool: None
) -> Iterator[list[subprocess.Popen]]:
    """Record every process started during the test; force-kill each group at the end.

    Every spawning test also takes a pool of its own through bounded_pool.
    """
    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    def recording(*args: Any, **kwargs: Any) -> subprocess.Popen:
        process = real(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", recording)
    try:
        yield started
    finally:
        for process in started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


@pytest.fixture
def compute(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Set fields of limits.compute for one test."""

    def configure(**fields: Any) -> None:
        for name, value in fields.items():
            monkeypatch.setattr(config_mod.settings.limits.compute, name, value)

    return configure


def _in_process(expression: str) -> str:
    return AdvancedCalculusTool()._compute(expression)


def _evaluate(tool: AdvancedCalculusTool, expression: str) -> str:
    return asyncio.run(tool.acall(CalculusInput(expression=expression))).result


class _StubModel:
    """Constructor-compatible stand-in for the factory; never invoked."""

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


class TestEntryPoint:
    def test_the_entry_point_name_is_a_module_constant(self):
        assert ENTRY_POINT == (
            "fairlib.modules.action.tools.advanced_calculus_tool:compute_expression"
        )
        assert is_bounded_entry_point(compute_expression)

    @pytest.mark.parametrize("expression", _EXPRESSIONS)
    def test_the_entry_point_returns_the_in_process_text(self, expression):
        assert compute_expression(expression) == _in_process(expression)

    def test_a_memory_error_at_the_parse_site_crosses_under_a_memory_bound(
        self, monkeypatch
    ):
        def exhausted(*args, **kwargs):
            raise MemoryError()

        monkeypatch.setattr(ast, "parse", exhausted)
        with pytest.raises(MemoryError):
            compute_expression(_SIMPLE, memory_bounded=True)
        assert compute_expression(_SIMPLE) == (
            "Error parsing derivative expression. Details: "
            "Not a valid expression: MemoryError"
        )
        assert compute_expression(_SIMPLE, memory_bounded=False) == (
            "Error parsing derivative expression. Details: "
            "Not a valid expression: MemoryError"
        )

    def test_a_memory_error_at_the_compute_site_crosses_under_a_memory_bound(
        self, monkeypatch
    ):
        def exhausted(*args, **kwargs):
            raise MemoryError()

        monkeypatch.setattr(calculus_module, "integrate", exhausted)
        with pytest.raises(MemoryError):
            compute_expression("integral(x**2, x)", memory_bounded=True)
        assert compute_expression("integral(x**2, x)") == (
            "Error: Failed to compute expression. Details: MemoryError"
        )

    def test_the_flag_is_not_module_state(self, monkeypatch):
        def exhausted(*args, **kwargs):
            raise MemoryError()

        monkeypatch.setattr(calculus_module, "integrate", exhausted)
        with pytest.raises(MemoryError):
            compute_expression("integral(x**2, x)", memory_bounded=True)
        # A tool built afterwards still swallows the error as it always has.
        assert _in_process("integral(x**2, x)") == (
            "Error: Failed to compute expression. Details: MemoryError"
        )


class TestConstructor:
    def test_a_plain_tool_still_constructs(self):
        tool = AdvancedCalculusTool()
        assert tool.name == "advanced_calculus_tool"

    def test_bounds_of_the_wrong_type_are_refused(self):
        with pytest.raises(ConfigurationError, match="ComputeBounds"):
            AdvancedCalculusTool(bounds={"wall_seconds": 5})  # type: ignore[arg-type]

    def test_a_manager_of_the_wrong_type_is_refused(self):
        with pytest.raises(ConfigurationError, match="AbstractSecurityManager"):
            AdvancedCalculusTool(security_manager=object())  # type: ignore[arg-type]


class TestBoundsWithoutAManager:
    def test_per_call_bounds_refuse_and_spawn_nothing(self, spawned):
        tool = AdvancedCalculusTool(bounds=ComputeBounds(wall_seconds=5))
        with pytest.raises(SandboxUnavailableError) as info:
            _evaluate(tool, _SIMPLE)
        assert info.value.required is IsolationLevel.BOUNDED
        assert info.value.available == frozenset()
        message = str(info.value)
        assert "bounds=" in message
        assert "security manager" in message
        assert "ToolExecutor" in message
        assert spawned == []

    def test_configured_bounds_refuse_and_spawn_nothing(self, spawned, compute):
        compute(wall_seconds=5)
        with pytest.raises(SandboxUnavailableError) as info:
            _evaluate(AdvancedCalculusTool(), _SIMPLE)
        assert info.value.required is IsolationLevel.BOUNDED
        assert info.value.available == frozenset()
        message = str(info.value)
        assert "limits.compute" in message
        assert "security manager" in message
        assert spawned == []


@linux_only
class TestTheBoundedChild:
    def test_a_simple_expression_renders_the_same_text(self, work_root, spawned):
        tool = AdvancedCalculusTool(
            bounds=ComputeBounds(wall_seconds=30),
            security_manager=BasicSecurityManager(),
        )
        assert _evaluate(tool, _SIMPLE) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    @pytest.mark.parametrize("expression", _EXPRESSIONS)
    def test_every_kind_of_answer_crosses_the_child(
        self, work_root, spawned, expression
    ):
        tool = AdvancedCalculusTool(
            bounds=ComputeBounds(wall_seconds=30),
            security_manager=BasicSecurityManager(),
        )
        assert _evaluate(tool, expression) == _in_process(expression)
        assert len(spawned) == 1

    def test_an_all_zero_value_cannot_widen_past_the_settings(
        self, work_root, spawned, compute
    ):
        compute(wall_seconds=30)
        tool = AdvancedCalculusTool(
            bounds=ComputeBounds(), security_manager=BasicSecurityManager()
        )
        assert _evaluate(tool, _SIMPLE) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    def test_the_ambient_manager_serves_a_tool_with_bounds_only(
        self, work_root, spawned
    ):
        tool = AdvancedCalculusTool(bounds=ComputeBounds(wall_seconds=30))

        async def run() -> str:
            with security_manager_scope(BasicSecurityManager()):
                return (await tool.acall(CalculusInput(expression=_SIMPLE))).result

        assert asyncio.run(run()) == _in_process(_SIMPLE)
        assert len(spawned) == 1

    def test_a_worker_clone_in_scope_serves_the_tool(self, work_root, spawned):
        tool = AdvancedCalculusTool(bounds=ComputeBounds(wall_seconds=30))
        clone = BasicSecurityManager().with_capability_bag(
            CapabilityBag.from_grants(tools=["advanced_calculus_tool"])
        )

        async def run() -> str:
            with security_manager_scope(clone):
                return (await tool.acall(CalculusInput(expression=_SIMPLE))).result

        assert asyncio.run(run()) == _in_process(_SIMPLE)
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
        assert observation == _in_process(_SIMPLE)
        assert len(spawned) == 1


@linux_only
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
        registry.register_tool(AdvancedCalculusTool(bounds=bounds))
        bus = AgentEventBus()
        posts: list[ToolCallPostEvent] = []
        bus.subscribe(ToolCallPostEvent, posts.append)
        executor = ToolExecutor(
            registry, security_manager=BasicSecurityManager(), events=bus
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


# Measured on a 48-core Linux host: the calculus entry point's address-space
# floor is between 88 and 96 MiB (the trivial derivative completes at 96 MiB
# and trips MEMORY at 88), and this integral trips MEMORY within 6 s at every
# ceiling from 96 to 192 MiB, and reaches the wall clock at 224 MiB, so the
# ceiling below sits in the middle of that band.
_MEMORY_HUNGRY = "integral(x**4000*sin(x), x)"
_MEMORY_CEILING = 144 * 1024 * 1024


@linux_only
class TestAMemoryTripThroughTheChild:
    def test_the_trip_is_the_memory_bound_not_a_completed_error(
        self, work_root, spawned, compute
    ):
        compute(memory_bytes=_MEMORY_CEILING, wall_seconds=30)
        tool = AdvancedCalculusTool(security_manager=BasicSecurityManager())
        started = time.monotonic()
        with pytest.raises(ResourceBoundExceededError) as info:
            _evaluate(tool, _MEMORY_HUNGRY)
        assert time.monotonic() - started < 60
        assert info.value.bound is Bound.MEMORY
        assert info.value.limit == _MEMORY_CEILING
        assert len(spawned) == 1
        assert _wait_group_gone(spawned[0].pid) == []


class _RecordingManager(AbstractSecurityManager):
    """A double that records what the tool hands the seam and answers with a fixed result."""

    def __init__(self, result: BoundedResult) -> None:
        self.result = result
        self.calls: list[tuple[str, dict, Optional[ComputeBounds], IsolationLevel]] = []

    def sandbox_code_execution(self, code: str, language: str = "python") -> Any:
        return None

    async def asandbox_code_execution(self, code: str, language: str = "python") -> Any:
        return None

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        return True

    async def arun_bounded(
        self,
        entry_point: str,
        arguments,
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
    ) -> BoundedResult:
        self.calls.append((entry_point, dict(arguments), bounds, required))
        return self.result


class TestWhatTheToolHandsTheSeam:
    def test_the_per_call_opinion_and_the_flag_off_without_a_memory_bound(self):
        manager = _RecordingManager(_bounded("2*x", None))
        bounds = ComputeBounds(wall_seconds=5)
        tool = AdvancedCalculusTool(bounds=bounds, security_manager=manager)
        assert _evaluate(tool, _SIMPLE) == "2*x"
        assert manager.calls == [
            (
                ENTRY_POINT,
                {"expression": _SIMPLE, "memory_bounded": False},
                bounds,
                IsolationLevel.BOUNDED,
            )
        ]

    def test_the_flag_is_on_under_a_memory_bound_from_the_settings(self, compute):
        compute(memory_bytes=512 * 1024 * 1024, wall_seconds=5)
        manager = _RecordingManager(_bounded("2*x", None))
        tool = AdvancedCalculusTool(security_manager=manager)
        assert _evaluate(tool, _SIMPLE) == "2*x"
        [(entry_point, arguments, bounds, required)] = manager.calls
        assert entry_point == ENTRY_POINT
        assert arguments == {"expression": _SIMPLE, "memory_bounded": True}
        assert bounds is None
        assert required is IsolationLevel.BOUNDED

    def test_the_ambient_manager_wins_over_the_constructed_one(self, compute):
        compute(wall_seconds=5)
        constructed = _RecordingManager(_bounded("constructed", None))
        ambient = _RecordingManager(_bounded("ambient", None))
        tool = AdvancedCalculusTool(security_manager=constructed)

        async def run() -> str:
            with security_manager_scope(ambient):
                return (await tool.acall(CalculusInput(expression=_SIMPLE))).result

        assert asyncio.run(run()) == "ambient"
        assert constructed.calls == []
        assert len(ambient.calls) == 1

    def test_a_raise_in_the_child_is_rendered_not_raised(self, compute):
        compute(wall_seconds=5)
        manager = _RecordingManager(_bounded(None, RaisedInChild("ValueError", "boom")))
        tool = AdvancedCalculusTool(security_manager=manager)
        assert _evaluate(tool, _SIMPLE) == (
            "Error: Failed to compute expression. Details: boom"
        )


def _bounded(value, raised) -> BoundedResult:
    return BoundedResult(
        value=value,
        raised=raised,
        stdout="",
        stderr="",
        truncated=frozenset(),
        isolation=IsolationLevel.BOUNDED,
        exit_status=0,
        duration_seconds=0.1,
    )


class TestResultMapping:
    def test_a_raise_in_the_child_is_the_tools_error_text(self):
        tool = AdvancedCalculusTool()
        text = tool._render_result(_bounded(None, RaisedInChild("ValueError", "boom")))
        assert text == "Error: Failed to compute expression. Details: boom"

    def test_a_messageless_raise_names_the_type(self):
        tool = AdvancedCalculusTool()
        text = tool._render_result(_bounded(None, RaisedInChild("MemoryError", "")))
        assert text == "Error: Failed to compute expression. Details: MemoryError"

    def test_a_completed_text_is_returned_verbatim(self):
        assert AdvancedCalculusTool()._render_result(_bounded("2*x", None)) == "2*x"

    @pytest.mark.parametrize("value", [None, 7, ["2*x"], {"result": "2*x"}, True])
    def test_a_value_that_is_not_text_is_refused(self, value):
        with pytest.raises(ToolInvocationError) as info:
            AdvancedCalculusTool()._render_result(_bounded(value, None))
        assert info.value.tool_name == "advanced_calculus_tool"
        assert info.value.kind is ToolInvocationError.Kind.UNKNOWN
