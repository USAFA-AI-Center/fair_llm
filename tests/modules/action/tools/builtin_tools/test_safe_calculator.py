# test_safe_calculator.py
import pytest
from fairlib.modules.action.tools.builtin_tools.safe_calculator import SafeCalculatorTool


class TestSafeCalculatorTool:
    """Test suite for SafeCalculatorTool class."""

    @pytest.fixture
    def calculator(self):
        """Create a SafeCalculatorTool instance for testing."""
        return SafeCalculatorTool()

    def test_basic_addition(self, calculator):
        """Test basic addition operation."""
        result = calculator.use("5 + 3")
        assert "The result of '5 + 3' is 8" in result

    def test_basic_subtraction(self, calculator):
        """Test basic subtraction operation."""
        result = calculator.use("10 - 4")
        assert "The result of '10 - 4' is 6" in result

    def test_basic_multiplication(self, calculator):
        """Test basic multiplication operation."""
        result = calculator.use("6 * 7")
        assert "The result of '6 * 7' is 42" in result

    def test_basic_division(self, calculator):
        """Test basic division operation."""
        result = calculator.use("15 / 3")
        assert "The result of '15 / 3' is 5.0" in result

    def test_division_with_remainder(self, calculator):
        """Test division that results in a float."""
        result = calculator.use("7 / 2")
        assert "The result of '7 / 2' is 3.5" in result

    def test_order_of_operations(self, calculator):
        """Test that multiplication and division have higher precedence than addition and subtraction."""
        result = calculator.use("2 + 3 * 4")
        assert "The result of '2 + 3 * 4' is 14" in result

    def test_parentheses_override_precedence(self, calculator):
        """Test that parentheses override operator precedence."""
        result = calculator.use("(2 + 3) * 4")
        assert "The result of '(2 + 3) * 4' is 20" in result

    def test_complex_expression(self, calculator):
        """Test a complex expression with multiple operations and parentheses."""
        result = calculator.use("(10 + 5) * (3 - 1) / 2")
        assert "The result of '(10 + 5) * (3 - 1) / 2' is 15.0" in result

    def test_unary_plus(self, calculator):
        """Test unary plus operator."""
        result = calculator.use("+5")
        assert "The result of '+5' is 5" in result

    def test_unary_minus(self, calculator):
        """Test unary minus operator."""
        result = calculator.use("-3")
        assert "The result of '-3' is -3" in result

    def test_negative_number_in_expression(self, calculator):
        """Test expressions with negative numbers."""
        result = calculator.use("5 + (-3)")
        assert "The result of '5 + (-3)' is 2" in result

    def test_float_numbers(self, calculator):
        """Test expressions with floating point numbers."""
        result = calculator.use("3.5 + 2.1")
        assert "The result of '3.5 + 2.1' is 5.6" in result

    def test_zero_division_error(self, calculator):
        """Test that division by zero is handled gracefully."""
        result = calculator.use("5 / 0")
        assert "Error:" in result
        assert "division by zero" in result.lower()

    def test_unsupported_operators(self, calculator):
        """Test that unsupported operators are handled gracefully."""
        result = calculator.use("5 ** 2")  # Power operator not supported
        assert "Error:" in result

    def test_empty_expression(self, calculator):
        """Test that empty expressions are handled gracefully."""
        result = calculator.use("")
        assert "Error:" in result

    def test_whitespace_handling(self, calculator):
        """Test that expressions with whitespace are handled correctly."""
        result = calculator.use("  5  +  3  ")
        assert "The result of " in result

    def test_single_number(self, calculator):
        """Test that a single number expression is handled correctly."""
        result = calculator.use("42")
        assert "The result of '42' is 42" in result

    def test_nested_parentheses(self, calculator):
        """Test expressions with nested parentheses."""
        result = calculator.use("((2 + 3) * 4) + 1")
        assert "The result of '((2 + 3) * 4) + 1' is 21" in result

    def test_mixed_operations_with_decimals(self, calculator):
        """Test mixed operations with decimal numbers."""
        result = calculator.use("3.14 * 2 + 1.86")
        assert "The result of '3.14 * 2 + 1.86' is 8.14" in result

    def test_large_numbers(self, calculator):
        """Test expressions with large numbers."""
        result = calculator.use("1000000 + 2000000")
        assert "The result of '1000000 + 2000000' is 3000000" in result

    def test_negative_result(self, calculator):
        """Test expressions that result in negative numbers."""
        result = calculator.use("5 - 10")
        assert "The result of '5 - 10' is -5" in result

    def test_operators_attribute(self, calculator):
        """Test that the _operators attribute contains the expected operators."""
        expected_operators = {
            'Add', 'Sub', 'Mult', 'Div', 'USub', 'UAdd'
        }
        actual_operators = {op.__name__ for op in calculator._operators.keys()}
        assert actual_operators == expected_operators

    def test_private_eval_method_binop(self, calculator):
        """Test the private _eval method with binary operations."""
        import ast
        # Create a simple binary operation AST node
        left = ast.Constant(value=5)
        right = ast.Constant(value=3)
        binop = ast.BinOp(left=left, op=ast.Add(), right=right)
        
        result = calculator._eval(binop)
        assert result == 8

    def test_private_eval_method_unaryop(self, calculator):
        """Test the private _eval method with unary operations."""
        import ast
        # Create a simple unary operation AST node
        operand = ast.Constant(value=5)
        unaryop = ast.UnaryOp(op=ast.USub(), operand=operand)
        
        result = calculator._eval(unaryop)
        assert result == -5

    def test_private_eval_method_constant(self, calculator):
        """Test the private _eval method with constant nodes."""
        import ast
        # Test integer constant
        int_const = ast.Constant(value=42)
        result = calculator._eval(int_const)
        assert result == 42
        
        # Test float constant
        float_const = ast.Constant(value=3.14)
        result = calculator._eval(float_const)
        assert result == 3.14

    def test_private_eval_method_unsupported_node(self, calculator):
        """Test that unsupported AST nodes raise appropriate errors."""
        import ast
        # Create an unsupported AST node type
        unsupported_node = ast.Name(id='x', ctx=ast.Load())
        
        with pytest.raises(ValueError, match="Unsupported expression node"):
            calculator._eval(unsupported_node)

    def test_private_eval_method_unsupported_operator(self, calculator):
        """Test that unsupported operators raise appropriate errors."""
        import ast
        # Create a binary operation with unsupported operator
        left = ast.Constant(value=5)
        right = ast.Constant(value=3)
        # Use a mock operator that's not in the supported operators
        mock_op = type('MockOp', (), {})()
        binop = ast.BinOp(left=left, op=mock_op, right=right)
        
        with pytest.raises(ValueError, match="Unsupported operator"):
            calculator._eval(binop) 
