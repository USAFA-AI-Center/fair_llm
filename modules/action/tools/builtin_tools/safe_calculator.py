# action/tools/builtin_tools/safe_calculator.py
 
import operator
import re
from modules.action.tools.base import AbstractTool

class SafeCalculatorTool(AbstractTool):
    """
    A calculator tool that safely evaluates mathematical expressions.
    It supports addition, subtraction, multiplication, and division.
    This implementation avoids the use of `eval()` for security.
    """
    name = "safe_calculator"
    description = (
        "A tool to evaluate basic arithmetic expressions. "
        "Input should be a string like '10 + 5 * (2 - 3)'. "
        "Supports +, -, *, / operators and parentheses."
    )

    def __init__(self):
        self._ops = {
            '+': operator.add,
            '-': operator.sub,
            '*': operator.mul,
            '/': operator.truediv
        }
        # A more robust regex might be needed for complex expressions
        self._token_pattern = re.compile(r"(\b\d+\b|[\(\)\+\-\*\/])")

    def use(self, expression: str) -> str:
        """
        Safely evaluates the given mathematical expression.
        """
        try:
            tokens = self._token_pattern.findall(expression)
            result = self._evaluate_tokens(tokens)
            return f"The result of '{expression}' is {result}"
        except Exception as e:
            return f"Error: Could not evaluate expression. Invalid format or unsupported operation. Details: {e}"

    def _evaluate_tokens(self, tokens):
        """
        Evaluates tokens using a standard shunting-yard like algorithm.
        This is a simplified implementation for demonstration.
        """
        if not tokens:
            raise ValueError("No tokens to evaluate")

        values = []
        ops = []

        precedence = {'+': 1, '-': 1, '*': 2, '/': 2}

        def apply_op():
            op = ops.pop()
            right = values.pop()
            left = values.pop()
            values.append(self._ops[op](left, right))

        for token in tokens:
            if token.isdigit():
                values.append(int(token))
            elif token == '(':
                ops.append(token)
            elif token == ')':
                while ops and ops[-1] != '(':
                    apply_op()
                if not ops or ops.pop() != '(':
                    raise ValueError("Mismatched parentheses")
            elif token in self._ops:
                while ops and ops[-1] != '(' and precedence.get(ops[-1], 0) >= precedence.get(token, 0):
                    apply_op()
                ops.append(token)
            else:
                raise ValueError(f"Unsupported token: {token}")

        while ops:
            apply_op()

        if len(values) != 1 or ops:
            raise ValueError("Malformed expression")
            
        return values[0]