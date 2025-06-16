import re

from action.tools.base import Tool


def calculator_func(input: str) -> str:
    try:
        expr = re.findall(r"[0-9\.\+\-\*\/\(\)\s]+", input)
        if not expr:
            return "No valid math expression found."
        result = eval(expr[0].strip(), {"__builtins__": {}})
        return f"The result is {result}"
    except Exception as e:
        return f"Error evaluating expression: {e}"

class CalculatorTool(Tool):
    def __init__(self):
        super().__init__(
            name="calculator",
            description="Evaluates simple math expressions from text input.",
            func=calculator_func
        )
