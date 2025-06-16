from fair_llm.core.interfaces.tools import Tool
import math

def safe_eval(expression: str) -> float:
    try:
        return eval(expression, {"__builtins__": None}, math.__dict__)
    except Exception:
        return float("nan")

calculator = Tool(
    name="calculator",
    description="Evaluates simple math expressions using Python eval with math support.",
    func=lambda expression: {"result": safe_eval(expression)},
    input_schema={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A mathematical expression (e.g., '2 + 2 * 3')"
            }
        },
        "required": ["expression"]
    }
)