from action.tools.builtin_tools.calculator import CalculatorTool
from action.tools.builtin_tools.weather import WeatherTool


class ToolRegistry:
    def __init__(self):
        self.tools = {
            "weather": WeatherTool(),
            "calculator": CalculatorTool(),
            # add more tools here
        }

    def get_tool(self, name):
        return self.tools.get(name)
