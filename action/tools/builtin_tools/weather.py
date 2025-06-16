import re

from action.tools.base import Tool


def weather_func(input: str) -> str:
    match = re.search(r"(?:in|at)\s+([A-Z][a-zA-Z\s]+)", input)
    city = match.group(1).strip() if match else "your city"
    return f"The weather in {city} is currently 22°C with scattered clouds."

class WeatherTool(Tool):
    def __init__(self):
        super().__init__(
            name="weather",
            description="Provides a simulated weather forecast for a given city.",
            func=weather_func
        )