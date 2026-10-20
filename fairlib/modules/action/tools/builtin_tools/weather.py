# <NOT_REVIEWED>
# action/tools/builtin_tools/weather.py
"""
A simulated weather tool, used in examples and tests.
"""

import re

from pydantic import BaseModel, Field

from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)


class WeatherInput(BaseModel):
    """The natural-language weather query."""

    query: str = Field(
        description="A query naming a city, e.g. 'what is the weather in London?'."
    )


class WeatherTool(AbstractTool):
    """
    A simulated tool that returns a fixed weather forecast for the city named
    in a natural-language query. It makes no real API call.
    """

    name: str = "weather"
    description: str = "Provides a simulated weather forecast for a given city. Use this to find the weather."
    input_schema = WeatherInput
    output_schema = TextResult
    # Simulated: it returns hardcoded data and makes no real call, so it is
    # read-only. A real weather tool calling an API would be EXTERNAL.
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: WeatherInput) -> ToolOutput:
        """
        Parse a city name from the query and return a fixed forecast for it.

        Args:
            tool_input: The weather query carrying the natural language text.

        Returns:
            A TextResult containing the simulated weather information.
        """
        query = tool_input.query
        # The city is the capitalized phrase following "in" or "at".
        match = re.search(r"(?:in|at)\s+([A-Z][a-zA-Z\s]+)", query)

        city = match.group(1).strip() if match else "your city"

        # Hardcoded response; a real tool would call a weather service here.
        return TextResult(
            result=f"The weather in {city} is currently 22 degrees C with scattered clouds."
        )
