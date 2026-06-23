# action/tools/builtin_tools/weather.py
"""
This module provides a built-in, simulated tool for fetching weather information.
"""
import re

from pydantic import BaseModel, Field

# The AbstractTool class defines the required interface for all tools.
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult, ToolOutput


class WeatherInput(BaseModel):
    """The natural-language weather query."""
    query: str = Field(description="A query naming a city, e.g. 'what is the weather in London?'.")


class WeatherTool(AbstractTool):
    """
    A simulated tool that provides a fake weather forecast for a given city.

    This tool demonstrates how to create a simple, regex-based tool. It does not
    make a real API call but instead returns a hardcoded weather string. It is
    designed to parse a city name from a natural language query.
    """
    # The 'name' attribute is a unique identifier for the tool that the planner uses.
    name: str = "weather"
    # The 'description' helps the planner understand what the tool does and when to use it.
    description: str = "Provides a simulated weather forecast for a given city. Use this to find the weather."
    input_schema = WeatherInput
    output_schema = TextResult
    # Simulated: it returns hardcoded data and makes no real call, so it is
    # read-only. A real weather tool calling an API would be EXTERNAL.
    side_effect = SideEffect.READ_ONLY

    async def acall(self, tool_input: WeatherInput) -> ToolOutput:
        """
        Executes the weather tool's logic.

        This method attempts to parse a city name from the input query and
        returns a fixed, simulated weather forecast for that city.

        Args:
            tool_input: The weather query carrying the natural language text.

        Returns:
            A TextResult containing the simulated weather information.
        """
        query = tool_input.query
        # This regular expression looks for a city name following "in" or "at".
        # - (?:in|at): A non-capturing group to match either "in" or "at".
        # - \s+: Matches one or more whitespace characters.
        # - ([A-Z][a-zA-Z\s]+): A capturing group for the city name, which must
        #   start with a capital letter.
        match = re.search(r"(?:in|at)\s+([A-Z][a-zA-Z\s]+)", query)

        # If a city is found in the query, use it. Otherwise, default to a generic placeholder.
        city = match.group(1).strip() if match else "your city"

        # This is a hardcoded response for simulation purposes.
        # A real implementation would make an API call to a weather service here.
        return TextResult(result=f"The weather in {city} is currently 22°C with scattered clouds.")