# fairlib.core.interfaces/executor.py

from abc import ABC, abstractmethod

"""
This module defines the abstract interface for a tool-executing component.

The executor is the seam between the planner and the typed tool contract. It
receives the planner's raw tool_input (a string, a dict, or an already-built
model), coerces it into the target tool's input schema, awaits the tool, and
returns the rendered observation string. Execution is async only: the agent
loop awaits it, and tools are async by contract.
"""


class AbstractToolExecutor(ABC):
    """
    An abstract interface for a class that is responsible for executing tools.

    This decouples the agent's decision-making logic from the actual
    implementation of how a tool is run, allowing for different execution
    strategies (e.g., local, sandboxed, remote).
    """

    @abstractmethod
    async def aexecute(self, tool_name: str, tool_input: object) -> str:
        """
        Asynchronously executes a tool and returns its rendered observation.

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The raw input the planner produced for the tool. The
                executor coerces this into the tool's input schema before the
                tool runs.

        Returns:
            The rendered observation string from the tool's output.

        Raises:
            ToolInvocationError: when the named tool is missing, the input
                cannot be coerced to the tool's schema, security validation
                rejects the input, or the tool itself fails. The failure
                carries the tool name so the agent loop can route on it
                without parsing the observation string.
        """
        ...
