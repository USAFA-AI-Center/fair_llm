# action/tools/registry.py
"""
This module provides a concrete implementation of the AbstractToolRegistry.
"""

import logging
from typing import Dict, Optional
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.errors import ConfigurationError

logger = logging.getLogger(__name__)

class ToolRegistry(AbstractToolRegistry):
    """
    A concrete implementation of a tool registry that holds and manages a
    collection of tools for an agent.

    This implementation allows for tools to be dynamically registered, making it
    flexible for creating agents with different capabilities.
    """
    def __init__(self):
        """Initializes the ToolRegistry with an empty dictionary to store tools."""
        self._tools: Dict[str, AbstractTool] = {}

    def register_tool(self, tool: AbstractTool):
        """
        Adds a tool instance to the registry, making it available for use.

        The tool is stored using its `name` attribute as the key. A name is the
        identifier the planner emits to dispatch the tool, so it must be unique:
        registering a second tool under a name already present would silently
        shadow the first and make dispatch ambiguous. That is a configuration
        error, raised rather than swallowed.

        Args:
            tool: An instance of a class that inherits from AbstractTool.

        Raises:
            ConfigurationError: if the tool has no name, or a tool is already
                registered under that name.
        """
        if not tool.name:
            raise ConfigurationError("Tool must have a name attribute.")
        if tool.name in self._tools:
            raise ConfigurationError(
                f"A tool named '{tool.name}' is already registered; tool names must be "
                f"unique so the planner can dispatch by name without ambiguity."
            )
        logger.debug(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[AbstractTool]:
        """
        Retrieves a single tool from the registry by its name.

        Args:
            name: The name of the tool to retrieve.

        Returns:
            The tool instance if found, otherwise None.
        """
        return self._tools.get(name)

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """
        Returns a dictionary of all tools currently in the registry.

        Returns:
            A dictionary where keys are tool names and values are the
            tool instances.
        """
        return self._tools

