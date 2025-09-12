# action/tools/registry.py

import logging
from typing import Dict, Optional, List, Type
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry

logger = logging.getLogger(__name__)

"""
This module provides a concrete implementation of the AbstractToolRegistry.
"""

class ToolRegistry(AbstractToolRegistry):
    """
    A concrete implementation of a tool registry that holds and manages a
    collection of tools for an agent.

    This implementation allows for tools to be dynamically registered, making it
    flexible for creating agents with different capabilities.
    """

    """
    A concrete implementation of a tool registry that holds and manages a
    collection of tools for an agent.

    This implementation allows for tools to be dynamically registered, making it
    flexible for creating agents with different capabilities.
    """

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

        The tool is stored using its `name` attribute as the key.

        Args:
            tool: An instance of a class that inherits from AbstractTool.
        """
        if not hasattr(tool, 'name'):
            raise ValueError("Tool must have a 'name' attribute.")

        """
        Adds a tool instance to the registry, making it available for use.

        The tool is stored using its `name` attribute as the key.

        Args:
            tool: An instance of a class that inherits from AbstractTool.
        """

        """
        Adds a tool instance to the registry, making it available for use.

        The tool is stored using its `name` attribute as the key.

        Args:
            tool: An instance of a class that inherits from AbstractTool.
        """

        if not tool.name:
            raise ValueError("Tool must have a non-empty name attribute.")
        if not isinstance(tool, AbstractTool):
            raise TypeError("Tool must be an instance of AbstractTool")
        
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already exists in registry. Overwriting.")
        
        logger.info(f"Registered tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[AbstractTool]:
        """
        Retrieves a single tool from the registry by its name.

        Args:
            name: The name of the tool to retrieve.

        Returns:
            The tool instance if found, otherwise None.
        """
        if not name:
            logger.warning("Attempted to get tool with empty name")
            return None

        """
        Retrieves a single tool from the registry by its name.

        Args:
            name: The name of the tool to retrieve.

        Returns:
            The tool instance if found, otherwise None.
        """

        """
        Retrieves a single tool from the registry by its name.

        Args:
            name: The name of the tool to retrieve.

        Returns:
            The tool instance if found, otherwise None.
        """

        tool = self._tools.get(name)
        if tool:
            logger.debug(f"Retrieved tool: {name}")
        else:
            logger.debug(f"Tool not found: {name}")
        return tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """
        Returns a dictionary of all tools currently in the registry.

        Returns:
            A dictionary where keys are tool names and values are the
            tool instances.
        """
        return self._tools.copy()

    def register_tools(self, tools: List[AbstractTool]):
        """
        Registers multiple tools at once.
        
        Args:
            tools: A list of tool instances to register.
        """
        for tool in tools:
            self.register_tool(tool)
        logger.info(f"Registered {len(tools)} tools")

    def remove_tool(self, name: str) -> bool:
        """
        Removes a tool from the registry.
        
        Args:
            name: The name of the tool to remove.
            
        Returns:
            True if the tool was removed, False if it didn't exist.
        """
        if name in self._tools:
            del self._tools[name]
            logger.info(f"Removed tool: {name}")
            return True
        else:
            logger.warning(f"Attempted to remove non-existent tool: {name}")
            return False

    def has_tool(self, name: str) -> bool:
        """
        Checks if a tool exists in the registry.
        
        Args:
            name: The name of the tool to check.
            
        Returns:
            True if the tool exists, False otherwise.
        """
        return name in self._tools

    def clear(self):
        """Removes all tools from the registry."""
        self._tools.clear()
        logger.info("Cleared all tools from registry")

    def count(self) -> int:
        """
        Returns the number of tools in the registry.
        
        Returns:
            The number of tools currently registered.
        """

        """
        Returns a dictionary of all tools currently in the registry.

        Returns:
            A dictionary where keys are tool names and values are the
            tool instances.
        """

        """
        Returns a dictionary of all tools currently in the registry.

        Returns:
            A dictionary where keys are tool names and values are the
            tool instances.
        """

        return len(self._tools)

    def is_empty(self) -> bool:
        """
        Checks if the registry is empty.
        
        Returns:
            True if the registry is empty, False otherwise.
        """
        return len(self._tools) == 0

    def get_tool_names(self) -> List[str]:
        """
        Returns a list of all tool names in the registry.
        
        Returns:
            A list of tool names.
        """
        return list(self._tools.keys())

    def get_tool_descriptions(self) -> Dict[str, str]:
        """
        Returns a dictionary mapping tool names to their descriptions.
        
        Returns:
            A dictionary where keys are tool names and values are descriptions.
        """
        return {name: tool.description for name, tool in self._tools.items()}

    def get_tools_by_type(self, tool_type: Type[AbstractTool]) -> List[AbstractTool]:
        """
        Returns all tools of a specific type.
        
        Args:
            tool_type: The type of tools to return.
            
        Returns:
            A list of tools of the specified type.
        """
        return [tool for tool in self._tools.values() if isinstance(tool, tool_type)]

    def __len__(self) -> int:
        """Returns the number of tools in the registry."""
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """Checks if a tool with the given name exists in the registry."""
        return name in self._tools

    def __iter__(self):
        """Iterates over the tool names in the registry."""
        return iter(self._tools.keys())

    def __repr__(self) -> str:
        """Returns a string representation of the registry."""
        return f"ToolRegistry({len(self._tools)} tools: {list(self._tools.keys())})"