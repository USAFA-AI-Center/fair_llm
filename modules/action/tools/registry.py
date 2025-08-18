# action/tools/registry.py

import logging
from typing import Dict, Optional, List, Set
from core.interfaces.tools import AbstractTool, AbstractToolRegistry

"""
This module provides a concrete implementation of the AbstractToolRegistry.
"""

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
        logger.debug("ToolRegistry initialized")
    
    def register_tool(self, tool: AbstractTool) -> None:
        """
        Adds a tool instance to the registry, making it available for use.

        The tool is stored using its `name` attribute as the key.

        Args:
            tool: An instance of a class that inherits from AbstractTool.
            
        Raises:
            ValueError: If the tool doesn't have a name attribute or if the name is empty.
            TypeError: If the tool is not an instance of AbstractTool.
        """
        # Validate tool type
        if not isinstance(tool, AbstractTool):
            raise TypeError(f"Tool must be an instance of AbstractTool, got {type(tool).__name__}")
        
        # Validate tool name
        if not hasattr(tool, 'name'):
            raise ValueError("Tool must have a 'name' attribute.")
        
        if not tool.name:
            raise ValueError("Tool must have a non-empty name attribute.")
        
        # Check if tool already exists
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already exists in registry. Overwriting.")
        
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
    
    def register_tools(self, tools: List[AbstractTool]) -> None:
        """
        Registers multiple tools at once.
        
        Args:
            tools: A list of AbstractTool instances to register.
            
        Raises:
            ValueError: If any tool in the list is invalid.
        """
        for tool in tools:
            self.register_tool(tool)
        logger.info(f"Registered {len(tools)} tools")
    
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
        
        tool = self._tools.get(name)
        if tool is None:
            logger.debug(f"Tool '{name}' not found in registry")
        else:
            logger.debug(f"Retrieved tool: {name}")
        return tool
    
    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """
        Returns a copy of the dictionary of all tools currently in the registry.

        Returns:
            A dictionary where keys are tool names and values are the
            tool instances.
        """
        return self._tools.copy()
    
    def get_tool_names(self) -> List[str]:
        """
        Returns a list of all registered tool names.
        
        Returns:
            A list of tool names.
        """
        return list(self._tools.keys())
    
    def has_tool(self, name: str) -> bool:
        """
        Checks if a tool with the given name exists in the registry.
        
        Args:
            name: The name of the tool to check for.
            
        Returns:
            True if the tool exists, False otherwise.
        """
        return name in self._tools
    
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
    
    def clear(self) -> None:
        """
        Removes all tools from the registry.
        """
        tool_count = len(self._tools)
        self._tools.clear()
        logger.info(f"Cleared registry, removed {tool_count} tools")
    
    def count(self) -> int:
        """
        Returns the number of tools in the registry.
        
        Returns:
            The number of registered tools.
        """
        return len(self._tools)
    
    def is_empty(self) -> bool:
        """
        Checks if the registry is empty.
        
        Returns:
            True if no tools are registered, False otherwise.
        """
        return len(self._tools) == 0
    
    def get_tools_by_type(self, tool_type: type) -> Dict[str, AbstractTool]:
        """
        Returns all tools that are instances of the specified type.
        
        Args:
            tool_type: The type to filter tools by.
            
        Returns:
            A dictionary of tools that are instances of the specified type.
        """
        return {
            name: tool for name, tool in self._tools.items()
            if isinstance(tool, tool_type)
        }
    
    def get_tool_descriptions(self) -> Dict[str, str]:
        """
        Returns a dictionary mapping tool names to their descriptions.
        
        Returns:
            A dictionary where keys are tool names and values are descriptions.
        """
        return {
            name: tool.description for name, tool in self._tools.items()
            if hasattr(tool, 'description')
        }
    
    def __len__(self) -> int:
        """Returns the number of tools in the registry."""
        return len(self._tools)
    
    def __contains__(self, name: str) -> bool:
        """Checks if a tool with the given name exists in the registry."""
        return name in self._tools
    
    def __iter__(self):
        """Iterates over tool names in the registry."""
        return iter(self._tools.keys())
    
    def __repr__(self) -> str:
        """Returns a string representation of the registry."""
        tool_names = list(self._tools.keys())
        return f"ToolRegistry(tools={tool_names}, count={len(tool_names)})"

