# fairlib/modules/action/tools/composite_registry.py
"""
A registry that combines several tool registries, so local and MCP tools can
be used together.
"""

from typing import Dict, List, Optional

from fairlib.core.errors import ConfigurationError, ToolNotFoundError
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class CompositeToolRegistry(AbstractToolRegistry):
    """
    Combines multiple tool registries behind the AbstractToolRegistry
    interface, so the executor sees one registry. Tools are looked up in
    order across the registries; an earlier registry wins a duplicate name.

    Usage:
        composite = CompositeToolRegistry([local_registry, mcp_registry])
        executor = ToolExecutor(composite, BasicSecurityManager())
    """

    def __init__(self, registries: Optional[List[AbstractToolRegistry]] = None):
        """
        Args:
            registries: Registries to combine, highest priority first.
        """
        self._registries: List[AbstractToolRegistry] = registries or []

    def add_registry(self, registry: AbstractToolRegistry) -> None:
        """Append a registry at the lowest priority."""
        self._registries.append(registry)

    def insert_registry(self, index: int, registry: AbstractToolRegistry) -> None:
        """Insert a registry at index, where 0 is the highest priority."""
        self._registries.insert(index, registry)

    def remove_registry(self, registry: AbstractToolRegistry) -> None:
        """Remove a registry from the composite."""
        self._registries.remove(registry)

    def _register_tool(self, tool: AbstractTool) -> None:
        """
        Register a tool into the first registry, so the composite stands in
        for a single registry.

        Raises:
            ConfigurationError: If no registries are configured.
        """
        if not self._registries:
            raise ConfigurationError(
                "No registries configured. Add at least one registry first."
            )
        self._registries[0].register_tool(tool)

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """Every tool across the registries by name; an earlier registry wins a duplicate."""
        all_tools: Dict[str, AbstractTool] = {}

        # Merge in reverse so the first registry's entry wins.
        for registry in reversed(self._registries):
            all_tools.update(registry.get_all_tools())

        return all_tools

    def get_by_name(self, name: str) -> AbstractTool:
        """Return the tool registered under name, searched in priority order.

        Stops at the first registry that holds the name rather than merging
        every catalog first.

        Raises:
            ToolNotFoundError: no registry holds a tool under name.
        """
        for registry in self._registries:
            tool = registry.get_all_tools().get(name)
            if tool is not None:
                return tool
        raise ToolNotFoundError(f"No tool is registered under the name '{name}'.")

    def get_tools_from_registry(self, index: int) -> Dict[str, AbstractTool]:
        """The tools of the registry at index, by name.

        Raises:
            IndexError: If index is out of range.
        """
        return self._registries[index].get_all_tools()

    @property
    def registry_count(self) -> int:
        """The number of registries in the composite."""
        return len(self._registries)

    @property
    def tool_count(self) -> int:
        """The number of unique tool names across the registries."""
        return len(self.get_all_tools())

    def __len__(self) -> int:
        """The number of unique tool names."""
        return self.tool_count
