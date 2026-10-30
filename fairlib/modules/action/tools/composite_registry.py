# <NOT_REVIEWED>
# fairlib/modules/action/tools/composite_registry.py
"""
A registry that combines several tool registries, so local and MCP tools can
be used together.
"""

from typing import Dict, List, Optional, Sequence

from fairlib.core.errors import ConfigurationError, ToolNotFoundError
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.limits import exact_isinstance, type_name


def _require_registry(registry: object) -> AbstractToolRegistry:
    """registry itself when it is an AbstractToolRegistry.

    Raises:
        ConfigurationError: If registry is not an AbstractToolRegistry.
    """
    if not exact_isinstance(registry, AbstractToolRegistry):
        raise ConfigurationError(
            "CompositeToolRegistry combines AbstractToolRegistry instances, not a "
            f"{type_name(registry)}."
        )
    return registry


class CompositeToolRegistry(AbstractToolRegistry):
    """
    Combines multiple tool registries behind the AbstractToolRegistry
    interface, so the executor sees one registry. Tools are looked up in
    order across the registries; an earlier registry wins a duplicate name.

    Usage:
        composite = CompositeToolRegistry([local_registry, mcp_registry])
        executor = ToolExecutor(composite)
    """

    def __init__(self, registries: Optional[Sequence[AbstractToolRegistry]] = None):
        """
        Args:
            registries: A list or tuple of registries to combine, highest
                priority first. The composite keeps its own copy, so adding
                or removing a registry never changes the caller's list.

        Raises:
            ConfigurationError: If registries is not a list or tuple, or a
                member is not an AbstractToolRegistry.
        """
        if registries is None:
            registries = []
        if not exact_isinstance(registries, (list, tuple)):
            hint = (
                ": pass [registry]"
                if exact_isinstance(registries, AbstractToolRegistry)
                else ""
            )
            raise ConfigurationError(
                "CompositeToolRegistry takes a list of registries, not a "
                f"{type_name(registries)}{hint}."
            )
        self._registries: List[AbstractToolRegistry] = [
            _require_registry(registry) for registry in registries
        ]

    def add_registry(self, registry: AbstractToolRegistry) -> None:
        """Append a registry at the lowest priority.

        Raises:
            ConfigurationError: If registry is not an AbstractToolRegistry.
        """
        self._registries.append(_require_registry(registry))

    def insert_registry(self, index: int, registry: AbstractToolRegistry) -> None:
        """Insert a registry at index, where 0 is the highest priority.

        Raises:
            ConfigurationError: If registry is not an AbstractToolRegistry.
        """
        self._registries.insert(index, _require_registry(registry))

    def remove_registry(self, registry: AbstractToolRegistry) -> None:
        """Remove a registry from the composite.

        Raises:
            ConfigurationError: If the composite does not hold registry.
        """
        for position, held in enumerate(self._registries):
            if held is registry:
                del self._registries[position]
                return
        raise ConfigurationError(
            f"CompositeToolRegistry holds no such registry: the "
            f"{type_name(registry)} given to remove_registry is not one of its "
            "registries."
        )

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
