# action/tools/registry.py
"""
The concrete in-process tool registry.
"""

from typing import Dict, Iterable, Tuple

from fairlib.core.errors import ConfigurationError, ToolGroupNotFoundError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    AbstractToolRegistry,
    SideEffect,
    validate_network_egress_declaration,
)
from fairlib.core.log import get_logger

logger = get_logger(__name__)


class ToolRegistry(AbstractToolRegistry):
    """A tool registry keyed by tool name, with named groups.

    Names must be unique because the planner dispatches on them. A group is a
    named tag over registered tools; a tool may belong to several, and
    get_group returns a registry view of one group's tools.
    """

    def __init__(self) -> None:
        """Start with no tools and no groups."""
        self._tools: Dict[str, AbstractTool] = {}
        self._groups: Dict[str, Tuple[str, ...]] = {}

    def register_tool(self, tool: AbstractTool) -> None:
        """
        Add a tool under its name, validating its egress and side-effect declarations.

        A second tool under an existing name would shadow the first and make
        dispatch ambiguous, so it is a ConfigurationError.

        Args:
            tool: The tool to register.

        Raises:
            ConfigurationError: if the tool has no name, a tool is already
                registered under that name, or a declaration is malformed.
        """
        if not tool.name:
            raise ConfigurationError("Tool must have a name attribute.")
        if tool.name in self._tools:
            raise ConfigurationError(
                f"A tool named '{tool.name}' is already registered; tool names must be "
                f"unique so the planner can dispatch by name without ambiguity."
            )
        validate_network_egress_declaration(
            getattr(tool, "network_egress", None), tool_name=tool.name
        )
        side_effect = getattr(tool, "side_effect", None)
        if side_effect is not None and not isinstance(side_effect, SideEffect):
            raise ConfigurationError(
                f"Tool '{tool.name}' side_effect must be a SideEffect member; "
                f"got {side_effect!r}."
            )
        logger.debug(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """A snapshot of every tool by name; mutating it does not change the registry."""
        return dict(self._tools)

    def register_group(self, name: str, tools: Iterable[AbstractTool]) -> None:
        """Register a named group of related tools.

        A tool not yet present is registered; an already-registered instance is
        only tagged into the group, so a tool may belong to several groups. The
        whole group is validated before anything is mutated, so a failed call
        leaves the registry untouched.

        Args:
            name: The group's name.
            tools: The tools that make up the group.

        Raises:
            ConfigurationError: if the group name is already taken, the group is
                empty, a member collides by name with a different
                already-registered tool, or the call lists two different tools
                under one name.
        """
        if name in self._groups:
            raise ConfigurationError(
                f"A tool group named '{name}' is already registered."
            )
        members: list[str] = []
        to_register: list[AbstractTool] = []
        seen: Dict[str, AbstractTool] = {}
        for tool in tools:
            existing = self._tools.get(tool.name)
            if existing is not None and existing is not tool:
                raise ConfigurationError(
                    f"Group '{name}' includes a tool named '{tool.name}', but a "
                    f"different tool is already registered under that name."
                )
            batch = seen.get(tool.name)
            if batch is not None and batch is not tool:
                raise ConfigurationError(
                    f"Group '{name}' lists two different tools under the name "
                    f"'{tool.name}'."
                )
            if batch is not None:
                continue
            seen[tool.name] = tool
            members.append(tool.name)
            if existing is None:
                to_register.append(tool)
        if not members:
            raise ConfigurationError(
                f"Tool group '{name}' must contain at least one tool."
            )
        for tool in to_register:
            self.register_tool(tool)
        self._groups[name] = tuple(members)

    def get_group(self, name: str) -> "ToolRegistry":
        """Return a new ToolRegistry holding the same instances as the named group.

        Args:
            name: The group's name.

        Returns:
            A new ToolRegistry containing only the group's tools.

        Raises:
            ToolGroupNotFoundError: no group is registered under name.
        """
        if name not in self._groups:
            raise ToolGroupNotFoundError(
                f"No tool group is registered under the name '{name}'."
            )
        view = ToolRegistry()
        for tool_name in self._groups[name]:
            view.register_tool(self._tools[tool_name])
        return view
