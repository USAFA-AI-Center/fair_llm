# action/tools/registry.py
"""
This module provides a concrete implementation of the AbstractToolRegistry.
"""

import logging
from typing import Dict, Iterable, Tuple

from fairlib.core.errors import ConfigurationError, ToolGroupNotFoundError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    AbstractToolRegistry,
    SideEffect,
    validate_network_egress_declaration,
)
from fairlib.core.message import FINAL_ANSWER_TOOL

logger = logging.getLogger(__name__)


class ToolRegistry(AbstractToolRegistry):
    """A concrete tool registry holding tools by name, with named groups.

    Tools are stored once, keyed by name (the planner's dispatch key, which
    must be unique). Type-safe lookup - get, try_get, get_by_name - comes from
    AbstractToolRegistry. A group is a named tag over the registered tools: a
    tool may belong to several groups, and get_group returns a registry view of
    just that group's tools.
    """

    def __init__(self) -> None:
        """Initialize an empty registry with no tools and no groups."""
        self._tools: Dict[str, AbstractTool] = {}
        self._groups: Dict[str, Tuple[str, ...]] = {}

    def register_tool(self, tool: AbstractTool) -> None:
        """
        Adds a tool instance to the registry, making it available for use.

        The tool is stored using its name attribute as the key. A name is the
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
        if tool.name.strip().lower() == FINAL_ANSWER_TOOL:
            raise ConfigurationError(
                f"Tool name {tool.name!r} is reserved; it shadows the planner "
                f"final-answer sentinel {FINAL_ANSWER_TOOL!r}."
            )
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
        """
        Returns a name-to-tool mapping of every tool in the registry.

        The returned dict is a snapshot: mutating it does not change the
        registry, so the unique-name guard in register_tool stays the only
        way tools enter. The type-safe getters built on this method read a
        consistent view.

        Returns:
            A new dictionary where keys are tool names and values are the
            tool instances.
        """
        return dict(self._tools)

    def register_group(self, name: str, tools: Iterable[AbstractTool]) -> None:
        """Register a named group of related tools.

        Each tool is registered if it is not already present; passing a tool
        that is already registered (the same instance) just tags it into the
        group, so a tool may belong to more than one group. A tool listed more
        than once in the same call is tagged once. The group name itself must be
        unique, and a group must have at least one member.

        The whole group is validated before anything is mutated: if any member
        is invalid the registry is left untouched and the group is not recorded,
        so a failed call never leaves some of the group's tools registered.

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
        """Return a registry view of the tools in a named group.

        The view is a ToolRegistry holding the same tool instances, so the
        type-safe getters work on it (e.g. group.get(SomeTool)) and it can be
        handed to an agent as its toolset.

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
