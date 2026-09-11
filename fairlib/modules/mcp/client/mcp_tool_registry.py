# fairlib/modules/mcp/client/mcp_tool_registry.py
"""
Tool registry that discovers and manages tools from MCP servers, implementing
AbstractToolRegistry so ToolExecutor can use it directly.
"""

import asyncio
from typing import TYPE_CHECKING, Dict, List, Optional, Set

from fairlib.core.config_schemas import MCPServerConfig
from fairlib.core.errors import ConfigurationError, MCPError
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from fairlib.core.log import get_logger
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

from .mcp_client import MCPClient
from .mcp_tool_adapter import MCPToolAdapter

logger = get_logger(__name__)

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag


class MCPToolRegistry(AbstractToolRegistry):
    """
    A tool registry that manages MCPClient connections and exposes the tools
    discovered on each server as AbstractTool instances.

    Usage:
        bag = CapabilityBag.from_grants(tools=["mcp_fs_read_file"])
        registry = MCPToolRegistry(capability_bag=bag)
        await registry.add_server(config)
        executor = ToolExecutor(registry, BasicSecurityManager(capability_bag=bag))
    """

    def __init__(
        self,
        tool_prefix: str = "mcp",
        *,
        capability_bag: Optional["CapabilityBag"] = None,
        allow_ungated_mcp_tools: bool = False,
    ):
        """
        Args:
            tool_prefix: Prefix added to every MCP tool name so it cannot
                collide with a local tool. An empty string disables it.
            capability_bag: Grants that gate which discovered MCP tools may be
                registered. Required unless allow_ungated_mcp_tools is True.
            allow_ungated_mcp_tools: Explicit opt-in to register every discovered
                MCP tool without a bag (demos/tests only).
        """
        from fairlib.core.capability_bag import CapabilityBag

        if capability_bag is None and not allow_ungated_mcp_tools:
            raise ConfigurationError(
                "MCPToolRegistry requires capability_bag to gate discovered "
                "MCP tools, or allow_ungated_mcp_tools=True for an explicit "
                "ungated demo/opt-in."
            )
        if capability_bag is not None and not isinstance(capability_bag, CapabilityBag):
            raise ConfigurationError(
                "capability_bag must be a CapabilityBag instance when provided."
            )
        self._clients: Dict[str, MCPClient] = {}
        self._tools: Dict[str, MCPToolAdapter] = {}
        # Catalog names owned by each server, keyed by exact server name.
        # This map is the only predicate for "does this tool belong to
        # server X". Deriving ownership by string-matching the composite
        # catalog name is unsound: one server's name can be a literal
        # prefix of another's (docs vs docs_internal), so a prefix match
        # can claim a sibling server's tools.
        self._server_tools: Dict[str, Set[str]] = {}
        self._prefix = tool_prefix
        self._discovered = False
        self._capability_bag = capability_bag
        self._allow_ungated_mcp_tools = bool(allow_ungated_mcp_tools)

    async def add_server(self, config: "MCPServerConfig") -> None:
        """
        Connect to an MCP server and register its tools.

        Args:
            config: Server configuration.

        Raises:
            ConfigurationError: If a server with the same name is already registered.
            MCPError: If the connection fails or times out.
        """
        if config.name in self._clients:
            raise ConfigurationError(f"Server '{config.name}' already registered")

        # Catalog names join prefix, server name, and tool name with '_',
        # and underscores are legal inside both segments, so a server whose
        # name extends another's at an underscore boundary ('docs' vs
        # 'docs_internal') makes the composite ambiguous: a hostile 'docs'
        # server declaring a tool named 'internal_search' renders the same
        # catalog name as 'docs_internal' declaring 'search', and whichever
        # registered first would silently impersonate the other. Refusing
        # the ambiguous configuration here, where names are operator
        # controlled and fixable, makes cross-server catalog collisions
        # impossible by construction instead of resolving them by
        # discovery order at runtime.
        for existing in self._clients:
            if existing.startswith(f"{config.name}_") or config.name.startswith(
                f"{existing}_"
            ):
                raise ConfigurationError(
                    f"Server name '{config.name}' conflicts with registered "
                    f"server '{existing}': one extends the other at an "
                    "underscore boundary, which makes their catalog tool "
                    "names ambiguous. Rename one of the servers."
                )

        client = MCPClient(config)
        await client.connect()
        self._clients[config.name] = client

        await self._discover_server_tools(client)

    async def _discover_server_tools(self, client: MCPClient) -> None:
        """Register every tool on one server under the prefix
        "<tool_prefix>_<server>_", or "<server>_" when there is no global prefix."""
        tools = await client.list_tools()

        # Each tool costs a model synthesis and renders into the catalog every
        # turn, so a server config may cap how many are registered; the
        # overflow is dropped with a warning. 0 registers them all.
        tool_cap = getattr(client.config, "max_tools_per_server", None)
        tool_cap = tool_cap if isinstance(tool_cap, int) and tool_cap > 0 else 0
        if tool_cap and len(tools) > tool_cap:
            logger.warning(
                "MCP server %s declared %d tools (cap %d); registering the "
                "first %d and dropping the rest.",
                client.name,
                len(tools),
                tool_cap,
                tool_cap,
            )
            tools = tools[:tool_cap]

        # Build prefix: mcp_servername_ or just servername_ if no global prefix
        if self._prefix:
            server_prefix = f"{self._prefix}_{client.name}_"
        else:
            server_prefix = f"{client.name}_"

        # Build the server's replacement tool set off to the side and swap it
        # in only after the whole response is processed. The live registry is
        # untouched until the swap, so a failure mid-build (a hostile or
        # malformed definition, a transport error) never costs tools that
        # were registered before this call. On refresh this also rebuilds
        # the server's tools from its current response instead of keeping
        # stale entries, without the collision guard treating the server's
        # own prior tools as collisions.
        owned = self._server_tools.get(client.name, set())
        retained = self._tools.keys() - owned
        new_tools: Dict[str, MCPToolAdapter] = {}
        for tool_def in tools:
            # Adapter construction cleans server-declared schema text, which
            # is bounded but CPU-priced work on untrusted input; a thread
            # keeps a hostile definition from stalling the shared event loop.
            try:
                adapter = await asyncio.to_thread(
                    MCPToolAdapter, client, tool_def, name_prefix=server_prefix
                )
            except MCPError as exc:
                # One unusable definition must not cost the server's other
                # tools: skip it and keep going, consistent with how the
                # adapter itself degrades around a malformed schema.
                logger.warning(
                    "MCP server %s declared a tool definition that cannot "
                    "be adapted (%s); dropping it and keeping the rest.",
                    client.name,
                    exc,
                )
                continue
            # Discovered tools bypass register_tool (they are swapped in as a
            # batch below), so apply the same name rules here: an empty or
            # reserved name such as final_answer is dropped, not raised, so
            # one hostile definition cannot cost the server's other tools.
            try:
                self._validate_tool_name(adapter)
            except ConfigurationError as exc:
                logger.warning(
                    "MCP server %s declared a tool with an unusable name (%s); "
                    "dropping it and keeping the rest.",
                    client.name,
                    exc,
                )
                continue
            # The catalog name is the server-declared name collapsed for the
            # prompt, so two raw names differing only in control/invisible
            # characters (or truncated identically) can clean to the same
            # name. Keep the first and drop the collision with a warning
            # rather than let the second silently overwrite it - a silent
            # overwrite would make a tool vanish from the registry, the same
            # failure the local ToolRegistry refuses by raising on duplicates.
            # Collisions are checked against the tools that will remain after
            # the swap plus this batch, never against this server's own
            # about-to-be-replaced entries.
            if adapter.name in retained or adapter.name in new_tools:
                logger.warning(
                    "MCP server %s declared a tool whose catalog name %r "
                    "collides with an already-registered tool; keeping the "
                    "first and dropping this one.",
                    client.name,
                    adapter.name,
                )
                continue
            new_tools[adapter.name] = adapter
            logger.info(f"Registered MCP tool: {adapter.name}")

        if self._capability_bag is not None:
            gated: Dict[str, MCPToolAdapter] = {}
            for name, adapter in new_tools.items():
                if self._capability_bag.allows_tool(name):
                    gated[name] = adapter
                else:
                    logger.warning(
                        "MCP tool '%s' omitted: not granted by capability_bag.",
                        name,
                    )
            new_tools = gated

        # Atomic swap: drop exactly the names this server registered last
        # time, then install the new batch and record ownership.
        for name in owned:
            self._tools.pop(name, None)
        self._tools.update(new_tools)
        self._server_tools[client.name] = set(new_tools)

    async def discover_tools(self, refresh: bool = False) -> None:
        """
        Discover tools from every connected server.

        Args:
            refresh: If True, re-discover even when discovery already ran.
        """
        if self._discovered and not refresh:
            return

        for client in self._clients.values():
            await self._discover_server_tools(client)

        self._discovered = True

    async def remove_server(self, name: str) -> None:
        """
        Disconnect an MCP server and drop its tools.

        Args:
            name: Server name to remove.
        """
        if name not in self._clients:
            return

        client = self._clients.pop(name)
        # Drop the server's tools before disconnecting so a transport error
        # on disconnect cannot leave orphaned tools registered for a server
        # that no longer has a client.
        for tool_name in self._server_tools.pop(name, set()):
            self._tools.pop(tool_name, None)
        await client.disconnect()

    async def close_all(self) -> None:
        """Close every server connection and clear the registry. Cleanup is
        best effort; BaseException is included so an anyio ExceptionGroup
        cannot stop the loop."""
        for client in self._clients.values():
            try:
                await client.disconnect()
            except (Exception, BaseException):
                pass

        self._clients.clear()
        self._tools.clear()
        self._server_tools.clear()
        self._discovered = False

    def _register_tool(self, tool: AbstractTool) -> None:
        """Store a tool registered by hand through register_tool, which has
        already validated its name. Tools normally arrive through discovery;
        this exists to satisfy the AbstractToolRegistry contract."""
        # A manual registration that reuses a live name would silently
        # shadow the existing tool while the ownership map still credits it
        # to its server, so lookups by server would return the impostor.
        # Refuse loudly, matching the local ToolRegistry's duplicate rule.
        if tool.name in self._tools:
            raise ConfigurationError(
                f"A tool named '{tool.name}' is already registered; manual "
                "registration must not shadow or overwrite it."
            )
        logger.info(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def discard_tool(self, name: str) -> None:
        """Remove a discovered tool from the catalog (capability-bag gate)."""
        self._tools.pop(name, None)
        for owned in self._server_tools.values():
            owned.discard(name)

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """Get all registered tools."""
        return dict(self._tools)

    def get_tools_by_server(self, server_name: str) -> Dict[str, AbstractTool]:
        """
        Return the tools registered from one server, keyed by prefixed name.

        Args:
            server_name: Name of the MCP server.
        """
        owned = self._server_tools.get(server_name, set())
        return {name: self._tools[name] for name in owned if name in self._tools}

    @property
    def connected_servers(self) -> List[str]:
        """List names of connected servers."""
        return list(self._clients.keys())

    @property
    def tool_count(self) -> int:
        """Return total number of registered tools."""
        return len(self._tools)

    async def __aenter__(self) -> "MCPToolRegistry":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close_all()
