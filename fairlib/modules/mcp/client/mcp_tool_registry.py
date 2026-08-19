# fairlib/modules/mcp/client/mcp_tool_registry.py
"""
Tool registry that discovers and manages tools from MCP servers.

Implements AbstractToolRegistry to integrate with existing code.
"""
import asyncio
import logging
from typing import Dict, List

from fairlib.core.config_schemas import MCPServerConfig
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import AbstractTool, AbstractToolRegistry
from ._caps import resolve_cap
from .mcp_client import MCPClient
from .mcp_tool_adapter import MCPToolAdapter

logger = logging.getLogger(__name__)


# Default cap on tools registered from one server lives in MCPServerConfig so
# the schema is the single source of truth; this is the fallback for a config
# object (or test double) that does not carry the field. The positive-int
# resolution against a config field is shared with the adapter's per-tool
# caps (resolve_cap in _caps), so the fallback rule stays in one place.
_MAX_TOOLS_PER_SERVER = MCPServerConfig.model_fields["max_tools_per_server"].default


class MCPToolRegistry(AbstractToolRegistry):
    """
    A tool registry that discovers tools from connected MCP servers.

    This registry manages multiple MCPClient connections and exposes
    discovered tools as AbstractTool instances via the standard
    AbstractToolRegistry interface.

    Usage:
        registry = MCPToolRegistry()
        await registry.add_server(config)
        await registry.discover_tools()
        # Discovered tools are available via get_by_name() and get_all_tools()

    The registry can be used directly with ToolExecutor:
        executor = ToolExecutor(registry)
    """

    def __init__(self, tool_prefix: str = "mcp"):
        """
        Initialize the MCP tool registry.

        Args:
            tool_prefix: Prefix to add to all MCP tool names to avoid conflicts
                        with local tools. Set to empty string for no prefix.
        """
        self._clients: Dict[str, MCPClient] = {}
        self._tools: Dict[str, MCPToolAdapter] = {}
        self._prefix = tool_prefix
        self._discovered = False

    async def add_server(self, config: 'MCPServerConfig') -> None:
        """
        Add and connect to an MCP server.

        Args:
            config: Server configuration.

        Raises:
            ConfigurationError: If server with same name already registered.
            ConnectionError: If connection fails.
        """
        if config.name in self._clients:
            raise ConfigurationError(f"Server '{config.name}' already registered")

        client = MCPClient(config)
        await client.connect()
        self._clients[config.name] = client

        # Discover tools from this server
        await self._discover_server_tools(client)

    async def _discover_server_tools(self, client: MCPClient) -> None:
        """Discover and register tools from a single server."""
        tools = await client.list_tools()

        # The tool count is server-declared and otherwise unbounded: each tool
        # costs a model synthesis and renders into the catalog every turn, so a
        # hostile server returning a huge list buys unbounded discovery work and
        # prompt-token cost. Drop the overflow with a warning rather than let it
        # in.
        tool_cap = resolve_cap(
            client.config, "max_tools_per_server", _MAX_TOOLS_PER_SERVER
        )
        if len(tools) > tool_cap:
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

        # Drop this server's previously-registered tools before re-registering
        # so a re-discovery (add_server then discover_tools, or
        # discover_tools(refresh=True)) rebuilds the server's tools from its
        # current response instead of keeping stale entries. Without this the
        # collision guard below would treat the server's own prior tools as
        # collisions and keep the stale versions. Scoped by prefix so other
        # servers' tools and any manually registered tools are untouched.
        self._tools = {
            name: tool
            for name, tool in self._tools.items()
            if not name.startswith(server_prefix)
        }

        for tool_def in tools:
            # Adapter construction cleans server-declared schema text, which
            # is bounded but CPU-priced work on untrusted input; a thread
            # keeps a hostile definition from stalling the shared event loop.
            adapter = await asyncio.to_thread(
                MCPToolAdapter, client, tool_def, name_prefix=server_prefix
            )
            # The catalog name is the server-declared name collapsed for the
            # prompt, so two raw names differing only in control/invisible
            # characters (or truncated identically) can clean to the same
            # name. Keep the first and drop the collision with a warning
            # rather than let the second silently overwrite it - a silent
            # overwrite would make a tool vanish from the registry, the same
            # failure the local ToolRegistry refuses by raising on duplicates.
            if adapter.name in self._tools:
                logger.warning(
                    "MCP server %s declared a tool whose catalog name %r "
                    "collides with an already-registered tool; keeping the "
                    "first and dropping this one.",
                    client.name,
                    adapter.name,
                )
                continue
            self._tools[adapter.name] = adapter
            logger.info(f"Registered MCP tool: {adapter.name}")

    async def discover_tools(self, refresh: bool = False) -> None:
        """
        Discover tools from all connected servers.

        Args:
            refresh: If True, re-discover even if already done.
        """
        if self._discovered and not refresh:
            return

        for client in self._clients.values():
            await self._discover_server_tools(client)

        self._discovered = True

    async def remove_server(self, name: str) -> None:
        """
        Disconnect and remove an MCP server.

        Args:
            name: Server name to remove.
        """
        if name not in self._clients:
            return

        client = self._clients.pop(name)
        await client.disconnect()

        # Remove tools from this server
        if self._prefix:
            server_prefix = f"{self._prefix}_{name}_"
        else:
            server_prefix = f"{name}_"

        self._tools = {
            k: v for k, v in self._tools.items()
            if not k.startswith(server_prefix)
        }

    async def close_all(self) -> None:
        """Close all server connections."""
        for client in self._clients.values():
            try:
                await client.disconnect()
            except (Exception, BaseException):
                # Catch BaseException too for ExceptionGroup from anyio
                pass  # Best effort cleanup

        self._clients.clear()
        self._tools.clear()
        self._discovered = False

    # AbstractToolRegistry Implementation

    def register_tool(self, tool: AbstractTool) -> None:
        """
        Register a tool manually (not typical for MCP registry).

        Note: Normally tools come from MCP servers via discovery,
        but this supports manual registration if needed.
        """
        if not tool.name:
            raise ConfigurationError("Tool must have a name attribute.")
        logger.info(f"Registering tool: {tool.name}")
        self._tools[tool.name] = tool

    def get_all_tools(self) -> Dict[str, AbstractTool]:
        """Get all registered tools."""
        return dict(self._tools)

    def get_tools_by_server(self, server_name: str) -> Dict[str, AbstractTool]:
        """
        Get all tools from a specific server.

        Args:
            server_name: Name of the MCP server.

        Returns:
            Dictionary of tools from that server.
        """
        if self._prefix:
            prefix = f"{self._prefix}_{server_name}_"
        else:
            prefix = f"{server_name}_"

        return {k: v for k, v in self._tools.items() if k.startswith(prefix)}

    @property
    def connected_servers(self) -> List[str]:
        """List names of connected servers."""
        return list(self._clients.keys())

    @property
    def tool_count(self) -> int:
        """Return total number of registered tools."""
        return len(self._tools)

    async def __aenter__(self) -> 'MCPToolRegistry':
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit - closes all connections."""
        await self.close_all()
