# fairlib/modules/mcp/client/mcp_tool_source.py
"""
The tools of MCP servers, as a ToolSource that feeds a registry.
"""

import asyncio
from typing import Dict, List, Sequence

from fairlib.core.config_schemas import MCPServerConfig
from fairlib.core.errors import ConfigurationError, MCPError
from fairlib.core.interfaces.tool_source import ToolSource
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.core.loop_lock import LoopLock
from fairlib.core.tool_declarations import (
    validate_tool_input_schema,
    validate_tool_name,
)
from fairlib.core.types import ToolSourceContext

from .mcp_client import MCPClient
from .mcp_tool_adapter import MCPToolAdapter

logger = get_logger(__name__)


class MCPToolSource(ToolSource):
    """
    Connects to MCP servers and offers each tool they declare as an AbstractTool.

    To use it, add it to a registry and build an executor on that registry.

        registry.add_source(MCPToolSource([config]))
        executor = ToolExecutor(registry)

    Each run connects to the configured servers and closes them at its end.
    To keep the connections across runs, or to read the tools before one, hold
    the source with async with: the servers stay connected until it exits, as
    a stdio server whose state must outlive a run needs. A server's tools are
    listed when it connects and by discover_tools, and every step reads that
    list, so a step asks no server anything.
    """

    def __init__(
        self, servers: Sequence[MCPServerConfig] = (), *, tool_prefix: str = "mcp"
    ):
        """
        Args:
            servers: The servers to connect to, in catalog order.
            tool_prefix: Prefix added to every MCP tool name so it cannot
                collide with a local tool. An empty string disables it. It
                also makes the source's id, so two sources in one registry
                take different prefixes.

        Raises:
            ConfigurationError: If two servers share a name, or one name
                extends another at an underscore boundary.
        """
        self.id = f"mcp:{tool_prefix}"
        self._prefix = tool_prefix
        self._configs: Dict[str, MCPServerConfig] = {}
        self._clients: Dict[str, MCPClient] = {}
        # The tools of each connected server, keyed by exact server name. This
        # map is the only predicate for "does this tool belong to server X".
        # Deriving ownership by string-matching the catalog name is unsound:
        # one server's name can be a literal prefix of another's (docs vs
        # docs_internal), so a prefix match can claim a sibling server's tools.
        self._server_tools: Dict[str, Dict[str, MCPToolAdapter]] = {}
        # A source can outlive an event loop, so its lock is one per loop.
        self._discovery_lock = LoopLock()
        self._holds = 0
        for config in servers:
            self._refuse_server_name(config.name)
            self._configs[config.name] = config

    def _refuse_server_name(self, name: str) -> None:
        """Refuse a server name that is taken or would make catalog names ambiguous.

        Catalog names join prefix, server name, and tool name with '_', and
        underscores are legal inside both segments, so a server whose name
        extends another's at an underscore boundary ('docs' vs 'docs_internal')
        makes the catalog ambiguous: a hostile 'docs' server declaring a tool
        named 'internal_search' renders the same catalog name as 'docs_internal'
        declaring 'search', and whichever registered first would silently
        impersonate the other. Refusing the ambiguous configuration here, where
        names are operator controlled and fixable, makes cross-server catalog
        collisions impossible by construction.

        Raises:
            ConfigurationError: Naming both servers.
        """
        if name in self._configs:
            raise ConfigurationError(f"Server '{name}' already registered")
        for existing in self._configs:
            if existing.startswith(f"{name}_") or name.startswith(f"{existing}_"):
                raise ConfigurationError(
                    f"Server name '{name}' conflicts with registered server "
                    f"'{existing}': one extends the other at an underscore "
                    "boundary, which makes their catalog tool names ambiguous. "
                    "Rename one of the servers."
                )

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        """The tools the connected servers declare, each server's in its own order."""
        return [tool for held in self._server_tools.values() for tool in held.values()]

    async def open(self, context: ToolSourceContext) -> None:
        """Connect every configured server that is not connected yet.

        Raises:
            MCPError: If a connection fails or times out; what connected is
                closed again unless the source is held.
        """
        try:
            await self._connect_configured()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Disconnect every server, unless the source is held with async with.

        Cleanup is best effort: a server that fails to disconnect is logged
        and the rest still close. A cancellation reaches the caller once they
        have. The configured servers stay, so the next open connects them again.
        """
        if self._holds:
            return
        clients = list(self._clients.values())
        self._clients.clear()
        self._server_tools.clear()
        interrupted: BaseException | None = None
        for client in clients:
            try:
                await client.disconnect()
            except (Exception, BaseExceptionGroup) as exc:
                logger.warning(
                    "MCP server %s did not disconnect cleanly: %s",
                    client.name,
                    exception_type_name(exc),
                )
            except BaseException as exc:
                if interrupted is None:
                    interrupted = exc
        if interrupted is not None:
            raise interrupted

    async def _connect_configured(self) -> None:
        for config in self._configs.values():
            if config.name not in self._clients:
                await self._connect(config)

    async def _connect(self, config: MCPServerConfig) -> None:
        client = MCPClient(config)
        await client.connect()
        self._configs[config.name] = config
        self._clients[config.name] = client
        await self._discover_server_tools(client)

    async def add_server(self, config: MCPServerConfig) -> None:
        """
        Add an MCP server and connect to it now, so a failure shows here.

        The connection is a check of the server, not one that lasts: an unheld
        source closes at the end of the next run, and each run after it connects
        again.

        Args:
            config: Server configuration.

        Raises:
            ConfigurationError: If the name is taken or conflicts (see the
                constructor).
            MCPError: If the connection fails or times out; no server is added.
        """
        self._refuse_server_name(config.name)
        await self._connect(config)

    async def _discover_server_tools(self, client: MCPClient) -> None:
        """Rebuild one server's tools under the prefix
        "<tool_prefix>_<server>_", or "<server>_" when there is no global prefix.

        Each call asks the server for its list, so a repeated discovery sees
        the server's current tools."""
        # One lock covers the list, the build and the swap, and remove_server
        # takes it too, so two discoveries running together cannot both read
        # the same owned set and leave the union of their answers held, past
        # the tool cap and outside what remove_server drops.
        async with self._discovery_lock:
            tools = await client.list_tools()
            # A server removed before this discovery took the lock gets no
            # tools swapped in for it, which would leave them orphaned.
            if self._clients.get(client.name) is not client:
                return

            # Each tool costs a model synthesis and renders into the catalog every
            # turn, so a server config may cap how many are offered; the
            # overflow is dropped with a warning. 0 offers them all.
            tool_cap = getattr(client.config, "max_tools_per_server", None)
            tool_cap = tool_cap if isinstance(tool_cap, int) and tool_cap > 0 else 0
            if tool_cap and len(tools) > tool_cap:
                logger.warning(
                    "MCP server %s declared %d tools (cap %d); offering the "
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
            # in only after the whole response is processed, so a failure mid-build
            # (a hostile or malformed definition, a transport error) never costs
            # tools held before this call. On a repeated discovery this rebuilds
            # the server's tools from its current response instead of keeping
            # stale entries, without the collision guard treating the server's
            # own prior tools as collisions.
            retained = {
                name
                for server, held in self._server_tools.items()
                if server != client.name
                for name in held
            }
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
                # A registry refuses a tool with an unusable name or schema, and
                # refuses the run with it, so the same rules apply here: an empty
                # or reserved name such as final_answer, or a synthesized schema
                # registration refuses, is dropped, not raised, so one hostile
                # definition cannot cost the server's other tools.
                try:
                    validate_tool_name(adapter)
                except ConfigurationError as exc:
                    logger.warning(
                        "MCP server %s declared a tool with an unusable name (%s); "
                        "dropping it and keeping the rest.",
                        client.name,
                        exception_text(exc),
                    )
                    continue
                try:
                    validate_tool_input_schema(adapter)
                except ConfigurationError as exc:
                    logger.warning(
                        "MCP server %s declared a tool whose input schema is refused "
                        "(%s); dropping it and keeping the rest.",
                        client.name,
                        exception_text(exc),
                    )
                    continue
                # The catalog name is the server-declared name collapsed for the
                # prompt, so two raw names differing only in control/invisible
                # characters (or truncated identically) can clean to the same
                # name. Keep the first and drop the collision with a warning
                # rather than let the second silently overwrite it. Collisions are
                # checked against the other servers' tools plus this batch, never
                # against this server's own about-to-be-replaced entries.
                if adapter.name in retained or adapter.name in new_tools:
                    logger.warning(
                        "MCP server %s declared a tool whose catalog name %r "
                        "collides with a tool already held; keeping the "
                        "first and dropping this one.",
                        client.name,
                        adapter.name,
                    )
                    continue
                new_tools[adapter.name] = adapter
                logger.info(f"Discovered MCP tool: {adapter.name}")

            # Atomic swap of exactly this server's tools.
            self._server_tools[client.name] = new_tools

    async def discover_tools(self) -> None:
        """Re-discover the tools of every connected server.

        Each call asks every server for its current tool list and rebuilds
        that server's tools from the answer. The registry sees them at its
        next read, before the next step's planner call.
        """
        for client in list(self._clients.values()):
            await self._discover_server_tools(client)

    async def remove_server(self, name: str) -> None:
        """
        Disconnect an MCP server, drop its tools, and stop connecting to it.

        Args:
            name: Server name to remove.
        """
        # The discovery lock keeps a removal out of a running discovery's
        # list-to-swap window, where the discovery would swap in tools for a
        # server that is already gone.
        async with self._discovery_lock:
            self._configs.pop(name, None)
            client = self._clients.pop(name, None)
            if client is None:
                return
            # Drop the server's tools before disconnecting so a transport
            # error on disconnect cannot leave orphaned tools for a server
            # that no longer has a client.
            self._server_tools.pop(name, None)
        await client.disconnect()

    def get_tools_by_server(self, server_name: str) -> Dict[str, AbstractTool]:
        """
        Return the tools one connected server offers, keyed by prefixed name.

        Args:
            server_name: Name of the MCP server.
        """
        return dict(self._server_tools.get(server_name, {}))

    @property
    def connected_servers(self) -> List[str]:
        """List names of connected servers."""
        return list(self._clients.keys())

    @property
    def tool_count(self) -> int:
        """Return the number of tools the connected servers offer."""
        return sum(len(held) for held in self._server_tools.values())

    async def __aenter__(self) -> "MCPToolSource":
        """Connect the configured servers and keep them connected until exit.

        Raises:
            MCPError: If a connection fails or times out; what connected is
                closed again.
        """
        self._holds += 1
        try:
            await self._connect_configured()
        except BaseException:
            self._holds -= 1
            await self.close()
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._holds -= 1
        await self.close()
