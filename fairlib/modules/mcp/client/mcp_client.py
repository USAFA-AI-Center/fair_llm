# fairlib/modules/mcp/client/mcp_client.py
"""
Client for one Model Context Protocol server: connection lifecycle, tool
discovery, and tool invocation.
"""

import asyncio
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fairlib.core.errors import ConfigurationError, MCPError

if TYPE_CHECKING:
    from fairlib.core.config_schemas import MCPServerConfig

# The mcp package is an optional dependency.
if TYPE_CHECKING:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import TextContent

    MCP_INSTALLED = True
else:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import TextContent

        MCP_INSTALLED = True
    except ImportError:
        MCP_INSTALLED = False
        ClientSession = None
        StdioServerParameters = None
        stdio_client = None
        TextContent = None

# The SSE client is missing from older mcp releases.
if TYPE_CHECKING:
    from mcp.client.sse import sse_client

    SSE_AVAILABLE = True
else:
    try:
        from mcp.client.sse import sse_client

        SSE_AVAILABLE = True
    except ImportError:
        SSE_AVAILABLE = False
        sse_client = None


class MCPClient:
    """
    A client for a single MCP server. The connection lives in a background
    task so the transport's async context managers stay open between calls.

    Usage:
        async with MCPClient(config) as client:
            tools = await client.list_tools()
            result = await client.call_tool("tool_name", {"arg": "value"})
    """

    def __init__(self, config: "MCPServerConfig"):
        """
        Args:
            config: MCPServerConfig with connection details.

        Raises:
            ImportError: If the mcp library is not installed.
        """
        if not MCP_INSTALLED:
            raise ImportError(
                "The 'mcp' library is not installed. "
                "Please install it with `pip install mcp` to use MCP features."
            )

        self.config = config
        self.session: Optional[ClientSession] = None
        self._connected = False
        self._tools_cache: Optional[List[Dict[str, Any]]] = None

        self._connection_task: Optional[asyncio.Task] = None
        self._shutdown_event: Optional[asyncio.Event] = None
        self._ready_event: Optional[asyncio.Event] = None
        self._connection_error: Optional[Exception] = None

    @property
    def name(self) -> str:
        """Return the server name."""
        return self.config.name

    @property
    def is_connected(self) -> bool:
        """Return True when the session is established."""
        return self._connected and self.session is not None

    async def connect(self) -> None:
        """
        Start the connection task and wait until the session is ready.

        Raises:
            ConfigurationError: If the transport type is unknown.
            MCPError: If the connection fails or times out.
        """
        if self._connected:
            return

        shutdown_event = asyncio.Event()
        ready_event = asyncio.Event()
        self._shutdown_event = shutdown_event
        self._ready_event = ready_event
        self._connection_error = None

        if self.config.transport == "stdio":
            self._connection_task = asyncio.create_task(
                self._run_stdio_connection(ready_event, shutdown_event),
                name=f"mcp-connection-{self.name}",
            )
        elif self.config.transport == "sse":
            self._connection_task = asyncio.create_task(
                self._run_sse_connection(ready_event, shutdown_event),
                name=f"mcp-connection-{self.name}",
            )
        else:
            raise ConfigurationError(f"Unknown transport: {self.config.transport}")

        try:
            await asyncio.wait_for(ready_event.wait(), timeout=self.config.timeout)
        except asyncio.TimeoutError:
            shutdown_event.set()
            raise MCPError(f"Connection to MCP server '{self.name}' timed out")

        if self._connection_error:
            raise MCPError(
                f"Failed to connect to MCP server '{self.name}': {self._connection_error}"
            )

    async def _run_stdio_connection(
        self, ready_event: asyncio.Event, shutdown_event: asyncio.Event
    ) -> None:
        """Hold the stdio transport and session open until shutdown_event
        fires, setting ready_event once the session is up or has failed. A
        failure is stored in _connection_error for connect to raise."""
        if not self.config.command:
            self._connection_error = ValueError(
                "stdio transport requires 'command' in config"
            )
            ready_event.set()
            return

        server_params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args or [],
            env=self.config.env,
        )

        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    self.session = session
                    await session.initialize()
                    self._connected = True
                    ready_event.set()

                    await shutdown_event.wait()

        except Exception as e:
            self._connection_error = e
            ready_event.set()
        finally:
            self.session = None
            self._connected = False

    async def _run_sse_connection(
        self, ready_event: asyncio.Event, shutdown_event: asyncio.Event
    ) -> None:
        """SSE counterpart of _run_stdio_connection."""
        if not SSE_AVAILABLE:
            self._connection_error = ValueError(
                "SSE transport not available. "
                "Ensure you have the latest version of the 'mcp' library."
            )
            ready_event.set()
            return

        if not self.config.url:
            self._connection_error = ValueError(
                "SSE transport requires 'url' in config"
            )
            ready_event.set()
            return

        try:
            async with sse_client(self.config.url) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    self.session = session
                    await session.initialize()
                    self._connected = True
                    ready_event.set()

                    await shutdown_event.wait()

        except Exception as e:
            self._connection_error = e
            ready_event.set()
        finally:
            self.session = None
            self._connected = False

    async def disconnect(self) -> None:
        """Signal the connection task to shut down, cancelling it if it does
        not finish within five seconds, and reset all connection state."""
        if not self._connected and self._connection_task is None:
            return

        try:
            if self._shutdown_event is not None:
                self._shutdown_event.set()

            if self._connection_task is not None:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(self._connection_task), timeout=5.0
                    )
                except asyncio.TimeoutError:
                    self._connection_task.cancel()
                    try:
                        await self._connection_task
                    except asyncio.CancelledError:
                        pass
                except asyncio.CancelledError:
                    pass

        finally:
            self.session = None
            self._connection_task = None
            self._shutdown_event = None
            self._ready_event = None
            self._connected = False
            self._tools_cache = None

    async def list_tools(self, refresh: bool = False) -> List[Dict[str, Any]]:
        """
        List the tools the server offers, cached after the first call.

        Args:
            refresh: If True, bypass the cache and fetch a fresh list.

        Returns:
            Tool definitions with name, description, and inputSchema.

        Raises:
            MCPError: If not connected.
        """
        session = self.session
        if not self.is_connected or session is None:
            raise MCPError("Not connected to MCP server")

        if self._tools_cache is not None and not refresh:
            return self._tools_cache

        response = await session.list_tools()

        self._tools_cache = [
            {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.inputSchema
                if hasattr(tool, "inputSchema")
                else {"type": "object", "properties": {}},
            }
            for tool in response.tools
        ]

        return self._tools_cache

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Call a tool on the server and return its content as one string, with
        text parts joined by newlines.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Raises:
            MCPError: If not connected or the call exceeds the configured timeout.
        """
        session = self.session
        if not self.is_connected or session is None:
            raise MCPError("Not connected to MCP server")

        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=self.config.timeout,
            )

            if hasattr(result, "content"):
                contents = result.content
                if isinstance(contents, list):
                    text_parts = []
                    for c in contents:
                        # Only a text block declares text as a string; any
                        # other block may carry an extra field of that name.
                        if isinstance(c, TextContent):
                            text_parts.append(c.text)
                        else:
                            text_parts.append(str(c))
                    return "\n".join(text_parts)
                return str(contents)

            return str(result)

        except asyncio.TimeoutError:
            raise MCPError(f"Tool '{tool_name}' timed out after {self.config.timeout}s")

    async def __aenter__(self) -> "MCPClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()
