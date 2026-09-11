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
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    MCP_INSTALLED = True
except ImportError:
    MCP_INSTALLED = False
    ClientSession = None
    StdioServerParameters = None
    stdio_client = None

# The SSE client is missing from older mcp releases.
try:
    from mcp.client.sse import sse_client

    SSE_AVAILABLE = True
except ImportError:
    SSE_AVAILABLE = False
    sse_client = None


def _probe_tcp_peer(host: str, port: int, *, timeout: float = 5.0) -> Optional[str]:
    """Connect briefly and return the peer IP (early rebinding guard).

    Separated so tests can mock a rebound metadata peer without live DNS.
    The SSE path still rechecks the peer on the live httpx transport.
    """
    import socket

    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            peer = sock.getpeername()
    except OSError:
        return None
    if not peer:
        return None
    return str(peer[0])


def _peer_ip_from_httpx_response(response: Any) -> Optional[str]:
    """Extract the connected peer IP from an httpx response, if available."""
    stream = None
    extensions = getattr(response, "extensions", None)
    if isinstance(extensions, dict):
        stream = extensions.get("network_stream")
    if stream is None:
        stream = getattr(response, "stream", None)
    getter = getattr(stream, "get_extra_info", None)
    if not callable(getter):
        return None
    try:
        peer = getter("peername")
    except Exception:
        return None
    if not peer:
        return None
    try:
        return str(peer[0])
    except (IndexError, TypeError):
        return None


def _sse_httpx_client_factory(
    *,
    security: Any,
    port: int,
    validate_peer: Any,
):
    """Build an httpx factory that peer-checks the live SSE transport socket."""
    from fairlib.core.errors import EgressPolicyDeniedError

    try:
        from mcp.shared._httpx_utils import create_mcp_http_client
    except ImportError:  # pragma: no cover - older mcp without shared helper
        create_mcp_http_client = None

    def _validate(peer_ip: str) -> None:
        if callable(validate_peer):
            validate_peer(peer_ip, port)
            return
        from fairlib.core.interfaces.security import AbstractSecurityManager

        AbstractSecurityManager.validate_connected_peer(security, peer_ip, port)

    def factory(headers=None, timeout=None, auth=None):
        if create_mcp_http_client is None:
            raise ImportError(
                "mcp httpx client factory is unavailable; upgrade the mcp package."
            )
        client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
        original_send = client.send

        async def send(request, *args, **kwargs):
            response = await original_send(request, *args, **kwargs)
            peer_ip = _peer_ip_from_httpx_response(response)
            if peer_ip is None:
                aclose = getattr(response, "aclose", None)
                if callable(aclose):
                    await aclose()
                raise EgressPolicyDeniedError(
                    f"Network egress to port {port} could not be verified "
                    "(no peer address on live SSE transport).",
                    host="",
                    port=port,
                )
            try:
                _validate(peer_ip)
            except Exception:
                aclose = getattr(response, "aclose", None)
                if callable(aclose):
                    await aclose()
                raise
            return response

        client.send = send  # type: ignore[method-assign]
        return client

    return factory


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

        self._shutdown_event = asyncio.Event()
        self._ready_event = asyncio.Event()
        self._connection_error = None

        if self.config.transport == "stdio":
            self._connection_task = asyncio.create_task(
                self._run_stdio_connection(), name=f"mcp-connection-{self.name}"
            )
        elif self.config.transport == "sse":
            self._connection_task = asyncio.create_task(
                self._run_sse_connection(), name=f"mcp-connection-{self.name}"
            )
        else:
            raise ConfigurationError(f"Unknown transport: {self.config.transport}")

        try:
            await asyncio.wait_for(
                self._ready_event.wait(), timeout=self.config.timeout
            )
        except asyncio.TimeoutError:
            await self.disconnect()
            raise MCPError(f"Connection to MCP server '{self.name}' timed out")

        if self._connection_error:
            err = self._connection_error
            await self.disconnect()
            raise MCPError(f"Failed to connect to MCP server '{self.name}': {err}")

    async def _run_stdio_connection(self) -> None:
        """Hold the stdio transport and session open until the shutdown event
        fires. A failure is stored in _connection_error for connect to raise."""
        if not self.config.command:
            self._connection_error = ValueError(
                "stdio transport requires 'command' in config"
            )
            self._ready_event.set()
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
                    self._ready_event.set()

                    await self._shutdown_event.wait()

        except Exception as e:
            self._connection_error = e
            self._ready_event.set()
        finally:
            self.session = None
            self._connected = False

    async def _run_sse_connection(self) -> None:
        """SSE counterpart of _run_stdio_connection."""
        if not SSE_AVAILABLE:
            self._connection_error = ValueError(
                "SSE transport not available. "
                "Ensure you have the latest version of the 'mcp' library."
            )
            self._ready_event.set()
            return

        if not self.config.url:
            self._connection_error = ValueError(
                "SSE transport requires 'url' in config"
            )
            self._ready_event.set()
            return

        try:
            import socket
            from urllib.parse import urlparse

            from fairlib.core.config import settings
            from fairlib.core.errors import EgressPolicyDeniedError
            from fairlib.core.security_context import current_security_manager
            from fairlib.modules.security.basic_security_manager import (
                BasicSecurityManager,
            )

            parsed = urlparse(self.config.url)
            host = parsed.hostname
            scheme = (parsed.scheme or "").lower()
            if scheme not in {"http", "https"} or not host:
                self._connection_error = EgressPolicyDeniedError(
                    f"SSE transport refuses non-http(s) or hostless URL "
                    f"({self.config.url!r}).",
                    host=host or "",
                    port=parsed.port or 0,
                )
                self._ready_event.set()
                return
            port = parsed.port or (443 if scheme == "https" else 80)
            # Prefer ambient (agent) SM; otherwise honor AppSettings allowlist.
            # Never fall back to bare BasicSecurityManager() (permit-unlisted).
            security = current_security_manager()
            if security is None:
                security = BasicSecurityManager.from_settings(settings)
            security.validate_network_egress(host, port)
            # Resolve-then-recheck peers before connect (DNS rebinding window).
            try:
                infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            except socket.gaierror:
                infos = []
            peer_ips: list[str] = []
            for info in infos:
                try:
                    peer_ips.append(str(info[4][0]))
                except (IndexError, TypeError):
                    continue
            if not peer_ips:
                raise EgressPolicyDeniedError(
                    f"Network egress to {host}:{port} could not be verified "
                    "(DNS did not resolve before SSE connect).",
                    host=host,
                    port=port,
                )
            validate_peer = getattr(security, "validate_connected_peer", None)
            for peer_ip in peer_ips:
                if callable(validate_peer):
                    validate_peer(peer_ip, port)
                else:
                    from fairlib.core.interfaces.security import AbstractSecurityManager

                    AbstractSecurityManager.validate_connected_peer(
                        security, peer_ip, port
                    )

            # Early probe rejects obvious metadata peers before opening SSE.
            # The disposable TCP peer is not authoritative: sse_client opens a
            # new socket, so the httpx factory below rechecks that live peer.
            live_peer = _probe_tcp_peer(host, port)
            if live_peer is None:
                raise EgressPolicyDeniedError(
                    f"Network egress to {host}:{port} could not be verified "
                    "(no peer address before SSE connect).",
                    host=host,
                    port=port,
                )
            if callable(validate_peer):
                validate_peer(live_peer, port)
            else:
                from fairlib.core.interfaces.security import AbstractSecurityManager

                AbstractSecurityManager.validate_connected_peer(
                    security, live_peer, port
                )

            httpx_factory = _sse_httpx_client_factory(
                security=security,
                port=port,
                validate_peer=validate_peer,
            )
            async with sse_client(
                self.config.url, httpx_client_factory=httpx_factory
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    self.session = session
                    await session.initialize()
                    self._connected = True
                    self._ready_event.set()

                    await self._shutdown_event.wait()

        except Exception as e:
            self._connection_error = e
            self._ready_event.set()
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
                task = self._connection_task
                if not self._connected:
                    # Connect never reached ready (timeout/error): cancel now.
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                else:
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
                    except asyncio.TimeoutError:
                        task.cancel()
                        try:
                            await task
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
            # Keep _connection_error so callers can inspect why connect failed.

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
        if not self.is_connected:
            raise MCPError("Not connected to MCP server")

        if self._tools_cache is not None and not refresh:
            return self._tools_cache

        response = await self.session.list_tools()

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
        if not self.is_connected:
            raise MCPError("Not connected to MCP server")

        try:
            result = await asyncio.wait_for(
                self.session.call_tool(tool_name, arguments),
                timeout=self.config.timeout,
            )

            if getattr(result, "isError", False):
                # MCP marks tool-level failures with isError; do not surface
                # those payloads as successful observations.
                detail = ""
                if hasattr(result, "content"):
                    contents = result.content
                    if isinstance(contents, list):
                        parts = []
                        for c in contents:
                            if hasattr(c, "text"):
                                parts.append(c.text)
                            else:
                                parts.append(str(c))
                        detail = "\n".join(parts)
                    else:
                        detail = str(contents)
                raise MCPError(
                    f"MCP tool '{tool_name}' returned isError=True"
                    + (f": {detail}" if detail else "")
                )

            if hasattr(result, "content"):
                contents = result.content
                if isinstance(contents, list):
                    text_parts = []
                    for c in contents:
                        if hasattr(c, "text"):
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
