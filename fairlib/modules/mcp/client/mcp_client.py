# <NOT_REVIEWED>
# fairlib/modules/mcp/client/mcp_client.py
"""
Client for one Model Context Protocol server: connection lifecycle, tool
discovery, and tool invocation.
"""

import asyncio
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fairlib.core.errors import ConfigurationError, MCPError, ToolInvocationError
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
)
from fairlib.core.mcp_specs import MCP_REFUSED_META_KEY
from fairlib.core.text_hygiene import strip_invisible_text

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


# A connect failure names at most this many leaf causes, reads at most this
# many nodes of a nested exception group or cause chain, and its rendered
# detail is cut to this many characters: the text comes from the transport
# and the server, so none of it is trusted to be small.
_MAX_FAILURE_LEAVES = 5
_MAX_FAILURE_NODES = 64
_FAILURE_TEXT_CHARS = 1000

# A tool error the server reports carries the server's own text, so the
# typed error raised from it keeps at most this many characters.
_TOOL_ERROR_TEXT_CHARS = 4000


def render_server_text(text: str, cap: int = 0) -> str:
    """Render text an MCP server wrote for the model to read.

    Server text is an untrusted data channel whether it arrives as a tool
    result or as the text of a failure, so both go through here: invisible
    control and format characters are stripped first (when
    text_hygiene.strip_invisible is on, line structure kept), then the text
    is bounded to cap characters (0 leaves the bound to the executor, which
    caps every observation).
    """
    return bounded(strip_invisible_text(exact_str(text)), cap)


# The base descriptors, so a subclass cannot substitute its own members,
# cause, or context for the ones the exception really carries.
_GROUP_MEMBERS = BaseExceptionGroup.__dict__["exceptions"]
_EXC_CAUSE = BaseException.__dict__["__cause__"]
_EXC_CONTEXT = BaseException.__dict__["__context__"]


def _leaf_failures(error: BaseException) -> List[BaseException]:
    """Flatten nested exception groups into their leaf exceptions.

    A transport that runs inside a task group reports its failure as an
    ExceptionGroup whose own message only counts sub-exceptions; the leaves
    are what went wrong. The walk reads at most _MAX_FAILURE_NODES nodes.
    """
    leaves: List[BaseException] = []
    pending: List[BaseException] = [error]
    visited = 0
    while pending and visited < _MAX_FAILURE_NODES:
        current = pending.pop(0)
        visited += 1
        if exact_isinstance(current, BaseExceptionGroup):
            pending[:0] = list(_GROUP_MEMBERS.__get__(current))
        else:
            leaves.append(current)
    return leaves


def _root_cause(error: BaseException) -> BaseException:
    """Follow the explicit cause, then the context, to the first exception raised."""
    seen = {id(error)}
    current = error
    for _ in range(_MAX_FAILURE_NODES):
        following = _EXC_CAUSE.__get__(current)
        if following is None:
            following = _EXC_CONTEXT.__get__(current)
        if following is None or id(following) in seen:
            break
        seen.add(id(following))
        current = following
    return current


def _described(error: BaseException) -> str:
    return f"{exception_type_name(error)}: {exception_text(error)}"


def _connect_failure_text(error: BaseException) -> str:
    """Render a connect failure by its leaf causes, bounded.

    Each leaf is named by type and message, followed by the root of its
    cause chain when that differs, which is where a refused or unresolved
    connection shows. The text is untrusted, so every part is read through
    the safe renderers and the whole is cut to _FAILURE_TEXT_CHARS.
    """
    leaves = _leaf_failures(error)
    parts = []
    for leaf in leaves[:_MAX_FAILURE_LEAVES]:
        part = _described(leaf)
        root = _root_cause(leaf)
        if root is not leaf:
            part += f" (root cause {_described(root)})"
        parts.append(part)
    if len(leaves) > _MAX_FAILURE_LEAVES:
        parts.append(f"and {len(leaves) - _MAX_FAILURE_LEAVES} more")
    return bounded("; ".join(parts) or _described(error), _FAILURE_TEXT_CHARS)


# How long a live session is given to close before its task is cancelled.
_SHUTDOWN_SECONDS = 5.0


async def _finished(task: "asyncio.Task[Any]") -> Optional[BaseException]:
    """Wait until task is done, returning a cancellation of the waiting task meanwhile.

    The connection task's own outcome is read and dropped: it stores its
    failure in _connection_error itself, and its cancellation is the
    teardown's doing.
    """
    caught: Optional[BaseException] = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            caught = exc
    if not task.cancelled():
        task.exception()
    return caught


class MCPClient:
    """
    A client for a single MCP server, built by MCPToolSource.
    The connection lives in a background task so the transport's async
    context managers stay open between calls.
    """

    def __init__(self, config: "MCPServerConfig"):
        """
        Args:
            config: MCPServerConfig with connection details.

        Raises:
            MissingExtraError: If mcp is not installed (the mcp extra).
        """
        if not MCP_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(extra="mcp", purpose="MCPToolSource", package="mcp")

        self.config = config
        self.session: Optional[ClientSession] = None
        self._connected = False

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

        A connect that does not end ready (a timeout, a failed connection,
        or the caller's cancellation) cancels the connection task at once
        and waits for it, so the transport and a stdio server process are
        gone before connect returns. A cancellation of the task awaiting
        connect is raised in it after that teardown.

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

        # Every exit that does not end ready tears the connection down first,
        # so no connection task and no stdio server process outlives it.
        try:
            await asyncio.wait_for(ready_event.wait(), timeout=self.config.timeout)
        except asyncio.TimeoutError:
            await self._teardown()
            raise MCPError(f"Connection to MCP server '{self.name}' timed out")
        except BaseException:
            await self._teardown()
            raise

        error = self._connection_error
        if error is not None:
            await self._teardown()
            raise MCPError(
                f"Failed to connect to MCP server '{self.name}': "
                f"{_connect_failure_text(error)}"
            ) from error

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
        """Shut the connection down and reset all connection state.

        A live session is asked to close and given five seconds before its
        task is cancelled. A cancellation of the task awaiting disconnect
        is raised in it after the teardown, once the state is reset.
        """
        if not self._connected and self._connection_task is None:
            return
        await self._teardown()

    async def _teardown(self) -> None:
        """Stop the connection task, wait until it is done, and reset the state.

        A session that became ready is signalled to close and waited for up
        to _SHUTDOWN_SECONDS before its task is cancelled; one that never
        became ready is still inside its handshake, which never reaches the
        shutdown wait, so its task is cancelled at once. The task's own
        cancellation is absorbed; a cancellation of the task running this
        teardown is raised once the connection task is done and the state
        is reset.
        """
        task = self._connection_task
        interrupted: Optional[BaseException] = None
        try:
            if task is not None:
                if self._connected and self._shutdown_event is not None:
                    self._shutdown_event.set()
                    try:
                        await asyncio.wait({task}, timeout=_SHUTDOWN_SECONDS)
                    except asyncio.CancelledError as exc:
                        interrupted = exc
                if not task.done():
                    task.cancel()
                finished = await _finished(task)
                if finished is not None:
                    interrupted = finished
        finally:
            self.session = None
            self._connection_task = None
            self._shutdown_event = None
            self._ready_event = None
            self._connected = False
        if interrupted is not None:
            raise interrupted

    async def list_tools(self) -> List[Dict[str, Any]]:
        """
        Ask the server for the tools it offers.

        Returns:
            Tool definitions with name, description, and inputSchema.

        Raises:
            MCPError: If not connected.
        """
        session = self.session
        if not self.is_connected or session is None:
            raise MCPError("Not connected to MCP server")

        response = await session.list_tools()

        return [
            {
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": tool.inputSchema
                if hasattr(tool, "inputSchema")
                else {"type": "object", "properties": {}},
            }
            for tool in response.tools
        ]

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Call a tool on the server and return its content as one string, with
        text parts joined by newlines.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Raises:
            ToolInvocationError: With kind CONNECTION when not connected
                (not retryable: the same call fails until the client
                connects again), with kind TIMEOUT (retryable) when the call
                exceeds the configured timeout, and when the server reports
                the call as a tool error (a result with isError set); the
                server's text is rendered by render_server_text (cleaned,
                then bounded) into the message and raw_output, with no
                framing of its own, since the executor frames the
                observation. The error's kind is REFUSED when the result's
                _meta holds MCP_REFUSED_META_KEY set to True, as a fairlib
                server marks a call a check refused, and UNKNOWN otherwise.
        """
        session = self.session
        if not self.is_connected or session is None:
            raise ToolInvocationError(
                f"Not connected to MCP server '{self.name}'",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.CONNECTION,
                retryable=False,
            )

        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=self.config.timeout,
            )

        except asyncio.TimeoutError:
            raise ToolInvocationError(
                f"Tool '{tool_name}' timed out after {self.config.timeout}s",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.TIMEOUT,
            ) from None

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
                text = "\n".join(text_parts)
            else:
                text = str(contents)
        else:
            text = str(result)

        # The protocol reports a failed tool call as a result with isError
        # set, not as a transport error; it is a tool failure, never output.
        # Only the refused mark, never the text, makes it a refusal.
        if getattr(result, "isError", False) is True:
            detail = render_server_text(text, _TOOL_ERROR_TEXT_CHARS)
            meta = getattr(result, "meta", None)
            refused = (
                exact_isinstance(meta, dict) and meta.get(MCP_REFUSED_META_KEY) is True
            )
            raise ToolInvocationError(
                detail,
                tool_name=tool_name,
                raw_output=detail,
                kind=(
                    ToolInvocationError.Kind.REFUSED
                    if refused
                    else ToolInvocationError.Kind.UNKNOWN
                ),
            )
        return text

    async def __aenter__(self) -> "MCPClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()
