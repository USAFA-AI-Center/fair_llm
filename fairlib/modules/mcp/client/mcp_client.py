# <NOT_REVIEWED>
# fairlib/modules/mcp/client/mcp_client.py
"""
Client for one Model Context Protocol server: connection lifecycle, tool
discovery, and tool invocation.
"""

import asyncio
import base64
import contextlib
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    List,
    Optional,
    Tuple,
)

from fairlib.core.errors import ConfigurationError, MCPError, ToolInvocationError
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
)
from fairlib.core.mcp_specs import MCP_REFUSED_META_KEY
from fairlib.core.message import MediaBlock
from fairlib.core.text_hygiene import strip_invisible_text
from fairlib.core.types import MediaResult

if TYPE_CHECKING:
    from fairlib.core.config_schemas import MCPServerConfig

# The mcp package is an optional dependency.
if TYPE_CHECKING:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import AudioContent, ImageContent, TextContent

    MCP_INSTALLED = True
else:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import AudioContent, ImageContent, TextContent

        MCP_INSTALLED = True
    except ImportError:
        MCP_INSTALLED = False
        ClientSession = None
        StdioServerParameters = None
        stdio_client = None
        AudioContent = ImageContent = TextContent = None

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

# The httpx client the HTTP transports take their headers from arrives with
# the mcp package; the Streamable HTTP client is missing from older releases.
if TYPE_CHECKING:
    import httpx

    from mcp.client.streamable_http import streamable_http_client

    STREAMABLE_HTTP_AVAILABLE = True
else:
    try:
        import httpx
    except ImportError:
        httpx = None
    try:
        from mcp.client.streamable_http import streamable_http_client

        STREAMABLE_HTTP_AVAILABLE = httpx is not None
    except ImportError:
        STREAMABLE_HTTP_AVAILABLE = False
        streamable_http_client = None

# The transports a config may name, each with the module flag that says the
# installed SDK ships its client.
_TRANSPORT_AVAILABLE = {
    "stdio": lambda: MCP_INSTALLED,
    "sse": lambda: SSE_AVAILABLE,
    "streamable_http": lambda: STREAMABLE_HTTP_AVAILABLE,
}

# The SDK's own read timeout for a response stream a server holds open; the
# httpx client's read timeout is never below it, or below the configured
# call timeout, so a long call is cut by the configured timeout alone.
_HTTP_READ_SECONDS = 300.0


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


def _unshown(block: Any) -> str:
    """Name an undeclared non-text block by type and size, never its payload."""
    mime = getattr(block, "mimeType", None)
    kind = (
        f"{type(block).__name__} {bounded(mime, 80)}"
        if type(mime) is str
        else type(block).__name__
    )
    return f"[{kind}, {len(block.model_dump_json())} characters, not shown]"


def _decoded(data: str, tool_name: str) -> bytes:
    """The bytes of a media block's base64 data, refusing data that is not base64."""
    try:
        return base64.b64decode(data, validate=True)
    except ValueError as exc:
        raise ToolInvocationError(
            f"Tool '{tool_name}' returned media whose data is not base64.",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.UNKNOWN,
        ) from exc


# The HTTP statuses by which a server refuses the credentials a request carries.
_CREDENTIAL_REFUSALS = (401, 403)


def _refused_credentials_status(error: BaseException) -> Optional[int]:
    """The HTTP status when a leaf of error is the SDK's refusal of a request
    answered 401 or 403, which is the server refusing the credentials; None
    otherwise.

    The status is read from the response, never from the exception's text,
    and nothing of the request, whose headers hold the token, is rendered.
    """
    if httpx is None:
        return None
    for leaf in _leaf_failures(error):
        if exact_isinstance(leaf, httpx.HTTPStatusError):
            status = leaf.response.status_code
            if status in _CREDENTIAL_REFUSALS:
                return status
    return None


def _connect_failure_text(error: BaseException) -> str:
    """Render a connection failure, bounded.

    A refusal of the credentials (a leaf that is the SDK's refusal of a
    request answered 401 or 403) reads as that alone, by its HTTP status.
    Any other failure is named by its leaf causes: each leaf by type and
    message, followed by the root of its cause chain when that differs,
    which is where a refused or unresolved connection shows. The text is
    untrusted, so every part is read through the safe renderers and the
    whole is cut to _FAILURE_TEXT_CHARS.
    """
    status = _refused_credentials_status(error)
    if status is not None:
        return f"the server refused the credentials (HTTP {status})"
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
            ConfigurationError: If the transport type is unknown, or the
                installed SDK has no client for it.
            MCPError: If the connection fails or times out; a server that
                refuses the credentials is named by the HTTP status alone,
                so the token is never in the message.
        """
        if self._connected:
            return

        shutdown_event = asyncio.Event()
        ready_event = asyncio.Event()
        self._shutdown_event = shutdown_event
        self._ready_event = ready_event
        self._connection_error = None

        available = _TRANSPORT_AVAILABLE.get(self.config.transport)
        if available is None:
            raise ConfigurationError(f"Unknown transport: {self.config.transport}")
        if not available():
            raise ConfigurationError(
                f"The installed mcp package has no {self.config.transport} "
                "client; install the mcp extra's current release."
            )
        self._connection_task = asyncio.create_task(
            self._run_connection(ready_event, shutdown_event),
            name=f"mcp-connection-{self.name}",
        )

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

    async def _run_connection(
        self, ready_event: asyncio.Event, shutdown_event: asyncio.Event
    ) -> None:
        """Hold the transport and the session open until shutdown_event
        fires, setting ready_event once the session is up or has failed. A
        failure is stored in _connection_error for connect, or a call in
        flight, to raise."""
        try:
            async with self._transport_streams() as (read_stream, write_stream):
                await self._hold_session(
                    read_stream, write_stream, ready_event, shutdown_event
                )
        except Exception as e:
            self._connection_error = e
            ready_event.set()
        finally:
            self.session = None
            self._connected = False

    @contextlib.asynccontextmanager
    async def _transport_streams(self) -> AsyncGenerator[Tuple[Any, Any], None]:
        """Open the configured transport and yield its read and write streams.

        Both HTTP transports send the configured headers and the bearer
        token on every request. The httpx client of the Streamable HTTP
        transport follows no redirect of its own, and the SDK follows only a
        same-origin one, so the token is never sent to another origin.
        """
        config = self.config
        if config.transport == "stdio":
            server_params = StdioServerParameters(
                command=self._transport_field("command", config.command),
                args=config.args or [],
                env=config.env,
            )
            async with stdio_client(server_params) as (read_stream, write_stream):
                yield read_stream, write_stream
        elif config.transport == "sse":
            async with sse_client(
                self._transport_field("url", config.url),
                headers=self._request_headers(),
            ) as (read_stream, write_stream):
                yield read_stream, write_stream
        else:
            url = self._transport_field("url", config.url)
            async with httpx.AsyncClient(
                headers=self._request_headers(),
                timeout=self._http_timeout(),
                follow_redirects=False,
            ) as http_client:
                async with streamable_http_client(
                    url, http_client=http_client, terminate_on_close=True
                ) as (read_stream, write_stream, _get_session_id):
                    yield read_stream, write_stream

    def _transport_field(self, field: str, value: Optional[str]) -> str:
        """The value of a field the configured transport needs, refused with
        a ConfigurationError when it is missing. MCPServerConfig holds each
        field to its transport when it is built; a config built past that
        validation is refused here, before any SDK call."""
        if not value:
            raise ConfigurationError(
                f"MCP server '{self.name}': the {self.config.transport} transport "
                f"needs '{field}', which this config does not hold"
            )
        return value

    async def _hold_session(
        self,
        read_stream: Any,
        write_stream: Any,
        ready_event: asyncio.Event,
        shutdown_event: asyncio.Event,
    ) -> None:
        """Run the session over the streams: initialize it, publish it as
        connected, set ready_event, and hold it until shutdown_event fires."""
        async with ClientSession(read_stream, write_stream) as session:
            self.session = session
            await session.initialize()
            self._connected = True
            ready_event.set()

            await shutdown_event.wait()

    def _request_headers(self) -> Dict[str, str]:
        """The headers both HTTP transports send on every request: the
        configured ones, with the bearer token as Authorization when one is set."""
        headers = dict(self.config.headers or {})
        token = self.config.auth_token
        if token is not None:
            headers["Authorization"] = f"Bearer {token.get_secret_value()}"
        return headers

    def _http_timeout(self) -> "httpx.Timeout":
        """The httpx timeout: the configured timeout, with a read timeout never
        below the SDK's stream hold or the call timeout, so the configured
        timeout alone cuts a long call."""
        timeout = float(self.config.timeout)
        return httpx.Timeout(timeout, read=max(_HTTP_READ_SECONDS, timeout))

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

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> MediaResult:
        """
        Call a tool on the server and return its content as a MediaResult.

        Its text joins the text parts by newlines. An image or audio block of
        a media type the config's output_media declares is one of its blocks;
        any other block is a line in the text naming its type and size.

        Args:
            tool_name: Name of the tool to call.
            arguments: Arguments to pass to the tool.

        Raises:
            ToolInvocationError: With kind UNKNOWN when a declared media
                block's data is not base64. With kind CONNECTION when not connected,
                or when the connection ends during the call, a server that
                stops accepting the credentials among the causes (not
                retryable: the client is disconnected, and the same call
                fails until it connects again; the cause is named by its
                HTTP status when the transport reports one, by the closed
                channel otherwise, never by the token), with kind TIMEOUT
                (retryable) when the call
                exceeds the configured timeout, with kind UNKNOWN when the
                session itself refuses the call while the connection lives
                (a protocol error the SDK raises, rendered bounded), and when
                the server reports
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

        # The call races the connection task: a transport that fails during
        # the call (a credential the server stops accepting among the causes)
        # ends that task and the SDK answers the call with nothing, so the
        # call would otherwise wait the whole timeout for a reply never sent.
        call = asyncio.ensure_future(session.call_tool(tool_name, arguments))
        call.set_name(f"mcp-call-{self.name}-{tool_name}")
        connection = self._connection_task
        watched = {call} if connection is None else {call, connection}
        try:
            done, _pending = await asyncio.wait(
                watched,
                timeout=self.config.timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not call.done():
                call.cancel()
                interrupted = await _finished(call)
                if interrupted is not None:
                    raise interrupted

        failure = call.exception() if call in done and not call.cancelled() else None
        probe_failure: Optional[BaseException] = None
        if failure is not None and connection is not None and not connection.done():
            # The SDK ends its writer quietly when the server refuses one of
            # its own notifications, so a failed send is the only sign of a
            # transport that has ended; a ping tells that from a refusal the
            # live session made. A dead transport is ended, so its own
            # failure, when it has one, names the cause; otherwise the
            # ping's failure does.
            probe_failure = await self._ping_failure(session)
            if probe_failure is not None:
                await self._teardown()
        answered = call in done and not call.cancelled() and failure is None
        if not answered and connection is not None and connection.done():
            error = self._connection_error
            if error is not None:
                ended = _connect_failure_text(error)
                cause = error
            elif probe_failure is not None:
                ended = (
                    "the session's channel closed; a ping found it dead "
                    f"({_connect_failure_text(probe_failure)})"
                )
                cause = probe_failure
            else:
                ended = "the session's channel closed"
                cause = failure
            raise ToolInvocationError(
                f"Connection to MCP server '{self.name}' ended during tool "
                f"'{tool_name}': {ended}",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.CONNECTION,
                retryable=False,
            ) from cause
        if call not in done:
            raise ToolInvocationError(
                f"Tool '{tool_name}' timed out after {self.config.timeout}s",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.TIMEOUT,
            ) from None
        if failure is not None:
            # The session itself refused the call while the connection
            # lives (a protocol error the SDK raises); its text is untrusted.
            raise ToolInvocationError(
                f"Tool '{tool_name}' failed on the MCP channel: "
                f"{bounded(_described(failure), _FAILURE_TEXT_CHARS)}",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.UNKNOWN,
            ) from failure
        result = call.result()

        blocks: List[MediaBlock] = []
        if hasattr(result, "content"):
            contents = result.content
            if exact_isinstance(contents, list):
                text_parts = []
                declared = self.config.output_media
                for c in contents:
                    # Only a text block declares text as a string; any
                    # other block may carry an extra field of that name.
                    if exact_isinstance(c, TextContent):
                        text_parts.append(c.text)
                    elif (
                        exact_isinstance(c, ImageContent)
                        or exact_isinstance(c, AudioContent)
                    ) and c.mimeType in declared:
                        blocks.append(
                            MediaBlock(c.mimeType, _decoded(c.data, tool_name))
                        )
                    else:
                        text_parts.append(_unshown(c))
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
        return MediaResult(result=text, blocks=tuple(blocks))

    async def _ping_failure(self, session: "ClientSession") -> Optional[BaseException]:
        """None when the session answers a ping within _SHUTDOWN_SECONDS,
        else the exception the ping ended with. Any SDK or anyio failure
        means the session is dead, so the catch is broad and the failure is
        kept as the teardown's cause."""
        try:
            await asyncio.wait_for(session.send_ping(), timeout=_SHUTDOWN_SECONDS)
        except Exception as probe_failure:
            return probe_failure
        return None

    async def __aenter__(self) -> "MCPClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()
