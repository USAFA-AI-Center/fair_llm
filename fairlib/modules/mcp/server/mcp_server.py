# fairlib/modules/mcp/server/mcp_server.py
"""
MCP server that exposes fair_llm tools, prompts, and resources to external MCP
clients such as Claude Desktop. Tool calls go through the executor the adopter
passes, so a served tool gets that executor's security manager (its input
scan, egress check, capability bag and isolation decision). A server's life is
one run of that executor: a tool's on_run_start and the manager's begin_run
fire once per server, not per call, so run-scoped tool state spans all of the
server's clients, and a spent EXTERNAL call ceiling stays spent.
"""

import asyncio
import base64
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, cast

from pydantic import AnyUrl, ValidationError

# The mcp package is an optional dependency.
if TYPE_CHECKING:
    from mcp.server import Server
    from mcp.server.lowlevel.helper_types import ReadResourceContents
    from mcp.server.stdio import stdio_server
    from mcp.types import (
        AudioContent,
        CallToolResult,
        GetPromptResult,
        ImageContent,
        Prompt,
        PromptArgument,
        PromptMessage,
        Resource,
        TextContent,
        Tool,
    )

    MCP_INSTALLED = True
else:
    try:
        from mcp.server import Server
        from mcp.server.lowlevel.helper_types import ReadResourceContents
        from mcp.server.stdio import stdio_server
        from mcp.types import (
            AudioContent,
            CallToolResult,
            GetPromptResult,
            ImageContent,
            Prompt,
            PromptArgument,
            PromptMessage,
            Resource,
            TextContent,
            Tool,
        )

        MCP_INSTALLED = True
    except ImportError:
        MCP_INSTALLED = False
        Server = None
        ReadResourceContents = None
        stdio_server = None
        AudioContent = None
        CallToolResult = None
        GetPromptResult = None
        ImageContent = None
        Prompt = None
        PromptArgument = None
        PromptMessage = None
        Resource = None
        TextContent = None
        Tool = None

from fairlib.core.errors import (
    AuthorizationDeniedError,
    ConfigurationError,
    FairlibError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.mcp_specs import (
    MCP_REFUSED_META_KEY,
    MCPPromptSpec,
    MCPResourceSpec,
)
from fairlib.core.message import Action
from fairlib.core.tool_executor import ToolExecutor, checked_tool_executor
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.core.tool_observations import attached_media_note

logger = get_logger(__name__)

# The MCP content type each media type's top-level type is sent as.
_WIRE = {"image": ImageContent, "audio": AudioContent}

# A failed call's text returns to the client, which may have sent a large
# input that the error message echoes, so it is cut to this many characters.
_ERROR_TEXT_CHARS = 4000

# The text a client reads for a call the server's security configuration
# refused; the refusal's detail names that configuration, so it stays in the
# server's log.
_SECURITY_REFUSAL_TEXT = "The server's security configuration refused this call."


def _specs(value: object, keyword: str, spec_type: type) -> Sequence[Any]:
    """The specs passed as keyword, checked: a list or tuple of spec_type."""
    if value is None:
        return ()
    if not exact_isinstance(value, (list, tuple)):
        raise ConfigurationError(
            f"MCPServer {keyword}= must be a list or tuple of {spec_type.__name__}, "
            f"not a {type_name(value)}."
        )
    specs = cast(Sequence[object], value)
    for index, spec in enumerate(specs):
        if type(spec) is not spec_type:
            raise ConfigurationError(
                f"MCPServer {keyword}[{index}] must be an {spec_type.__name__}, "
                f"not a {type_name(spec)}."
            )
    return specs


def _prompts_by_name(prompts: Sequence[MCPPromptSpec]) -> Dict[str, MCPPromptSpec]:
    """The prompts keyed by name; two with one name are refused."""
    by_name: Dict[str, MCPPromptSpec] = {}
    for spec in prompts:
        if spec.name in by_name:
            raise ConfigurationError(
                f"Two MCP prompts are named {spec.name!r}; a client reads a "
                "prompt by its name, so each name is served once."
            )
        by_name[spec.name] = spec
    return by_name


def _resources_by_uri(
    resources: Sequence[MCPResourceSpec],
) -> Dict[str, MCPResourceSpec]:
    """The resources keyed by normalized URI, the form a client lists and reads.

    Two resources whose URIs normalize to one are refused, as is a URI that
    does not parse.
    """
    by_uri: Dict[str, MCPResourceSpec] = {}
    for spec in resources:
        try:
            uri = str(AnyUrl(spec.uri))
        except ValidationError as exc:
            raise ConfigurationError(
                f"MCP resource {spec.name!r} has a URI that does not parse: "
                f"{exception_text(exc)}"
            ) from exc
        if uri in by_uri:
            raise ConfigurationError(
                f"Two MCP resources are served under {uri!r} "
                f"({by_uri[uri].name!r} and {spec.name!r}); a client reads a "
                "resource by its normalized URI, so each is served once."
            )
        by_uri[uri] = spec
    return by_uri


class MCPServer:
    """
    Serves the tools an executor dispatches, plus optional prompts and
    resources, over MCP stdio.

    The tools are listed from the executor's tool_registry and every call is
    dispatched through the executor, so the security manager it holds applies
    to a call from an external client as it does to an agent's. A result's
    media blocks follow its text as image or audio content.

    To serve tools, build a server on an executor and run it.

        registry = ToolRegistry()
        registry.register_tool(SimpleCalculatorTool())
        executor = ToolExecutor(registry, SecurityManager(LocalWorkspace()))
        MCPServer(executor, name="fair_llm_tools").run()
    """

    def __init__(
        self,
        tool_executor: ToolExecutor,
        name: str = "fair_llm_tools",
        version: str = "1.0.0",
        prompts: Optional[Sequence[MCPPromptSpec]] = None,
        resources: Optional[Sequence[MCPResourceSpec]] = None,
    ) -> None:
        """
        Args:
            tool_executor: The executor that dispatches each tool call. The
                tools served are the ones in its tool_registry, read once
                here. It must hold a security manager, since every call
                comes from an external client.
            name: Server name reported to clients.
            version: Server version reported to clients.
            prompts: Prompts to expose via prompts/list and prompts/get, a
                list or tuple of MCPPromptSpec.
            resources: Resources to expose via resources/list and
                resources/read, a list or tuple of MCPResourceSpec. Each is
                listed and read under its URI in normalized form
                (http://example.com is http://example.com/).

        Raises:
            MissingExtraError: If mcp is not installed (the mcp extra).
            ConfigurationError: If tool_executor is not a ToolExecutor, its
                security_manager is None, prompts
                or resources is not a list or tuple of its spec type, two
                prompts share a name, two resources share a URI once
                normalized, a resource URI does not parse, or a tool declares
                an output media type that is neither image nor audio.
        """
        if not MCP_INSTALLED:
            from fairlib.core.optional_deps import missing_extra_error

            missing_extra_error(extra="mcp", purpose="MCPServer", package="mcp")

        tool_executor = checked_tool_executor(tool_executor, "MCPServer")
        if tool_executor.security_manager is None:
            raise ConfigurationError(
                "MCPServer refuses an executor with no security manager: an MCP "
                "server faces external clients; give its executor a security "
                "manager, for example ToolExecutor(registry, SecurityManager(LocalWorkspace()))"
            )
        self._executor = tool_executor
        self._registry = tool_executor.tool_registry
        for tool_name, tool in self._registry.get_all_tools().items():
            unsent = [t for t in tool.output_media if t.split("/")[0] not in _WIRE]
            if unsent:
                raise ConfigurationError(
                    f"MCPServer refuses tool '{tool_name}': it declares "
                    f"{', '.join(sorted(unsent))} media, and MCP content carries "
                    "image and audio media only."
                )
        self._name = name
        self._prompts = _prompts_by_name(_specs(prompts, "prompts", MCPPromptSpec))
        self._resources = _resources_by_uri(
            _specs(resources, "resources", MCPResourceSpec)
        )
        self._server = Server(self._name, version=version)
        self._setup_server()

    def _setup_server(self) -> None:
        """Register handlers on the Server. Prompt and resource handlers are
        registered only when there is something to serve, so the server does
        not advertise a capability it cannot back."""
        self._setup_tool_handlers()
        if self._prompts:
            self._setup_prompt_handlers()
        if self._resources:
            self._setup_resource_handlers()

    def _setup_tool_handlers(self) -> None:
        @self._server.list_tools()
        async def handle_list_tools() -> List[Tool]:
            tools = self._registry.get_all_tools()
            return [
                Tool(
                    name=tool.name,
                    description=tool.description or "No description available.",
                    inputSchema=self._get_input_schema(tool),
                )
                for tool in tools.values()
            ]

        @self._server.call_tool()
        async def handle_call_tool(
            name: str, arguments: Dict[str, Any]
        ) -> CallToolResult:
            """Run the tool through the executor, which validates the
            arguments, applies its security manager and renders the output.
            The result's media blocks follow its text as image or audio content.

            A failure is returned as the protocol's tool error, a result
            with isError set, so the client reads it as a failed call
            rather than as the tool's output. Its text is the failure's own
            (a call that waits for a person's input reads a fixed text),
            with no framing, since the client frames it, and is bounded,
            since it can carry the client's own input back. A call a check
            refused also sets MCP_REFUSED_META_KEY in the result's _meta.
            The dispatch happens in the run arun opened, which this
            handler's task inherits.
            """
            try:
                (result,) = await self._executor.aexecute_batch(
                    [Action(tool_name=name, tool_input=arguments)]
                )
            except Exception as exc:
                return _tool_error(*_failure_detail(name, exc))
            if result.error is not None:
                failure = result.security_refusal or result.error
                return _tool_error(*_failure_detail(name, failure))
            # The client names each block it receives, so the text goes without
            # the executor's note naming them.
            text = result.observation.removesuffix(attached_media_note(result.media))
            media = [
                _WIRE[(kind := block.media_type.split("/")[0])](
                    type=kind,
                    data=base64.b64encode(block.data).decode("ascii"),
                    mimeType=block.media_type,
                )
                for block in result.media
            ]
            return CallToolResult(
                content=[TextContent(type="text", text=text), *media], isError=False
            )

    def _setup_prompt_handlers(self) -> None:
        @self._server.list_prompts()
        async def handle_list_prompts() -> List[Prompt]:
            return [
                Prompt(
                    name=spec.name,
                    description=spec.description,
                    arguments=[
                        PromptArgument(
                            name=arg.name,
                            description=arg.description,
                            required=arg.required,
                        )
                        for arg in spec.arguments
                    ],
                )
                for spec in self._prompts.values()
            ]

        @self._server.get_prompt()
        async def handle_get_prompt(
            name: str, arguments: Optional[Dict[str, str]]
        ) -> GetPromptResult:
            spec = self._prompts.get(name)
            if spec is None:
                raise ConfigurationError(
                    f"Prompt {bounded(name, MAX_QUOTED_KEY_CHARS)!r} is not served."
                )
            messages = [
                PromptMessage(role=role, content=TextContent(type="text", text=text))
                for role, text in spec.render(arguments)
            ]
            return GetPromptResult(description=spec.description, messages=messages)

    def _setup_resource_handlers(self) -> None:
        @self._server.list_resources()
        async def handle_list_resources() -> List[Resource]:
            return [
                Resource(
                    uri=AnyUrl(uri),
                    name=spec.name,
                    description=spec.description,
                    mimeType=spec.mime_type,
                )
                for uri, spec in self._resources.items()
            ]

        @self._server.read_resource()
        async def handle_read_resource(uri: AnyUrl) -> List[ReadResourceContents]:
            # The keys are normalized URIs, and so is the one a client sends.
            spec = self._resources.get(str(uri))
            if spec is None:
                raise ConfigurationError(
                    f"Resource {bounded(str(uri), MAX_QUOTED_KEY_CHARS)!r} is "
                    "not served."
                )
            return [ReadResourceContents(content=spec.text, mime_type=spec.mime_type)]

    def _get_input_schema(self, tool: AbstractTool) -> Dict[str, Any]:
        """Return the JSON schema for the tool's input: its input JSON Schema
        (input_json_schema), the one the tool catalog renders and the
        executor compares a call's keys with."""
        return input_json_schema(tool.input_schema)

    def run(self) -> None:
        """Run the stdio server, blocking until terminated; arun says what it raises."""
        logger.info(f"Starting MCP server '{self._name}'...")
        asyncio.run(self.arun())

    async def arun(self) -> None:
        """Run the stdio server inside an existing event loop, as one executor run.

        Raises:
            FairlibError: The run's own refusal, as ToolExecutor.run raises it,
                when the run cannot start. The transport does not open.
        """
        async with self._executor.run():
            async with stdio_server() as (read_stream, write_stream):
                init_options = self._server.create_initialization_options()
                await self._server.run(read_stream, write_stream, init_options)


def _failure_detail(name: str, exc: Exception) -> Tuple[str, bool]:
    """The text a client reads for a call the executor failed, and whether a check refused it.

    A ConfigurationError from the executor is a refusal by the server's
    security configuration (its capability bag could not be read, the
    executor's manager is wider than the enclosing scope's, the handler
    runs outside a run of the executor, or an authorizer could not decide),
    and so is an authorizer's run-ending Deny; the detail of either is
    logged here and the client reads a fixed text. A paused call, one that
    waits for a person's input, is logged and read as a fixed text too,
    not refused: the server has nobody to ask and no way to resume it.
    Any other ToolInvocationError is shown as it is, refused when its kind
    is a refusal, a spent external budget among them; any other fairlib
    error is shown as it is. Any other raise is a defect in the executor,
    logged once with its traceback and shown as ToolInvocationError.wrap
    renders it.
    """
    quoted = bounded(name, MAX_QUOTED_KEY_CHARS)
    if exact_isinstance(exc, (ConfigurationError, AuthorizationDeniedError)):
        logger.warning(
            "MCP call to tool %r was refused by the security configuration: %s",
            quoted,
            exception_text(exc),
        )
        return _SECURITY_REFUSAL_TEXT, True
    if exact_isinstance(exc, ToolInvocationError):
        failure = cast(ToolInvocationError, exc)
        if failure.kind is ToolInvocationError.Kind.PAUSED:
            logger.warning(
                "MCP call to tool %r needs a person's input, which this server "
                "cannot ask for; the call fails.",
                quoted,
            )
            return (
                f"The call to tool '{quoted}' needs a person's input, and this "
                f"server cannot ask for it.",
                False,
            )
        return exception_text(exc), failure.refused
    if exact_isinstance(exc, FairlibError):
        return exception_text(exc), False
    logger.error(
        "The executor raised an untyped %s for MCP tool %r; the call fails with "
        "its text.",
        exception_type_name(exc),
        quoted,
        exc_info=exc,
    )
    return exception_text(ToolInvocationError.wrap(name, exc)), False


def _tool_error(detail: str, refused: bool) -> "CallToolResult":
    """The protocol's tool error for a failed call, its text bounded, marked when refused."""
    text = bounded(detail, _ERROR_TEXT_CHARS)
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        isError=True,
        _meta={MCP_REFUSED_META_KEY: True} if refused else None,
    )
