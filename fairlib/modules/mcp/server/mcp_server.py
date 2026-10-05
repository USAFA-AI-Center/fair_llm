# fairlib/modules/mcp/server/mcp_server.py
"""
MCP server that exposes fair_llm tools, prompts, and resources to external MCP
clients such as Claude Desktop. Tool calls go through the same ToolExecutor the
agent uses, so a tool behaves the same in process and over MCP.
"""

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import AnyUrl, ValidationError

# The mcp package is an optional dependency.
if TYPE_CHECKING:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import (
        CallToolResult,
        GetPromptResult,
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
        from mcp.server.stdio import stdio_server
        from mcp.types import (
            CallToolResult,
            GetPromptResult,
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
        stdio_server = None
        CallToolResult = None
        GetPromptResult = None
        Prompt = None
        PromptArgument = None
        PromptMessage = None
        Resource = None
        TextContent = None
        Tool = None

from fairlib.core.errors import ConfigurationError, FairlibError, ToolInvocationError
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.limits import bounded, exception_text
from fairlib.core.log import get_logger
from fairlib.core.tool_input_schema import input_json_schema
from fairlib.modules.action.executor import ToolExecutor

logger = get_logger(__name__)

# A failed call's text returns to the client, which may have sent a large
# input that the error message echoes, so it is cut to this many characters.
_ERROR_TEXT_CHARS = 4000

# The two roles MCP allows on a prompt message.
_PromptRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class MCPPromptArgument:
    """One argument a prompt accepts, advertised to the client."""

    name: str
    description: str = ""
    required: bool = False


@dataclass(frozen=True)
class MCPPromptSpec:
    """A prompt the server exposes. messages holds (role, text) pairs with role
    "user" or "assistant"; each text may contain {name} placeholders filled
    from the arguments the client passes to prompts/get."""

    name: str
    description: str
    messages: Tuple[Tuple[_PromptRole, str], ...]
    arguments: Tuple[MCPPromptArgument, ...] = field(default_factory=tuple)

    def render(
        self, arguments: Optional[Dict[str, str]]
    ) -> Tuple[Tuple[_PromptRole, str], ...]:
        """Return the messages with placeholders filled from arguments. A
        placeholder with no matching argument leaves that text unchanged."""
        values = arguments or {}
        rendered: List[Tuple[_PromptRole, str]] = []
        for role, text in self.messages:
            try:
                rendered.append((role, text.format(**values)))
            except (KeyError, IndexError, ValueError):
                rendered.append((role, text))
        return tuple(rendered)


@dataclass(frozen=True)
class MCPResourceSpec:
    """A text resource the server exposes. uri must include a scheme, for
    example "fairlib://policy/grading", because MCP identifies a resource by
    its URI."""

    uri: str
    name: str
    text: str
    description: str = ""
    mime_type: str = "text/plain"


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
    Serves the tools in a registry, plus optional prompts and resources, over
    MCP stdio.

    Usage:
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        MCPServer(registry, name="fair_llm_tools").run()
    """

    def __init__(
        self,
        tool_registry: AbstractToolRegistry,
        name: str = "fair_llm_tools",
        version: str = "1.0.0",
        prompts: Optional[Sequence[MCPPromptSpec]] = None,
        resources: Optional[Sequence[MCPResourceSpec]] = None,
    ):
        """
        Args:
            tool_registry: Registry containing the tools to expose.
            name: Server name reported to clients.
            version: Server version.
            prompts: Prompts to expose via prompts/list and prompts/get.
            resources: Resources to expose via resources/list and resources/read.
                Each is listed and read under its URI in normalized form
                (http://example.com is http://example.com/).

        Raises:
            ImportError: If the mcp library is not installed.
            ConfigurationError: If two prompts share a name, two resources
                share a URI once normalized, or a resource URI does not parse.
        """
        if not MCP_INSTALLED:
            raise ImportError(
                "The 'mcp' library is not installed. "
                "Please install it with `pip install mcp` to run an MCP server."
            )

        self._registry = tool_registry
        self._executor = ToolExecutor(tool_registry)
        self._name = name
        self._version = version
        self._prompts = _prompts_by_name(prompts or [])
        self._resources = _resources_by_uri(resources or [])
        self._server = Server(self._name)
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
            """Run the tool through ToolExecutor, which validates the arguments
            and renders the output.

            A typed failure is returned as the protocol's tool error, a
            result with isError set, so the client reads it as a failed
            call rather than as the tool's output. Its text is bounded,
            since it can carry the client's own input back.
            """
            try:
                result = await self._executor.aexecute(name, arguments)
            except FairlibError as exc:
                text = bounded(
                    f"Error executing tool '{name}': {exception_text(exc)}",
                    _ERROR_TEXT_CHARS,
                )
                return CallToolResult(
                    content=[TextContent(type="text", text=text)], isError=True
                )
            return CallToolResult(
                content=[TextContent(type="text", text=result)], isError=False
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
                raise ToolInvocationError(f"Prompt '{name}' not found.", tool_name=name)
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
        async def handle_read_resource(uri: AnyUrl) -> str:
            # The keys are normalized URIs, and so is the one a client sends.
            spec = self._resources.get(str(uri))
            if spec is None:
                raise ToolInvocationError(
                    f"Resource '{uri}' not found.", tool_name=str(uri)
                )
            return spec.text

    def _get_input_schema(self, tool) -> Dict[str, Any]:
        """Return the JSON schema for the tool's input: its input JSON Schema
        (input_json_schema), the one the tool catalog renders and the
        executor compares a call's keys with."""
        return input_json_schema(tool.input_schema)

    def run(self) -> None:
        """Run the stdio server, blocking until terminated."""
        logger.info(f"Starting MCP server '{self._name}'...")
        asyncio.run(self.arun())

    async def arun(self) -> None:
        """Run the stdio server inside an existing event loop."""
        async with stdio_server() as (read_stream, write_stream):
            init_options = self._server.create_initialization_options()
            await self._server.run(read_stream, write_stream, init_options)

    @property
    def name(self) -> str:
        """Return the server name."""
        return self._name

    @property
    def version(self) -> str:
        """Return the server version."""
        return self._version

    @property
    def tool_count(self) -> int:
        """Return the number of tools being served."""
        return len(self._registry.get_all_tools())

    @property
    def prompt_count(self) -> int:
        """Return the number of prompts being served."""
        return len(self._prompts)

    @property
    def resource_count(self) -> int:
        """Return the number of resources being served."""
        return len(self._resources)
