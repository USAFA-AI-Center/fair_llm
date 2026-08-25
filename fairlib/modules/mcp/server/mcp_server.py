# fairlib/modules/mcp/server/mcp_server.py
"""
MCP Server that exposes fair_llm tools, prompts, and resources to external MCP clients.

Allows tools to be used by Claude Desktop and other MCP clients. A fair_llm MCP
server is a full citizen of the protocol: beyond tools it can also expose
prompts and resources, the two other primitives an external client consumes.
Tool execution is delegated to the same ToolExecutor seam the agent uses, so a
tool behaves identically whether an agent calls it in process or an external
client calls it over MCP.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guard for optional dependency
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import (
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
    GetPromptResult = None
    Prompt = None
    PromptArgument = None
    PromptMessage = None
    Resource = None
    TextContent = None
    Tool = None

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.modules.action.executor import ToolExecutor
from fairlib.core.log import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class MCPPromptArgument:
    """One argument a prompt accepts, advertised to the client."""
    name: str
    description: str = ""
    required: bool = False


@dataclass(frozen=True)
class MCPPromptSpec:
    """A prompt the server exposes.

    messages is a sequence of (role, text) pairs, where role is "user" or
    "assistant". Each text may contain {name} placeholders that are filled
    from the arguments the client passes to prompts/get.
    """
    name: str
    description: str
    messages: Tuple[Tuple[str, str], ...]
    arguments: Tuple[MCPPromptArgument, ...] = field(default_factory=tuple)

    def render(self, arguments: Optional[Dict[str, str]]) -> Tuple[Tuple[str, str], ...]:
        """Return the messages with placeholders filled from arguments."""
        values = arguments or {}
        rendered = []
        for role, text in self.messages:
            try:
                rendered.append((role, text.format(**values)))
            except (KeyError, IndexError, ValueError):
                # A placeholder with no matching argument leaves the text as-is
                # rather than failing the whole prompt.
                rendered.append((role, text))
        return tuple(rendered)


@dataclass(frozen=True)
class MCPResourceSpec:
    """A text resource the server exposes.

    uri must include a scheme (for example "fairlib://policy/grading"), as the
    MCP protocol identifies a resource by its URI.
    """
    uri: str
    name: str
    text: str
    description: str = ""
    mime_type: str = "text/plain"


class MCPServer:
    """
    Exposes fair_llm tools, prompts, and resources as an MCP server.

    This allows external MCP clients (like Claude Desktop) to use fair_llm
    tools, fetch fair_llm prompts, and read fair_llm resources via the MCP
    protocol.

    Usage:
        from fairlib import ToolRegistry, SafeCalculatorTool
        from fairlib.modules.mcp import MCPServer

        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())

        server = MCPServer(registry, name="fair_llm_tools")
        server.run()  # Blocks, runs stdio server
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
        Initialize the MCP server.

        Args:
            tool_registry: Registry containing tools to expose.
            name: Server name for MCP identification.
            version: Server version.
            prompts: Optional prompts to expose via prompts/list and prompts/get.
            resources: Optional resources to expose via resources/list and
                resources/read.

        Raises:
            ImportError: If mcp library not installed.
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
        self._prompts: Dict[str, MCPPromptSpec] = {p.name: p for p in (prompts or [])}
        self._resources: Dict[str, MCPResourceSpec] = {r.uri: r for r in (resources or [])}
        self._server: Optional[Server] = None
        self._setup_server()

    def _setup_server(self) -> None:
        """Set up the MCP server with tool, prompt, and resource handlers."""
        self._server = Server(self._name)
        self._setup_tool_handlers()
        # Prompt and resource handlers are registered only when there is
        # something to serve, so the server does not advertise a capability it
        # cannot back.
        if self._prompts:
            self._setup_prompt_handlers()
        if self._resources:
            self._setup_resource_handlers()

    def _setup_tool_handlers(self) -> None:
        @self._server.list_tools()
        async def handle_list_tools() -> List[Tool]:
            """Handler for tools/list request."""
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
        async def handle_call_tool(name: str, arguments: Dict[str, Any]) -> Sequence[TextContent]:
            """Handler for tools/call request.

            Delegates to the ToolExecutor, which normalizes the arguments into the
            tool's input schema, runs the tool, and renders its output. A
            failure arrives as a typed ToolInvocationError and is reported back
            to the client as text.
            """
            try:
                result = await self._executor.aexecute(name, arguments)
                return [TextContent(type="text", text=result)]
            except ToolInvocationError as exc:
                return [TextContent(type="text", text=f"Error executing tool '{name}': {exc}")]

    def _setup_prompt_handlers(self) -> None:
        @self._server.list_prompts()
        async def handle_list_prompts() -> List[Prompt]:
            """Handler for prompts/list request."""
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
        async def handle_get_prompt(name: str, arguments: Optional[Dict[str, str]]) -> GetPromptResult:
            """Handler for prompts/get request."""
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
            """Handler for resources/list request."""
            return [
                Resource(
                    uri=spec.uri,
                    name=spec.name,
                    description=spec.description,
                    mimeType=spec.mime_type,
                )
                for spec in self._resources.values()
            ]

        @self._server.read_resource()
        async def handle_read_resource(uri) -> str:
            """Handler for resources/read request. Returns the resource text."""
            spec = self._resources.get(str(uri))
            if spec is None:
                raise ToolInvocationError(f"Resource '{uri}' not found.", tool_name=str(uri))
            return spec.text

    def _get_input_schema(self, tool) -> Dict[str, Any]:
        """
        Get the JSON schema for a tool's input from its Pydantic input schema.

        Every tool declares input_schema as a Pydantic model, so the JSON
        schema the MCP client needs is generated directly from it.
        """
        return tool.input_schema.model_json_schema()

    def run(self) -> None:
        """
        Run the MCP server (blocking).

        This starts the stdio server and blocks until terminated.
        Typically used as the main entry point for a server script.
        """
        logger.info(f"Starting MCP server '{self._name}'...")
        asyncio.run(self.arun())

    async def arun(self) -> None:
        """
        Run the MCP server asynchronously.

        Use this if you need to run the server within an existing
        async application.
        """
        async with stdio_server() as (read_stream, write_stream):
            init_options = self._server.create_initialization_options()
            await self._server.run(
                read_stream,
                write_stream,
                init_options
            )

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
