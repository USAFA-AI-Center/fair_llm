# fairlib/modules/mcp/server/mcp_server.py
"""
MCP server that exposes fair_llm tools, prompts, and resources to external MCP
clients such as Claude Desktop. Tool calls go through the same ToolExecutor the
agent uses, so a tool behaves the same in process and over MCP.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# The mcp package is an optional dependency.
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
from fairlib.core.log import get_logger
from fairlib.modules.action.executor import ToolExecutor

logger = get_logger(__name__)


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
    messages: Tuple[Tuple[str, str], ...]
    arguments: Tuple[MCPPromptArgument, ...] = field(default_factory=tuple)

    def render(
        self, arguments: Optional[Dict[str, str]]
    ) -> Tuple[Tuple[str, str], ...]:
        """Return the messages with placeholders filled from arguments. A
        placeholder with no matching argument leaves that text unchanged."""
        values = arguments or {}
        rendered = []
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


class MCPServer:
    """
    Serves the tools in a registry, plus optional prompts and resources, over
    MCP stdio.

    Usage:
        registry = ToolRegistry()
        registry.register_tool(SafeCalculatorTool())
        bag = CapabilityBag.from_grants(tools=["safe_calculator"])
        MCPServer(registry, capability_bag=bag, name="fair_llm_tools").run()
    """

    def __init__(
        self,
        tool_registry: AbstractToolRegistry,
        name: str = "fair_llm_tools",
        version: str = "1.0.0",
        prompts: Optional[Sequence[MCPPromptSpec]] = None,
        resources: Optional[Sequence[MCPResourceSpec]] = None,
        *,
        capability_bag: Optional[Any] = None,
        allow_ungated_export: bool = False,
        security_manager: Optional[Any] = None,
    ):
        """
        Args:
            tool_registry: Registry containing the tools to expose.
            name: Server name reported to clients.
            version: Server version.
            prompts: Prompts to expose via prompts/list and prompts/get.
            resources: Resources to expose via resources/list and resources/read.
            capability_bag: Grants that gate exported tools and attach to the
                executor security manager. Required unless allow_ungated_export.
            allow_ungated_export: Explicit opt-in to export every registry tool
                without a bag (demos only).
            security_manager: Optional security manager; defaults to
                BasicSecurityManager.from_settings with the bag attached.

        Raises:
            ImportError: If the mcp library is not installed.
            ConfigurationError: If neither a bag nor ungated export is provided.
        """
        if not MCP_INSTALLED:
            raise ImportError(
                "The 'mcp' library is not installed. "
                "Please install it with `pip install mcp` to run an MCP server."
            )

        from fairlib.core.capability_bag import CapabilityBag
        from fairlib.core.config import settings
        from fairlib.core.errors import ConfigurationError
        from fairlib.modules.security.basic_security_manager import BasicSecurityManager

        if capability_bag is None and not allow_ungated_export:
            raise ConfigurationError(
                "MCPServer requires capability_bag to gate exported tools, "
                "or allow_ungated_export=True for an explicit ungated demo/opt-in."
            )
        if capability_bag is not None and not isinstance(capability_bag, CapabilityBag):
            raise ConfigurationError(
                "capability_bag must be a CapabilityBag instance when provided."
            )

        self._registry = tool_registry
        self._capability_bag = capability_bag
        if security_manager is None:
            security = BasicSecurityManager.from_settings(settings)
            if capability_bag is not None:
                security.set_capability_bag(capability_bag)
            security_manager = security
        self._executor = ToolExecutor(tool_registry, security_manager=security_manager)
        self._name = name
        self._version = version
        self._prompts: Dict[str, MCPPromptSpec] = {p.name: p for p in (prompts or [])}
        self._resources: Dict[str, MCPResourceSpec] = {
            r.uri: r for r in (resources or [])
        }
        self._server: Optional[Server] = None
        self._setup_server()

    def _setup_server(self) -> None:
        """Create the Server and register handlers. Prompt and resource handlers
        are registered only when there is something to serve, so the server
        does not advertise a capability it cannot back."""
        self._server = Server(self._name)
        self._setup_tool_handlers()
        if self._prompts:
            self._setup_prompt_handlers()
        if self._resources:
            self._setup_resource_handlers()

    def _setup_tool_handlers(self) -> None:
        @self._server.list_tools()
        async def handle_list_tools() -> List[Tool]:
            tools = self._exported_tools()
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
        ) -> Sequence[TextContent]:
            """Run the tool through ToolExecutor, which validates the arguments
            and renders the output. A ToolInvocationError is reported back to
            the client as text."""
            if name not in self._exported_tools():
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Error executing tool '{name}': tool is not granted "
                            "by the capability bag."
                        ),
                    )
                ]
            try:
                result = await self._executor.aexecute(name, arguments)
                return [TextContent(type="text", text=result)]
            except ToolInvocationError as exc:
                return [
                    TextContent(
                        type="text", text=f"Error executing tool '{name}': {exc}"
                    )
                ]

    def _exported_tools(self) -> Dict[str, Any]:
        """Return registry tools allowed by the export bag (or all when ungated)."""
        tools = self._registry.get_all_tools()
        bag = self._capability_bag
        if bag is None:
            return tools
        return {name: tool for name, tool in tools.items() if bag.allows_tool(name)}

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
                    uri=spec.uri,
                    name=spec.name,
                    description=spec.description,
                    mimeType=spec.mime_type,
                )
                for spec in self._resources.values()
            ]

        @self._server.read_resource()
        async def handle_read_resource(uri) -> str:
            spec = self._resources.get(str(uri))
            if spec is None:
                raise ToolInvocationError(
                    f"Resource '{uri}' not found.", tool_name=str(uri)
                )
            return spec.text

    def _get_input_schema(self, tool) -> Dict[str, Any]:
        """Return the JSON schema for the tool's input, generated from its
        Pydantic input_schema."""
        return tool.input_schema.model_json_schema()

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
