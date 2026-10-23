# <NOT_REVIEWED>
# fairlib/modules/mcp/__init__.py
"""
Model Context Protocol support for fair_llm: a client side that connects to
external MCP servers and exposes their tools, and a server side that serves
fair_llm tools to external MCP clients.

Client usage:
    mcp = MCPToolRegistry(tool_prefix="mcp")
    await mcp.add_server(MCPServerConfig(name="filesystem", command="npx", args=[...]))
    registry = CompositeToolRegistry([local, mcp])
    ...
    await mcp.close_all()

Server usage:
    MCPServer(registry).run()
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client.mcp_client import MCPClient
    from .client.mcp_tool_adapter import MCPToolAdapter
    from .client.mcp_tool_registry import MCPToolRegistry
    from .server.mcp_server import MCPServer


def __getattr__(name: str):
    """Import the MCP classes lazily so the optional mcp package is only
    loaded on first use."""
    if name == "MCPClient":
        from .client.mcp_client import MCPClient

        return MCPClient
    elif name == "MCPToolAdapter":
        from .client.mcp_tool_adapter import MCPToolAdapter

        return MCPToolAdapter
    elif name == "MCPToolRegistry":
        from .client.mcp_tool_registry import MCPToolRegistry

        return MCPToolRegistry
    elif name == "MCPServer":
        from .server.mcp_server import MCPServer

        return MCPServer
    raise AttributeError(f"module 'fairlib.modules.mcp' has no attribute '{name}'")


__all__ = [
    "MCPClient",
    "MCPToolAdapter",
    "MCPToolRegistry",
    "MCPServer",
]
