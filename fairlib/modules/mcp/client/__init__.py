# <NOT_REVIEWED>
# fairlib/modules/mcp/client/__init__.py
"""Client-side MCP components: connect to external servers and wrap their tools."""

from .mcp_client import MCPClient
from .mcp_tool_adapter import MCPToolAdapter
from .mcp_tool_registry import MCPToolRegistry

__all__ = ["MCPClient", "MCPToolAdapter", "MCPToolRegistry"]
