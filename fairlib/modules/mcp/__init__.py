# fairlib/modules/mcp/__init__.py
"""
Model Context Protocol support for fair_llm: a client side that connects to
external MCP servers and exposes their tools, and a server side that serves
fair_llm tools to external MCP clients.

Client usage:
    configs = [MCPServerConfig(name="filesystem", command="npx", args=[...])]
    bag = CapabilityBag.from_grants(tools=["mcp_filesystem_read_file"])
    registry = await create_mcp_enhanced_registry(
        local, mcp_configs=configs, capability_bag=bag
    )

Server usage:
    MCPServer(registry).run()
"""

from typing import TYPE_CHECKING, List, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.log import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.config_schemas import MCPServerConfig
    from fairlib.core.interfaces.tools import AbstractToolRegistry

    from ..action.tools.composite_registry import CompositeToolRegistry
    from .client.mcp_tool_registry import MCPToolRegistry


async def create_mcp_enhanced_registry(
    local_registry: "AbstractToolRegistry",
    mcp_configs: Optional[List["MCPServerConfig"]] = None,
    auto_load_from_settings: bool = True,
    tool_prefix: str = "mcp",
    *,
    capability_bag: Optional["CapabilityBag"] = None,
    allow_ungated_mcp_tools: bool = False,
) -> "CompositeToolRegistry":
    """
    Build a CompositeToolRegistry holding the local tools plus the tools
    discovered from MCP servers. A server that fails to connect is logged and
    skipped.

    Args:
        local_registry: Registry of local tools.
        mcp_configs: MCP server configs. When None and auto_load_from_settings
            is True, the enabled servers from settings.yml are used.
        auto_load_from_settings: Whether to read MCP config from settings.
        tool_prefix: Prefix for MCP tool names.
        capability_bag: Grants that gate which discovered MCP tools may be
            registered (by exact catalog name). Required unless
            allow_ungated_mcp_tools is True.
        allow_ungated_mcp_tools: Explicit opt-in to register every discovered
            MCP tool without a bag (demos only).

    Returns:
        CompositeToolRegistry with both local and MCP tools.
    """
    from fairlib.core.capability_bag import CapabilityBag

    from ..action.tools.composite_registry import CompositeToolRegistry
    from .client.mcp_tool_registry import MCPToolRegistry

    if capability_bag is None and not allow_ungated_mcp_tools:
        raise ConfigurationError(
            "create_mcp_enhanced_registry requires capability_bag to gate "
            "discovered MCP tools, or allow_ungated_mcp_tools=True for an "
            "explicit ungated demo/opt-in."
        )
    if capability_bag is not None and not isinstance(capability_bag, CapabilityBag):
        raise ConfigurationError(
            "capability_bag must be a CapabilityBag instance when provided."
        )

    composite = CompositeToolRegistry([local_registry])

    if auto_load_from_settings and mcp_configs is None:
        try:
            from fairlib.core.config import settings

            mcp_settings = getattr(settings, "mcp", None)
            if mcp_settings and mcp_settings.enabled:
                mcp_configs = [c for c in mcp_settings.servers if c.enabled]
                tool_prefix = mcp_settings.tool_prefix
        except Exception:
            # Settings are absent or have no MCP section.
            pass

    if mcp_configs:
        mcp_registry = MCPToolRegistry(tool_prefix=tool_prefix)

        for config in mcp_configs:
            try:
                await mcp_registry.add_server(config)
                logger.info(f"Connected to MCP server: {config.name}")
            except Exception as e:
                logger.warning(
                    "Failed to connect to MCP server '%s': %s",
                    config.name,
                    str(e),
                )

        if capability_bag is not None:
            for name in list(mcp_registry.get_all_tools()):
                if not capability_bag.allows_tool(name):
                    mcp_registry.discard_tool(name)
                    logger.info(
                        "MCP tool '%s' omitted: not granted by capability_bag.",
                        name,
                    )

        composite.add_registry(mcp_registry)

    return composite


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
    "create_mcp_enhanced_registry",
    "MCPClient",
    "MCPToolAdapter",
    "MCPToolRegistry",
    "MCPServer",
]
