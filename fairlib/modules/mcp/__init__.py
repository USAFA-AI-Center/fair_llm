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
    MCPServer(ToolExecutor(registry, security_manager)).run()
"""
