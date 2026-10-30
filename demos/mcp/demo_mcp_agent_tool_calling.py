# <REVIEWED_APPROVED>
"""
Local tools and MCP tools in one agent.

Overview:
    Two local file tools rooted at the demos folder and the tools of a Brave
    Search MCP server are combined into one registry. One agent answers a
    scripted query that needs both, then takes typed queries in the same
    conversation. At the end the server leaves, and the combined registry
    keeps only the local tools.

Teaches:
    - MCPToolRegistry and MCPServerConfig: connect to an MCP server and register
        its tools
    - MCPToolRegistry.get_tools_by_server: the tools one server registered
    - MCPToolRegistry.discover_tools: asks every connected server for its
        current tools again
    - MCPToolRegistry.remove_server: disconnects one server and drops its tools
    - CompositeToolRegistry: combines registries into the one an agent plans over
    - CompositeToolRegistry.add_registry, insert_registry and remove_registry:
        a registry joins at the lowest priority, at an index (0 is the highest),
        or leaves
    - MCPError: raised when the server cannot be reached

You will see:
    Each source's tools, every tool call with its full result, and the final
    answer, then the server's tools after a re-discovery and a Query prompt
    ('q' quits). After you quit, the tools left once the server is removed.

Prerequisites:
    - Packages: pip install "fair-llm[local,mcp]"
    - Hardware: a GPU with about 16 GB
    - Services: the Brave Search MCP server at http://localhost:8080/sse (set
        BRAVE_MCP_SSE_URL for another address), started with:
        docker run -d -p 8080:8080 -e BRAVE_API_KEY="YOUR_KEY" \\
          --name brave-search-mcp shoofio/brave-search-mcp-sse:latest
    - Keys: a Brave Search API key, given to the server as BRAVE_API_KEY
    - Model: qwen25-7b

Run:
    python demos/mcp/demo_mcp_agent_tool_calling.py
"""

import asyncio
import os
import sys
from pathlib import Path

from fairlib import (
    AgentEventBus,
    CompositeToolRegistry,
    FairlibError,
    HuggingFaceAdapter,
    ListDirTool,
    MCPError,
    MCPServerConfig,
    MCPToolRegistry,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

DEFAULT_BRAVE_SSE_URL = "http://localhost:8080/sse"
SERVER_NAME = "brave-search"

# The local file tools see only the demos folder. The repository root holds
# the .env file with API keys, so it is never granted to a tool.
DEMOS_DIR = Path(__file__).resolve().parent.parent

QUERY = (
    "List the files in the mcp folder, then search the web for what the "
    "Model Context Protocol is."
)


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call: the tool, its input, and its result, whole."""
    status = "ok" if event.succeeded else "failed"
    print(f"  [{event.tool_name}] {event.tool_input} -> {status}:\n{event.observation}")


def build_local_registry() -> ToolRegistry:
    """Two local file tools, each confined to the demos folder."""
    local = ToolRegistry()
    local.register_tool(ListDirTool(DEMOS_DIR))
    local.register_tool(ReadFileTool(DEMOS_DIR))
    return local


def print_tools_by_source(
    local: ToolRegistry, brave: MCPToolRegistry, registry: CompositeToolRegistry
) -> None:
    """Print each source's tools, then the size of the one catalog."""
    print("\nTool sources feeding one agent:")
    print(f"  Local ToolRegistry (root {DEMOS_DIR}):")
    for name in local.get_all_tools():
        print(f"    - {name}")
    print(f"  MCPToolRegistry, server {SERVER_NAME} (Brave Search over SSE):")
    for name in brave.get_tools_by_server(SERVER_NAME):
        print(f"    - {name}")
    count = len(registry.get_all_tools())
    print(f"  One CompositeToolRegistry: {count} tools for the agent")


def build_agent(
    llm: HuggingFaceAdapter, registry: CompositeToolRegistry, bus: AgentEventBus
) -> SimpleAgent:
    """One conversational agent over the combined registry."""
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a research assistant with local file tools and a web search "
        "tool. Use the tools to answer, one step at a time, and report what "
        "each tool returned completely and exactly."
    )
    return SimpleAgent(
        llm,
        planner,
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        max_steps=8,
        events=bus,
    )


async def main() -> int:
    """Combine local and MCP tools in one agent, then answer queries."""
    print("=" * 70)
    print("       Local Tools + MCP Tools in One Agent")
    print("=" * 70)

    local = build_local_registry()
    # Every MCP tool is named mcp_<server>_<tool>, such as
    # mcp_brave-search_brave_web_search, so it cannot collide with a local tool.
    brave = MCPToolRegistry(tool_prefix="mcp")
    sse_url = os.environ.get("BRAVE_MCP_SSE_URL", DEFAULT_BRAVE_SSE_URL)

    # Connect to the Brave Search server. MCPError means it is not reachable.
    try:
        await brave.add_server(
            MCPServerConfig(name=SERVER_NAME, transport="sse", url=sse_url, timeout=30)
        )
    except MCPError as exc:
        print(f"\nBrave Search MCP server not reachable at {sse_url}: {exc}")
        print("This demo combines local and MCP tools, so it needs the server:")
        print(
            '  docker run -d -p 8080:8080 -e BRAVE_API_KEY="YOUR_KEY" '
            "--name brave-search-mcp shoofio/brave-search-mcp-sse:latest"
        )
        await brave.close_all()
        return 1
    print(f"\nBrave Search connected at {sse_url}")

    # From here on the MCP connection is open, finally closes it
    try:
        # The composite looks tools up in priority order, so an earlier
        # registry wins a duplicate name. add_registry appends at the lowest
        # priority, and insert_registry at index 0 puts the local tools first.
        registry = CompositeToolRegistry()
        registry.add_registry(brave)
        registry.insert_registry(0, local)
        print_tools_by_source(local, brave, registry)

        print("\nLoading LLM (Qwen2.5-7B)...")
        llm = HuggingFaceAdapter("qwen25-7b")

        bus = AgentEventBus()
        bus.subscribe(ToolCallPostEvent, on_tool_call)

        # One agent answers the scripted query and every typed one, so the
        # conversation carries over into interactive mode.
        agent = build_agent(llm, registry, bus)

        # The scripted query. arun runs the whole ReAct loop: the agent plans,
        # calls tools, reads what they return, and ends with a final answer.
        # A typed fairlib failure, such as the step cap, ends this query only.
        print(f"\n--- QUERY: {QUERY}")
        try:
            answer = await agent.arun(QUERY)
            print(f"\n--- FINAL ANSWER:\n{answer}")
        except FairlibError as exc:
            print(f"\nThe agent did not finish: {type(exc).__name__}: {exc}")

        # add_server discovered the server's tools once. A server can change
        # its tool list while it stays connected, so discover_tools asks every
        # connected server again and rebuilds its tools from the answer.
        await brave.discover_tools()
        print(f"\nRe-discovered the tools of {SERVER_NAME}:")
        for name in brave.get_tools_by_server(SERVER_NAME):
            print(f"  - {name}")

        # Interactive mode: the same agent, so it remembers the scripted query
        # and every answer since.
        print("\n" + "=" * 70)
        print("Interactive Mode - same agent, same conversation")
        print("Type your queries (or 'q' to quit)")
        print("=" * 70)
        while True:
            try:
                user_input = input("\nQuery: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\nExiting...")
                break
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                break
            try:
                answer = await agent.arun(user_input)
                print(f"\n--- FINAL ANSWER:\n{answer}")
            except FairlibError as exc:
                print(f"\nThe agent did not finish: {type(exc).__name__}: {exc}")

        # The server leaves. remove_server disconnects it and drops its tools,
        # and remove_registry takes the MCP registry out of the composite.
        await brave.remove_server(SERVER_NAME)
        registry.remove_registry(brave)
        print(f"\n{SERVER_NAME} removed. The tools left for the agent:")
        for name in registry.get_all_tools():
            print(f"  - {name}")
        return 0
    finally:
        print("\nClosing MCP connections...")
        await brave.close_all()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
