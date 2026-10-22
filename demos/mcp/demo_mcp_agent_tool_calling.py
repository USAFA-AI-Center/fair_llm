# <REVIEWED_APPROVED>
# demo_mcp_agent_tool_calling.py
"""
Local tools and MCP tools in one agent.

A ToolRegistry holds two local file tools rooted at the demos folder. An
MCPToolRegistry holds the tools a Brave Search MCP server declares. A
CompositeToolRegistry combines the two, and one agent plans over the result.
The planner, the executor, and the tool catalog the model reads treat every
tool alike: each description is generated from the tool's schema, local and
MCP alike, so the agent needs no hand-written examples for either source.

One query needs both sources: list a folder with a local tool, then search
the web with an MCP tool. Every tool call is printed as it returns, so the
answer can be checked against what each tool sent back.

The agent is built once. The scripted query and every query typed after it
go to that one agent, whose memory holds the whole conversation, so a typed
follow-up can refer to an earlier answer.

Architecture:

    +---------------------------+     +----------------------------+
    | ToolRegistry (local)      |     | MCPToolRegistry (brave)    |
    |   list_dir, read_file     |     |   Brave Search over SSE    |
    |   rooted at demos/        |     |   (Docker container)       |
    +-------------+-------------+     +-------------+--------------+
                  |                                 |
                  +----------------+----------------+
                                   |
                     +-------------v--------------+
                     |   CompositeToolRegistry    |
                     +-------------+--------------+
                                   |
                     +-------------v--------------+
                     |  SimpleAgent (ReAct loop)  |
                     |  planner + executor        |
                     +-------------+--------------+
                                   |
                     +-------------v--------------+
                     |        Final answer        |
                     +----------------------------+

Prerequisites:

1. pip install "fair-llm[mcp,local]"
2. Start the Brave Search MCP server:
   docker run -d -p 8080:8080 -e BRAVE_API_KEY="YOUR_KEY" \\
     --name brave-search-mcp shoofio/brave-search-mcp-sse:latest

Set BRAVE_MCP_SSE_URL to reach the server somewhere other than
http://localhost:8080/sse.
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
    ReadFileTool,
    RoleDefinition,
    SimpleAgent,
    SimpleReActPlanner,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

DEFAULT_BRAVE_SSE_URL = "http://localhost:8080/sse"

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
    print("  MCPToolRegistry (Brave Search over SSE):")
    for name in brave.get_all_tools():
        print(f"    - {name}")
    count = len(registry.get_all_tools())
    print(f"  One CompositeToolRegistry: {count} tools for the agent")


def build_agent(
    llm: HuggingFaceAdapter, registry: CompositeToolRegistry, bus: AgentEventBus
) -> SimpleAgent:
    """One conversational agent over the combined registry.

    The agent is stateful, so its WorkingMemory keeps every query, tool call,
    and answer from one run to the next.
    """
    planner = SimpleReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a research assistant with local file tools and a web search "
        "tool. Use the tools to answer, one step at a time, and report what "
        "each tool returned completely and exactly."
    )
    return SimpleAgent(
        llm,
        planner,
        ToolExecutor(registry),
        WorkingMemory(),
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
            MCPServerConfig(
                name="brave-search", transport="sse", url=sse_url, timeout=30
            )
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
        registry = CompositeToolRegistry([local, brave])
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
        return 0
    finally:
        print("\nClosing MCP connections...")
        await brave.close_all()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
