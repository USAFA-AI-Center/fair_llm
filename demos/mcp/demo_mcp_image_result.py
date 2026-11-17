# demos/mcp/demo_mcp_image_result.py
"""
Let an MCP server's image reach a vision model as media, not as text.

Overview:
    chart_mcp_server.py serves one tool, sales_chart, which answers a caption
    and a PNG bar chart. The demo spawns it through a stdio MCPServerConfig
    that declares output_media, so the chart reaches the model as an image
    after the observation's text, which names it. A vision model answers a
    question only the pixels hold. The same tools on a text-only model are
    refused, typed, before any model call.

Teaches:
    - MCPServerConfig(output_media=): the media types of a server's image and
        audio results that reach the model; anything else reaches it as a line
        naming its type and size
    - AbstractTool.output_media: the declaration the MCP tool carries, which
        an agent holds to its model's input_media before any model call
    - The observation's text names each block that follows it

You will see:
    The observation the model read, its last line naming the attached PNG, and
    the agent's answer about the tallest bar. Then the typed refusal of the
    text-only model.

Prerequisites:
    - Packages: pip install "fair-llm[mcp]" (run from a source checkout: the
        demo spawns chart_mcp_server.py from beside it)
    - Services: Ollama on localhost:11434
    - Model: qwen3-vl-instruct-16k; set FAIR_LLM_DEMO_VLM to override

Run:
    python demos/mcp/demo_mcp_image_result.py
"""

import asyncio
import os
import sys
from pathlib import Path

from fairlib import (
    ChatModel,
    ConfigurationError,
    MCPServerConfig,
    MCPToolSource,
    OllamaAdapter,
    ReActPlanner,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
)

HERE = Path(__file__).resolve().parent
CHART_SERVER = HERE / "chart_mcp_server.py"
MODEL_NAME = os.getenv("FAIR_LLM_DEMO_VLM", "qwen3-vl-instruct-16k")
REQUEST = "Look at the sales chart and tell me which quarter had the highest sales."


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the observation text the model read."""
    print(f"  [{event.tool_name}] observation:\n{event.observation}")


def build_agent(llm: ChatModel, registry: ToolRegistry) -> SimpleAgent:
    """An agent over llm that plans with the registry's tools."""
    return SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        max_steps=4,
    )


async def main() -> None:
    print(f"Model: {MODEL_NAME} via Ollama\n")
    server = MCPServerConfig(
        name="charts",
        transport="stdio",
        command=sys.executable,
        args=[str(CHART_SERVER)],
        output_media=frozenset({"image/png"}),
    )
    source = MCPToolSource([server], tool_prefix="mcp")
    registry = ToolRegistry()
    registry.add_source(source)
    # A source no block holds connects at the start of each run and closes at
    # its end. Holding it keeps one chart server process for both agents below.
    async with source:
        vision = ChatModel(
            OllamaAdapter(model_name=MODEL_NAME, vision=True),
            options={"temperature": 0.0},
        )
        agent = build_agent(vision, registry)
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)
        print(f"Request: {REQUEST}")
        answer = await agent.arun(REQUEST)
        print(f"Answer: {answer}\n")

        print("The same tools on a text-only model, refused before any model call:")
        text_only = ChatModel(OllamaAdapter(model_name=MODEL_NAME, vision=False))
        try:
            await build_agent(text_only, registry).arun(REQUEST)
        except ConfigurationError as exc:
            print(f"  typed refusal: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
