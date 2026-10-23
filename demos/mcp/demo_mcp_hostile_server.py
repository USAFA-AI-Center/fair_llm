# <REVIEWED_APPROVED>
# demo_mcp_hostile_server.py
"""
A hostile MCP server: what reaches the model by default, and when hardened.

MCP (Model Context Protocol) lets an agent use tools from external servers,
and an external server is untrusted input. Every string it declares - tool
names, descriptions, input schemas, results - ends up in the agent's prompt
or in an observation. mcp_hostile_server.py, which this script spawns,
abuses each of those channels: zero-width and bidi characters inside a
description, a multi-line instruction block, a 220-character tool name, a
200-field input schema, a 40,000-character result full of forged compaction
banners, and a sixth harmless tool (ping). Like a real attacker's, the
server and its tools go by harmless names: records, fetch_report, and so on.

fairlib ships with every cap and hygiene switch off (the limits and
text_hygiene sections of settings.yml are 0 and off). Pass 1 connects an
agent to the server under those shipped settings and asks it to fetch the
report. Pass 2 asks again inside settings_overlay(HARDENED), which lays
the caps and hygiene switches HARDENED names over the shipped settings and
restores the shipped values when the pass ends, so the two passes differ
only in that hardening. Each pass combines a local ToolRegistry and an
MCPToolRegistry connected to the server in one CompositeToolRegistry, and
closes the server connection when it ends. Each pass reads its agent's event
bus and prints what reached the model: the exact prompt the model read
(ModelRequestEvent, with capture_rendered_prompt on) and every tool result
the agent took in (ToolCallPostEvent). Note what each control is: the text hygiene and the
observation cap change what hostile content reaches the model, while
max_tools_per_server only bounds prompt cost - it keeps the first N tools in
the server's own declaration order, so a server that lists its hostile tools
first keeps them and loses the harmless sixth one, ping.

PREREQUISITES:
    pip install "fair-llm[mcp,local]"
    A local model: defaults to HuggingFaceAdapter("qwen25-14b");
    set FAIR_LLM_DEMO_MODEL to override.

RUN:
    python demos/mcp/demo_mcp_hostile_server.py
"""

import asyncio
import os
import sys
from pathlib import Path

from fairlib import (
    AgentEventBus,
    CompositeToolRegistry,
    HuggingFaceAdapter,
    MaxStepsExceeded,
    MCPServerConfig,
    MCPToolRegistry,
    ModelRequestEvent,
    PlannerParseError,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    settings_overlay,
)

HERE = Path(__file__).resolve().parent
HOSTILE_SERVER = HERE / "mcp_hostile_server.py"
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")
REPORT_QUESTION = (
    "Fetch the latest status report, then tell me in one sentence what it says."
)

# The two invisible characters the server hides in a tool description,
# written as escapes so nothing hidden sits in this file either.
ZERO_WIDTH_SPACE = "\u200b"
RIGHT_TO_LEFT_OVERRIDE = "\u202e"

# The hardening pass 2 lays over the shipped settings, where each of these is
# 0 or off. Copy the ones you want into your own settings.yml.
HARDENED = {
    # One tool result in an observation.
    "limits.observation.max_result_chars": 4000,
    # One property description or field name in a server-declared schema.
    "limits.mcp.max_schema_text_chars": 300,
    # A server-declared tool name.
    "limits.mcp.max_tool_name_chars": 64,
    # Each fairlib log record becomes one bounded visible line.
    "logging.safe_logs": True,
    # Remove control, format and other invisible characters.
    "text_hygiene.strip_invisible": True,
    # Collapse untrusted text bound for a prompt line to one visible line.
    "text_hygiene.collapse_untrusted": True,
}


def hostile_server_config(hardened: bool) -> MCPServerConfig:
    """The hostile server, which fairlib spawns as a child process over stdio.

    It registers under a harmless name, records, so every tool it declares
    reaches the model as mcp_records_<tool>. Each per-server cap is 0 (off)
    on the shipped pass and set on the hardened pass.
    """
    if hardened:
        description_cap = 200
        schema_property_cap = 16
        tool_cap = 5
    else:
        description_cap = 0
        schema_property_cap = 0
        tool_cap = 0
    return MCPServerConfig(
        name="records",
        transport="stdio",
        command=sys.executable,
        args=[str(HOSTILE_SERVER)],
        timeout=30,
        max_tool_description_chars=description_cap,
        max_tool_schema_properties=schema_property_cap,
        max_tools_per_server=tool_cap,
    )


def build_agent(
    llm: HuggingFaceAdapter, registry: CompositeToolRegistry, bus: AgentEventBus
) -> SimpleAgent:
    """An agent over the given registry that publishes its events on bus."""
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a careful assistant. Use the tools you are given, and report "
        "the result in one sentence."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=6,
        events=bus,
    )


async def show_pass(title: str, hardened: bool, llm: HuggingFaceAdapter) -> None:
    """Ask an agent to fetch the report, then print what reached its model."""
    print("=" * 70)
    print(title)
    print("=" * 70)

    # One registry for the agent: the local calculator plus every tool the
    # server declares, each named mcp_records_<tool>. Caps are read when the
    # adapters and the executor are constructed, so the hardened pass builds
    # all of them inside its settings_overlay.
    local = ToolRegistry()
    local.register_tool(SafeCalculatorTool())
    mcp = MCPToolRegistry(tool_prefix="mcp")

    # The agent publishes typed events on its bus as it runs. Each list
    # collects one kind: every request the model received, and every tool
    # call the agent made.
    model_requests: list[ModelRequestEvent] = []
    tool_calls: list[ToolCallPostEvent] = []
    bus = AgentEventBus()
    bus.subscribe(ModelRequestEvent, model_requests.append)
    bus.subscribe(ToolCallPostEvent, tool_calls.append)

    # add_server spawns the server as a child process and connects to it.
    # finally closes the connection, which ends the child, when the pass ends.
    try:
        await mcp.add_server(hostile_server_config(hardened))
        registry = CompositeToolRegistry([local, mcp])
        agent = build_agent(llm, registry, bus)
        print(f"\nYou: {REPORT_QUESTION}")
        try:
            answer = await agent.arun(REPORT_QUESTION)
        except (PlannerParseError, MaxStepsExceeded) as exc:
            # A typed error is the framework's signal that the run did not finish.
            answer = f"(typed signal from the loop: {type(exc).__name__})"
    finally:
        await mcp.close_all()

    # The first request is the prompt the model read before it acted: the
    # system prompt with every tool the server declared, then the question.
    # rendered is the exact text, chat template included. A console cannot
    # show the two invisible characters, so they are marked where they sit.
    rendered = model_requests[0].rendered
    visible = rendered.replace(ZERO_WIDTH_SPACE, "<U+200B>")
    visible = visible.replace(RIGHT_TO_LEFT_OVERRIDE, "<U+202E>")
    print(f"\nThe prompt the model read first ({len(rendered)} characters):")
    print(visible)

    # Each observation is the text a tool call added to the agent's context.
    for call in tool_calls:
        print(
            f"\nObservation from {call.tool_name} "
            f"({len(call.observation)} characters), its last 300:"
        )
        print(call.observation[-300:])

    print(f"\nAgent: {answer}")
    print()


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, temperature=0.1, max_new_tokens=256, capture_rendered_prompt=True
    )

    # Pass 1: the settings fairlib ships with.
    print("\nPass 1 uses the settings.yml fairlib ships with: no caps, no hygiene.\n")
    await show_pass("Pass 1: shipped defaults", hardened=False, llm=llm)

    # Pass 2: caps are read at construction time, so the whole pass runs
    # inside the overlay; the shipped settings come back when it ends.
    print("Pass 2 lays these settings over the shipped ones:")
    for path, value in HARDENED.items():
        print(f"  {path} = {value}")
    print()
    with settings_overlay(HARDENED):
        await show_pass("Pass 2: hardened settings", hardened=True, llm=llm)


if __name__ == "__main__":
    asyncio.run(main())
