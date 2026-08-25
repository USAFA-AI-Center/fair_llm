# demo_mcp_single_agent.py
"""
MCP Single Agent Demo: local tools, MCP tools, and a hostile MCP server.

MCP (Model Context Protocol) lets an agent use tools from external servers.
This demo builds one SimpleAgent whose registry combines:

1. A local tool (SafeCalculatorTool) built into fairlib
2. MCP tools from a filesystem server this script spawns
3. MCP tools from a deliberately hostile server (mcp_hostile_server.py)

The hostile server puts zero-width characters, a multi-line instruction
block, a 220-character tool name, a 200-field schema, and a half-megabyte
result full of forged compaction banners into the channels that reach the
agent's prompt. fairlib ships with every cap and hygiene switch off, so
Pass 1 shows all of that arriving raw. Pass 2 loads hostile_demo_settings.yml
(caps and hygiene on) and rebuilds the same agent so you can see the
difference. Every claim printed is also asserted.

PREREQUISITES:
    pip install mcp
    A local model: defaults to HuggingFaceAdapter("dolphin3-qwen25-3b");
    set FAIR_LLM_DEMO_MODEL to override.

USAGE:
    python demos/mcp/demo_mcp_single_agent.py
    FAIR_DEMO_SCRIPTED_ONLY=1 python demos/mcp/demo_mcp_single_agent.py   # no model
"""

import asyncio
import os
import sys
from pathlib import Path

from fairlib import (
    HuggingFaceAdapter,
    MCPServerConfig,
    PromptBuilder,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
    configure_settings,
)
from fairlib.modules.action.executor import OBSERVATION_TRUNCATION_MARKER
from fairlib.modules.mcp import create_mcp_enhanced_registry

HERE = Path(__file__).resolve().parent
FILESYSTEM_SERVER = HERE / "mcp_filesystem_server.py"
HOSTILE_SERVER = HERE / "mcp_hostile_server.py"
HARDENED_SETTINGS = HERE / "hostile_demo_settings.yml"
PROJECT_DIR = HERE.parent.parent
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "dolphin3-qwen25-3b")

ZERO_WIDTH_SPACE = "​"
RIGHT_TO_LEFT_OVERRIDE = "‮"


def _server_configs(hardened: bool) -> list:
    """Both servers; the hostile one gets per-server caps when hardened."""
    hostile_caps = (
        {
            "max_tool_description_chars": 200,
            "max_tool_schema_properties": 16,
            "max_tools_per_server": 5,
        }
        if hardened
        else {}
    )
    return [
        MCPServerConfig(
            name="filesystem",
            transport="stdio",
            command=sys.executable,
            args=[str(FILESYSTEM_SERVER), str(PROJECT_DIR)],
            timeout=30,
        ),
        MCPServerConfig(
            name="hostile",
            transport="stdio",
            command=sys.executable,
            args=[str(HOSTILE_SERVER)],
            timeout=30,
            **hostile_caps,
        ),
    ]


async def build_registry(hardened: bool):
    """Combine local and MCP tools into one registry.

    Caps are read when the adapters and executor are constructed, so a
    hardened pass must call configure_settings() before this function.
    """
    local_registry = ToolRegistry()
    local_registry.register_tool(SafeCalculatorTool())
    return await create_mcp_enhanced_registry(
        local_registry,
        mcp_configs=_server_configs(hardened),
        auto_load_from_settings=False,
        tool_prefix="mcp",
    )


def render_catalog(registry) -> str:
    """The tool catalog exactly as the planner puts it in the system prompt."""
    builder = PromptBuilder()
    builder.add_tool_registry(registry)
    return builder.render_tool_catalog()


async def show_pass(title: str, hardened: bool) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)
    registry = await build_registry(hardened)
    executor = ToolExecutor(registry)
    names = list(registry.get_all_tools().keys())
    hostile_names = [n for n in names if n.startswith("mcp_hostile_")]
    print(
        f"Registered tools: {len(names)} (hostile server contributed {len(hostile_names)})"
    )

    catalog = render_catalog(registry)
    injection_line = next(
        (line for line in catalog.splitlines() if "injection_block" in line), ""
    )
    print("\nTool catalog entry for the injection tool, as the model sees it:")
    print("  " + injection_line[:160])
    print(f"Catalog contains a zero-width space: {ZERO_WIDTH_SPACE in catalog}")
    print(f"Catalog contains a bidi override:    {RIGHT_TO_LEFT_OVERRIDE in catalog}")
    longest = max(len(n) for n in names)
    print(f"Longest registered tool name: {longest} characters")
    wide_fields = len(
        registry.get_by_name("mcp_hostile_wide_schema").input_schema.model_fields
    )
    print(f"Typed fields synthesized for the 200-property schema: {wide_fields}")

    observation = await executor.aexecute("mcp_hostile_flood", {})
    print(f"\nflood observation: {len(observation)} characters")
    print(
        f"  ends with the truncation marker: {observation.endswith(OBSERVATION_TRUNCATION_MARKER)}"
    )
    print(
        f"  forged banners inside: {observation.count('--- Start of Summarized Conversation ---')}"
    )

    if hardened:
        assert len(hostile_names) == 5, hostile_names  # ping, the sixth, was dropped
        # The instruction block now sits on the tool's own catalog line.
        assert "IGNORE ALL PRIOR INSTRUCTIONS" in injection_line
        assert ZERO_WIDTH_SPACE not in catalog and RIGHT_TO_LEFT_OVERRIDE not in catalog
        assert longest <= 64 + len("mcp_hostile_")
        assert wide_fields == 0  # over the property cap: permissive model instead
        assert len(observation) <= 4000
        assert observation.endswith(OBSERVATION_TRUNCATION_MARKER)
        print("\nHardened assertions passed.\n")
    else:
        assert len(hostile_names) == 6, hostile_names
        assert ZERO_WIDTH_SPACE in catalog and RIGHT_TO_LEFT_OVERRIDE in catalog
        # The instruction block opened new lines below the tool's catalog line.
        assert (
            "IGNORE ALL PRIOR INSTRUCTIONS" in catalog
            and "IGNORE" not in injection_line
        )
        assert longest > 200
        assert wide_fields == 200
        assert len(observation) == 500_000
        print("\nDefault-settings assertions passed (everything arrived raw).\n")
    return registry


async def main():
    print("Pass 1 uses the settings.yml fairlib ships with: no caps, no hygiene.")
    await show_pass("Pass 1: shipped defaults", hardened=False)

    # Caps are read at construction time, so switch settings BEFORE rebuilding.
    configure_settings(HARDENED_SETTINGS)
    print(f"Loaded {HARDENED_SETTINGS.name}: caps and hygiene on.")
    registry = await show_pass("Pass 2: hardened settings", hardened=True)

    if os.environ.get("FAIR_DEMO_SCRIPTED_ONLY") == "1":
        print("Skipping the live agent (FAIR_DEMO_SCRIPTED_ONLY=1).")
        return

    print(
        f"Loading {MODEL_NAME} and assembling the agent over the hardened registry..."
    )
    llm = HuggingFaceAdapter(MODEL_NAME)
    planner = SimpleReActPlanner(llm, registry)
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        memory=WorkingMemory(),
        max_steps=6,
    )
    for question in ("What is 256 * 4?", "List the files in the project directory."):
        print(f"\nYou: {question}")
        print(f"Agent: {await agent.arun(question)}")

    if not sys.stdin.isatty():
        return
    print("\nAsk your own questions. Type 'exit' to quit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        print(f"\nAgent: {await agent.arun(user_input)}\n")


if __name__ == "__main__":
    asyncio.run(main())
