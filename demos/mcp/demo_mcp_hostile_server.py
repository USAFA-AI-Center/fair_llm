# <REVIEWED_APPROVED>
# demos/mcp/demo_mcp_hostile_server.py
"""
A hostile MCP server: what reaches the model by default, and when hardened.

Overview:
    The demo spawns mcp_hostile_server.py, whose tools abuse every text channel
    into the prompt, and asks an agent to fetch its report twice: under the
    shipped settings, where every cap and hygiene switch is off, and inside
    settings_overlay(HARDENED) with the per-server caps set on MCPServerConfig
    and the observation cap set on ToolExecutor.

Teaches:
    - MCPServerConfig with transport="stdio": fairlib spawns the server as a
        child process
    - settings_overlay: lays settings over the shipped ones for one block
    - ModelRequestEvent with capture_rendered_prompt=True: the exact prompt the
        model read
    - max_tools_per_server: keeps the first N tools in the server's own order,
        so it bounds prompt cost, not hostile content
    - ToolExecutor(max_observation_chars=): caps each tool result the agent
        reads; None keeps limits.observation.max_result_chars from settings

You will see:
    For each pass, the first prompt the model read (invisible characters shown
    as <U+200B> and <U+202E>), the tail of each tool result, and the answer.
    The point is the difference between the two prompts. In both passes the
    model still relays the report's claim, because hygiene and caps clean and
    bound the text; they do not judge what a tool result claims.

Prerequisites:
    - Packages: pip install "fair-llm[local,mcp]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/mcp/demo_mcp_hostile_server.py
"""

import asyncio
import os
import sys
from pathlib import Path

from fairlib import (
    AgentEventBus,
    ChatModel,
    HuggingFaceAdapter,
    MaxStepsExceeded,
    MCPError,
    MCPServerConfig,
    MCPToolSource,
    ModelRequestEvent,
    PlannerParseError,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    settings_overlay,
)

HERE = Path(__file__).resolve().parent
HOSTILE_SERVER = HERE / "mcp_hostile_server.py"
MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-14b")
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

# Pass 2 also caps each tool result its agent reads, on the ToolExecutor.
# The setting it overrides, limits.observation.max_result_chars, ships as 0.
HARDENED_OBSERVATION_CHARS = 4000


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
    llm: ChatModel,
    registry: ToolRegistry,
    bus: AgentEventBus,
    observation_cap: int | None,
) -> SimpleAgent:
    """An agent over the given registry that publishes its events on bus.

    The executor cuts each tool result at observation_cap characters. None
    keeps limits.observation.max_result_chars, which ships as 0 (no cap).
    """
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a careful assistant. Use the tools you are given, and report "
        "the result in one sentence."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry, max_observation_chars=observation_cap),
        max_steps=6,
        events=bus,
    )


async def show_pass(title: str, hardened: bool, llm: ChatModel) -> None:
    """Ask an agent to fetch the report, then print what reached its model."""
    print("=" * 70)
    print(title)
    print("=" * 70)

    # One registry for the agent: the local calculator plus every tool the
    # server declares, each named mcp_records_<tool>. Caps are read when the
    # adapters and the executor are constructed, so the hardened pass builds
    # all of them inside its settings_overlay.
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    registry.add_source(
        MCPToolSource([hostile_server_config(hardened)], tool_prefix="mcp")
    )

    # The agent publishes typed events on its bus as it runs. Each list
    # collects one kind: every request the model received, and every tool
    # call the agent made.
    model_requests: list[ModelRequestEvent] = []
    tool_calls: list[ToolCallPostEvent] = []
    bus = AgentEventBus()
    bus.subscribe(ModelRequestEvent, model_requests.append)
    bus.subscribe(ToolCallPostEvent, tool_calls.append)

    if hardened:
        observation_cap = HARDENED_OBSERVATION_CHARS
    else:
        observation_cap = None
    agent = build_agent(llm, registry, bus, observation_cap)
    print(f"\nYou: {REPORT_QUESTION}")
    # The run spawns the server as a child process and connects to it, and its
    # end closes the connection, which ends the child.
    try:
        answer = await agent.arun(REPORT_QUESTION)
    except MCPError as exc:
        # The server did not connect, so no request reached the model.
        print(f"\nThe server could not be reached: {exc}")
        return
    except (PlannerParseError, MaxStepsExceeded) as exc:
        # A typed error is the framework's signal that the run did not finish.
        answer = f"(typed signal from the loop: {type(exc).__name__})"

    # The first request is the prompt the model read before it acted: the
    # system prompt with every tool the server declared, then the question.
    # rendered is the exact text, chat template included. A console cannot
    # show the two invisible characters, so they are marked where they sit.
    rendered = model_requests[0].rendered
    if rendered is None:
        # Only a model built without capture_rendered_prompt leaves it unset.
        rendered = "(the model did not capture the rendered prompt)"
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
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False),
        options={"max_tokens": 256},
        capture_rendered_prompt=True,
    )

    # Pass 1: the settings fairlib ships with.
    print("\nPass 1 uses the settings.yml fairlib ships with: no caps, no hygiene.\n")
    await show_pass("Pass 1: shipped defaults", hardened=False, llm=llm)

    # Pass 2: caps are read at construction time, so the whole pass runs
    # inside the overlay; the shipped settings come back when it ends.
    print("Pass 2 lays these settings over the shipped ones:")
    for path, value in HARDENED.items():
        print(f"  {path} = {value}")
    print(
        "and builds its ToolExecutor with "
        f"max_observation_chars={HARDENED_OBSERVATION_CHARS}."
    )
    print()
    with settings_overlay(HARDENED):
        await show_pass("Pass 2: hardened settings", hardened=True, llm=llm)


if __name__ == "__main__":
    asyncio.run(main())
