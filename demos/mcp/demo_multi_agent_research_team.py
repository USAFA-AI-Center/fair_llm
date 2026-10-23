# <REVIEWED_APPROVED>
# demo_multi_agent_research_team.py
"""
FAIR-LLM Showcase: Multi-Agent Research Team (with MCP Integration).

THE RESEARCH TEAM:
    Manager (a plain SimpleAgent whose tools ARE the workers)
       delegates to:
       Researcher  (web search via MCP)
       Analyst     (mathematical calculations)
       Writer      (synthesizes findings into a report, no tools)

    The manager is not a special orchestrator class. Each worker is an
    ordinary stateless SimpleAgent wrapped in a WorkerAgentTool, and the
    manager is a plain SimpleAgent built by build_worker_manager over those
    worker tools. The manager's model reads worker roles from
    the rendered tool catalog (the WorkerAgentTool descriptions), so
    delegating a subtask is an ordinary typed tool call. Because all three
    workers here are declared SideEffect.READ_ONLY, independent
    delegations issued in one turn are dispatched concurrently by the
    side-effect-aware executor; dependent subtasks (search, then compute
    on the result, then write it up) still chain naturally across turns.

The Researcher has no search code of its own: its only tools are the ones a
Brave Search MCP server declares, reached through an MCPToolRegistry.

Every run opens with one scripted question that needs all three workers. The
Bitcoin price search and the exchange-fee calculation do not depend on each
other, so the manager can delegate both in one turn and they run
concurrently; the number of Bitcoin needs the price, and the summary needs
every figure. The interactive session follows and ends at end of input.

PREREQUISITES:
    pip install "fair-llm[mcp,local]"
    docker run -d -p 8080:8080 \\
      -e BRAVE_API_KEY="YOUR_KEY" \\
      --name brave-search-mcp \\
      shoofio/brave-search-mcp-sse:latest

    Set BRAVE_MCP_SSE_URL to reach the server somewhere other than
    http://localhost:8080/sse. Without the server the demo stops with a
    message.

RUN:
    python demos/mcp/demo_multi_agent_research_team.py
"""

import asyncio
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from fairlib import (
    OBSERVATION_MARKER_KEY,
    AbstractToolRegistry,
    AgentEventBus,
    FairlibError,
    HuggingFaceAdapter,
    MCPError,
    MCPServerConfig,
    MCPToolRegistry,
    PromptBuilder,
    ReActPlanner,
    RoleDefinition,
    SafeCalculatorTool,
    SideEffect,
    SimpleAgent,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
    has_marker,
)

DEFAULT_BRAVE_SSE_URL = "http://localhost:8080/sse"

QUERY = (
    "I have $5,000 to invest. Find the current price of Bitcoin, and "
    "separately work out what is left of the $5,000 after a 2% exchange fee. "
    "Then calculate how many Bitcoin the remainder buys, and have the writer "
    "turn the figures into a two-sentence summary."
)


def _delegation_text(tool_input: object) -> str:
    """A delegation's input as the model wrote it: the subtask alone, or its JSON object."""
    if isinstance(tool_input, dict) and set(tool_input) == {"subtask"}:
        return str(tool_input["subtask"])
    return json.dumps(tool_input, default=str)


def print_section(title: str, width: int = 70):
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width) 

def create_worker_agent(
    llm,
    registry: AbstractToolRegistry,
    max_steps: int = 5,
    role: Optional[str] = None,
):
    """
    Factory function to create a specialized worker agent.

    This function demonstrates the standard pattern for building an agent:
        1. Take the registry that holds the worker's tools (any
           AbstractToolRegistry: a ToolRegistry of local tools, or an
           MCPToolRegistry of the tools an MCP server declares)
        2. Create a Planner with the registry
        3. Create a ToolExecutor with the registry
        4. Create WorkingMemory
        5. Assemble into a SimpleAgent

    Nothing here is manager-specific: this is the same construction a
    standalone agent uses. A worker only becomes delegable when it is
    wrapped in a WorkerAgentTool (build_research_team, Step 4), and the
    manager learns what the worker is for from that wrapper's description,
    not from anything on the agent itself.

    Args:
        llm:                The language model adapter (any MAL adapter works)
        registry:           The worker's tools; an empty ToolRegistry gives it none
        max_steps:          Max reasoning steps before the agent gives up
        role:               Optional role definition for the worker's planner
    """
    planner = ReActPlanner(llm, registry)
    if role is not None:
        planner.prompt_builder.role_definition = RoleDefinition(role)

    executor = ToolExecutor(registry)

    memory = WorkingMemory()

    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=memory,
        max_steps=max_steps,
        stateless=True,  # Workers clear memory between delegations
    )


# =================================================================
# EVENT-BUS INSTRUMENTATION
# =================================================================
class DelegationReporter:
    """Bus subscriber narrating the manager's fan-out as it happens.

    A class because it carries state: per-call start times keyed by
    (step, call_index) - a turn may delegate to the same worker twice, so
    keying by tool name would collide - and the finished-delegation log
    the demo prints at the end.
    """

    def __init__(self) -> None:
        self.starts: Dict[Tuple[Optional[int], int], float] = {}
        self.log: List[str] = []

    def on_batch_scheduled(self, event: ToolBatchScheduledEvent) -> None:
        print(
            f"\n  [scheduler] step {event.step}: "
            f"{event.batch_size} delegation(s) this turn:"
        )
        for i, group in enumerate(event.groups, start=1):
            how = "PARALLEL" if group.parallel else "sequential"
            print(
                f"    group {i}: {how:10} [{group.side_effect.value}] "
                f"{', '.join(group.tool_names)}"
            )

    def on_delegation_start(self, event: ToolCallPreEvent) -> None:
        self.starts[(event.step, event.call_index)] = time.perf_counter()
        print(
            f"  [delegate] step {event.step} call {event.call_index}: "
            f"-> {event.tool_name}, subtask:\n{_delegation_text(event.tool_input)}"
        )

    def on_delegation_done(self, event: ToolCallPostEvent) -> None:
        started = self.starts.pop((event.step, event.call_index), None)
        duration = time.perf_counter() - started if started is not None else 0.0
        self.log.append(
            f"step {event.step} call {event.call_index} {event.tool_name}: "
            f"{duration:.1f}s ok={event.succeeded}"
        )
        print(
            f"  [result]   step {event.step} call {event.call_index}: "
            f"{event.tool_name} in {duration:.1f}s ->\n{event.observation}"
        )


# =================================================================
#  BUILDING THE RESEARCH TEAM
# =================================================================
def build_research_team(
    llm, brave: MCPToolRegistry
) -> Tuple[SimpleAgent, DelegationReporter]:
    """Construct a 3-worker research team behind a fan-out manager."""
    print_section("BUILDING THE RESEARCH TEAM")

    # RESEARCHER: its only tools are the Brave Search MCP tools
    researcher = create_worker_agent(llm, brave, max_steps=3)
    print("    Researcher agent ready [Brave Search via MCP]")

    # ANALYST: Uses SafeCalculatorTool for math
    analyst_tools = ToolRegistry()
    analyst_tools.register_tool(SafeCalculatorTool())
    analyst = create_worker_agent(llm, analyst_tools, max_steps=3)
    print("    Analyst agent ready [SafeCalculatorTool]")

    # WRITER: An empty registry - relies on the LLM's own writing ability
    writer = create_worker_agent(
        llm,
        ToolRegistry(),
        role=(
            "You are a writer. You write the note the request asks for from the "
            "figures and facts the request itself gives, and from nothing else."
        ),
    )
    print("    Writer agent ready [no tools, LLM only]")

    # wrap each worker as a typed tool (WorkerAgentTool)
    worker_tools = [
        WorkerAgentTool(
            researcher,
            name="researcher",
            description=(
                "Delegate a web research subtask, phrased as a complete "
                "question, to a research specialist that can search the web "
                "for current prices, statistics, news, and facts. It cannot "
                "do math and cannot write reports. It searches once and "
                "returns what it finds."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            analyst,
            name="analyst",
            description=(
                "Delegate a math subtask, phrased as a complete request with "
                "the numbers included, to an analyst whose only tool is a "
                "safe calculator. It evaluates arithmetic expressions, "
                "percentages, and conversions. It cannot search the web and "
                "cannot write reports."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            writer,
            name="writer",
            description=(
                "Delegate a writing subtask, including ALL the findings and "
                "numbers to use, to a writing specialist with no tools. It "
                "synthesizes the material you give it into a clear, organized "
                "summary or report. It cannot search and cannot calculate, so "
                "the subtask text must contain everything it needs."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
    ]
    for tool in worker_tools:
        print(f"    {tool.name}: side_effect={tool.side_effect.value}")

    # build the manager agent prompt
    manager_builder = PromptBuilder()
    manager_builder.role_definition = RoleDefinition(
        "You are the manager of a research team. Break the user's request "
        "into subtasks and delegate each one to the right worker tool. You "
        "do NOT perform tasks yourself - you coordinate the team. Delegate "
        "research to the researcher, math to the analyst, and writing to the "
        "writer. When subtasks are independent of each other, delegate them "
        "together in the same turn; when one subtask needs another's result, "
        "wait for that result before delegating the next. When all subtasks "
        "are done, combine the results into your final answer."
    )

    # define a shared event bus
    bus = AgentEventBus()
    reporter = DelegationReporter()
    bus.subscribe(ToolBatchScheduledEvent, reporter.on_batch_scheduled)
    bus.subscribe(ToolCallPreEvent, reporter.on_delegation_start)
    bus.subscribe(ToolCallPostEvent, reporter.on_delegation_done)

    # define the manager agent
    manager = build_worker_manager(
        llm,
        worker_tools,
        prompt_builder=manager_builder,
        events=bus,
        max_steps=15,
    )
    print("    Manager ready: a plain SimpleAgent whose tools are the workers.")

    return manager, reporter


# =================================================================
#  RUNNING THE TEAM
# =================================================================
async def run_scripted_question(
    manager: SimpleAgent, reporter: DelegationReporter
) -> None:
    """Ask the team the scripted question and show how it was answered.

    The price search and the fee calculation are independent of each other,
    so the manager can delegate both in one turn and the executor runs them
    in parallel. The number of Bitcoin needs the price and the summary needs
    every figure, so those should delegated in later turns.
    """
    print_section("SCRIPTED QUESTION")
    print(f"\n  Query: {QUERY}")
    print("-" * 70)

    try:
        result = await manager.arun(QUERY)
        print("\n" + "=" * 70)
        print("  FINAL RESEARCH REPORT")
        print("=" * 70)
        print(result)
    except FairlibError as exc:
        print(f"\n  The team did not finish: {type(exc).__name__}: {exc}")

    print("\n  Delegations this run (from the event bus):")
    for line in reporter.log:
        print(f"    {line}")

    print("\n  Manager memory (one observation per delegation, in call order):")
    for message in manager.memory.get_history():
        if has_marker(message, OBSERVATION_MARKER_KEY):
            print(f"    {message.content[:140]}")


async def run_interactive(manager: SimpleAgent) -> None:
    """Run in interactive mode"""
    print_section("INTERACTIVE MODE")
    while True:
        try:
            user_input = input("  Research Request: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                print("  Shutting down. Goodbye!")
                break

            print("\n" + "-" * 70)
            result = await manager.arun(user_input)

            print("\n" + "=" * 70)
            print("  FINAL RESEARCH REPORT")
            print("=" * 70)
            print(result)
            print()

        except EOFError:
            # stdin closed (a pipe or CI run): the input is finished.
            print("\n\n  End of input. Goodbye!")
            break
        except KeyboardInterrupt:
            print("\n\n  Interrupted. Goodbye!")
            break
        except FairlibError as exc:
            print(f"\n  The team did not finish: {type(exc).__name__}: {exc}\n")


async def main() -> int:
    """
    Main entry point for the Multi-Agent Research Team Showcase.
    """
    print_section("FAIR-LLM SHOWCASE: Multi-Agent Research Team")

    # configure mcp tool registry 
    brave = MCPToolRegistry(tool_prefix="mcp")
    sse_url = os.environ.get("BRAVE_MCP_SSE_URL", DEFAULT_BRAVE_SSE_URL)

    try:
        await brave.add_server(
            MCPServerConfig(
                name="brave-search", transport="sse", url=sse_url, timeout=30
            )
        )
    except MCPError as exc:
        print(f"\n  Brave Search MCP server not reachable at {sse_url}: {exc}")
        print("  The Researcher's only tools come from this server, so the demo")
        print("  needs it:")
        print(
            '    docker run -d -p 8080:8080 -e BRAVE_API_KEY="YOUR_KEY" '
            "--name brave-search-mcp shoofio/brave-search-mcp-sse:latest"
        )
        await brave.close_all()
        return 1
    print(f"    Connected at {sse_url}")
    for name in brave.get_all_tools():
        print(f"    - {name}")

    # From here on the MCP connection is open; finally closes it.
    try:
        llm = HuggingFaceAdapter("qwen25-14b", max_new_tokens=512)
        manager, reporter = build_research_team(llm, brave)
        await run_scripted_question(manager, reporter)
        await run_interactive(manager)
    finally:
        print("\n  Closing the MCP connection...")
        await brave.close_all()
        print("    Brave Search (SSE) closed.")

    print_section("DEMO COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
