# <NOT_REVIEWED>
"""
A manager agent delegates independent subtasks to two worker agents at once.

Overview:
    Two stateless worker agents, a researcher with a country-facts tool and an
    analyst with a calculator, are wrapped as READ_ONLY tools. Each worker's
    role_description is also the description the manager sees for it. A
    manager built by build_worker_manager, over a memory the demo holds and a
    per-turn count of two, gets a two-part question and can delegate both
    parts in one turn, which the executor runs concurrently. The first build
    leaves out capability_bag and is refused.

Teaches:
    - WorkerAgentTool: wraps an agent as a tool with its own side_effect
    - build_worker_manager: builds the manager, a plain SimpleAgent over the
        worker tools
    - build_worker_manager(memory=, max_actions_per_turn=): the manager's own
        memory, and the most delegations it asks for in one turn
    - SimpleAgent(role_description=) and the role_description setter: one
        role text for the worker's planner and the description the manager
        sees for the worker
    - CapabilityBag: the grants the workers run under, passed as capability_bag
    - ToolBatchScheduledEvent, ToolCallPreEvent, ToolCallPostEvent: the fan-out
        as seen on the event bus

You will see:
    Each worker's role (the analyst's before and after the setter), the
    refused build, the manager's per-turn count, the scheduler's groups, each
    delegation's result and time, the wall-clock against the combined worker
    time, and the observations in the memory the demo passed. A PARALLEL
    group of two delegations is the point; the model may instead delegate one
    subtask per turn.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: Qwen/Qwen2.5-7B-Instruct; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/multi_agent/demo_worker_fanout.py
"""

import asyncio
import os
import time
from typing import List, Optional

from fairlib import (
    AbstractTool,
    AgentEventBus,
    CapabilityBag,
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    LocalWorkspace,
    Provenance,
    ReActPlanner,
    SafeCalculatorTool,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    StringInput,
    TextResult,
    ToolBatchScheduledEvent,
    ToolCallContext,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# A tiny canned knowledge base so the researcher worker is self-contained.
# The TOOL is deterministic; the agents driving it are real models.
_FACTS = {
    "france": "The capital of France is Paris; its population is about 68 million.",
    "japan": "The capital of Japan is Tokyo; its population is about 125 million.",
    "brazil": "The capital of Brazil is Brasilia; its population is about 203 million.",
}

# Bus-fed instrumentation: delegation start times, finished durations, and
# how many delegations were in flight at once. ToolCallPreEvent fires as
# each call starts and ToolCallPostEvent as it completes, so the manager's
# shared bus observes the whole fan-out without touching the tools.
_starts: dict = {}
_durations: List[float] = []
_in_flight = {"now": 0, "max": 0}


class _CountryFactsTool(AbstractTool):
    """A read-only lookup over the canned facts table."""

    name = "country_facts"
    description = "Look up basic facts (capital, population) about a country by name."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        key = tool_input.input.strip().lower()
        return TextResult(
            result=_FACTS.get(key, "No facts on record for that country.")
        )


def create_worker(
    llm: ChatModel, tools: List[AbstractTool], role: Optional[str] = None
) -> SimpleAgent:
    """Build an ordinary stateless worker agent around its own tools.

    This is the same construction a standalone agent uses; nothing about a
    worker is manager-specific until WorkerAgentTool wraps it. The role is
    the worker's role_description, which its planner prompts with.
    """
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        stateless=True,
        role_description=role,
    )


def _on_schedule(event: ToolBatchScheduledEvent) -> None:
    print(f"\n[scheduler] {event.batch_size} delegations in one turn:")
    for i, group in enumerate(event.groups, start=1):
        how = "PARALLEL" if group.parallel else "sequential"
        print(
            f"  group {i}: {how:11} [{group.side_effect.value}] {', '.join(group.tool_names)}"
        )


def _on_pre(event: ToolCallPreEvent) -> None:
    _in_flight["now"] += 1
    _in_flight["max"] = max(_in_flight["max"], _in_flight["now"])
    _starts[(event.step, event.call_index)] = time.perf_counter()


def _on_post(event: ToolCallPostEvent) -> None:
    _in_flight["now"] -= 1
    started = _starts.pop((event.step, event.call_index), None)
    duration = time.perf_counter() - started if started is not None else 0.0
    _durations.append(duration)
    print(
        f"  [done] {event.tool_name} in {duration:.1f}s -> "
        f"{event.observation[:100]} (ok={event.succeeded})"
    )


async def main() -> None:
    print(
        f"Loading {MODEL_NAME} via the HuggingFaceAdapter (first run downloads weights)..."
    )
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    # Two real specialist agents; the whole team shares one loaded model.
    # The researcher gets its role at construction.
    researcher = create_worker(
        llm,
        [_CountryFactsTool()],
        role="Researcher: looks up country facts (capitals, populations) "
        "to answer one complete question.",
    )
    print(f"researcher role: {researcher.role_description}")

    # The analyst is built without one, so its role reads the default. The
    # setter gives it one later and writes the text onto its planner's role.
    analyst = create_worker(llm, [SafeCalculatorTool()])
    print(f"analyst role, unset: {analyst.role_description}")
    analyst.role_description = (
        "Analyst: works out one complete math question with a calculator."
    )
    print(f"analyst role, set:   {analyst.role_description}")

    # Wrap each worker as a typed tool whose description is the worker's
    # role: the manager reads it in its rendered tool catalog. READ_ONLY is
    # the author's assertion that the worker mutates nothing, which is what
    # allows delegations to overlap; the conservative default is EXTERNAL
    # (a sequential barrier).
    worker_tools = [
        WorkerAgentTool(
            researcher,
            name="researcher",
            description=researcher.role_description,
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            analyst,
            name="analyst",
            description=analyst.role_description,
            side_effect=SideEffect.READ_ONLY,
        ),
    ]

    bus = AgentEventBus()
    bus.subscribe(ToolBatchScheduledEvent, _on_schedule)
    bus.subscribe(ToolCallPreEvent, _on_pre)
    bus.subscribe(ToolCallPostEvent, _on_post)

    # The team runs under one capability bag: the worker names the manager
    # delegates to, the workers' own tools, and the model they all run. A
    # manager that carries a bag is told the bag its workers run under; the
    # build without it is refused before anything is wired.
    team_bag = CapabilityBag.from_grants(
        tools=["researcher", "analyst", "country_facts", "safe_calculator"],
        models=[llm.describe_config().model_name],
    )
    security = SecurityManager(LocalWorkspace(), capability_bag=team_bag)
    try:
        build_worker_manager(llm, worker_tools, events=bus, security_manager=security)
    except ConfigurationError as exc:
        print(f"refused: ConfigurationError: {exc}")

    # The manager is a plain SimpleAgent over the worker tools; the model
    # sees the workers through the rendered tool catalog and decides for
    # itself when to fan out. It writes its turns into the memory passed
    # here, and asks for at most two delegations per turn, one per subtask.
    manager_memory = WorkingMemory()
    manager = build_worker_manager(
        llm,
        worker_tools,
        memory=manager_memory,
        max_actions_per_turn=2,
        events=bus,
        security_manager=security,
        capability_bag=team_bag,
    )
    print("workers run under capability_bag=", team_bag)
    print(f"manager accepts up to {manager.max_actions_per_turn} delegations per turn")

    question = (
        "What is the capital of France, and separately, what is 125 * 8? "
        "These are independent questions."
    )
    print(f"Model: {MODEL_NAME}")
    print(f"Question: {question}")

    started = time.perf_counter()
    answer = await manager.arun(question)
    elapsed = time.perf_counter() - started

    worker_total = sum(_durations)
    print(f"\nFinal answer: {answer}")
    print(
        f"\nWall-clock: {elapsed:.1f}s total. Combined worker time: "
        f"{worker_total:.1f}s. Peak concurrent delegations: {_in_flight['max']}."
    )
    if _in_flight["max"] >= 2 and worker_total > elapsed:
        print(
            "The manager issued both delegations in one turn and they "
            "genuinely overlapped: the workers' combined time exceeds the "
            "whole run's wall-clock. The manager is a plain SimpleAgent - "
            "the batch loop did all the work."
        )
    elif _in_flight["max"] >= 2:
        print(
            "The manager issued both delegations in one turn and they were "
            "dispatched concurrently, but compute largely serialized on the "
            "shared local model this run. With an I/O-bound backend or "
            "per-worker models, the same wiring converts the overlap into "
            "wall-clock savings."
        )
    else:
        print(
            "The model delegated one subtask per turn this run - batches "
            "of one, dispatched sequentially. Re-run, or set "
            "FAIR_LLM_DEMO_MODEL to a stronger instruct model, to see a "
            "parallel fan-out turn."
        )

    print("\nManager memory (one observation per delegation, in call order):")
    for message in manager_memory.get_history():
        if message.provenance is Provenance.OBSERVATION:
            print(f"  {message.text[:160]}")


if __name__ == "__main__":
    asyncio.run(main())
