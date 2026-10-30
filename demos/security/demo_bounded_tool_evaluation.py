# <NOT_REVIEWED>
"""
A tool runs in a child process under CPU and wall-clock bounds.

Overview:
    AdvancedCalculusTool declares IsolationLevel.BOUNDED, so an executor
    whose BasicSecurityManager holds ComputeBounds runs every call of it in a
    bounded child. The first integral finishes; the second cannot, so the
    child is killed at its bound and the agent reacts to a typed
    ResourceExhaustedError observation. BOUNDED limits resources only: the
    child runs as the same user, so it is not for model-written code.

Teaches:
    - ComputeBounds and BasicSecurityManager(compute_bounds=...): the bounds,
        held by the security manager
    - IsolationLevel.BOUNDED: a tool declares it, and every dispatch runs
        bounded
    - BoundedRunEvent: each bounded run's outcome, the bound it hit and its
        duration

You will see:
    The tool's declared level and the effective bounds, then for each
    question its BoundedRunEvent and ToolCallPostEvent lines and the final
    answer. On question 2 the event names the bound that tripped.

Prerequisites:
    - Packages: pip install "fair-llm[local,math]"
    - Hardware: a GPU with about 30 GB
    - Model: qwen25-14b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/security/demo_bounded_tool_evaluation.py
"""

from __future__ import annotations

import asyncio
import os

from fairlib import (
    AdvancedCalculusTool,
    AgentEventBus,
    BasicSecurityManager,
    BoundedRunEvent,
    ComputeBounds,
    FairlibError,
    HuggingFaceAdapter,
    LoopGuardTrippedEvent,
    MaxStepsExceeded,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolInvocationError,
    ToolRegistry,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-14b")

# The manager's opinion on the bounds. A child starts in well under a
# second, so 10 s of wall clock is generous for an integral SymPy can do and
# far too little for one it cannot; the CPU bound lands near the same time,
# so under load either may be the bound that shows.
BOUNDS = ComputeBounds(wall_seconds=10, cpu_seconds=8)

# A role definition, set the way the calculus demo sets its own.
ROLE = RoleDefinition(
    "You are a symbolic mathematics assistant. You compute every derivative "
    "and integral with the calculus tool listed under Available Tools, never "
    "by hand. Every number you report comes from a tool observation: when "
    "the tool returns an error, correct the call and try again, and when it "
    "cannot finish, say that no value was computed rather than estimating one."
)

QUESTIONS = (
    "Compute the integral of sin(x) with respect to x.",
    "Compute the definite integral of 1/(x**200 + 1) from 0 to 1. "
    "If the tool cannot finish, say so and explain what you would try instead.",
)


def _describe(bounds: ComputeBounds | None) -> str:
    if bounds is None:
        return "none (in-process)"
    return (
        f"cpu_seconds={bounds.cpu_seconds} memory_bytes={bounds.memory_bytes} "
        f"wall_seconds={bounds.wall_seconds} output_bytes={bounds.output_bytes} "
        f"file_bytes={bounds.file_bytes} max_tasks={bounds.max_tasks}"
    )


def on_bounded_run(event: BoundedRunEvent) -> None:
    bound = event.bound.value if event.bound is not None else "none"
    achieved = event.achieved.value if event.achieved is not None else "none"
    print(
        f"[BoundedRunEvent] tool_name={event.tool_name} "
        f"outcome={event.outcome.value} bound={bound} "
        f"required={event.required.value} achieved={achieved} "
        f"bounds=({_describe(event.bounds)}) "
        f"duration={event.duration_seconds:.2f}s"
    )


def on_tool_call_post(event: ToolCallPostEvent) -> None:
    kind = "none"
    if isinstance(event.error, ToolInvocationError):
        kind = event.error.kind.value
    print(
        f"[ToolCallPostEvent] tool_name={event.tool_name} "
        f"tool_input={event.tool_input!r} "
        f"succeeded={event.succeeded} error_kind={kind} observation:\n"
        f"{event.observation}"
    )


def on_loop_guard(event: LoopGuardTrippedEvent) -> None:
    print(
        f"[LoopGuardTrippedEvent] a repeated call at step {event.step} "
        f"(count {event.count}, threshold {event.threshold})"
    )


async def main() -> None:
    print(f"--- bounded tool evaluation on {MODEL_NAME} ---")

    bus = AgentEventBus()
    # The adopter's path: a manager with bounds on the executor, the tool
    # registered as shipped. The manager decides at every dispatch that the
    # tool runs bounded (it declares IsolationLevel.BOUNDED), runs the child
    # and emits BoundedRunEvent on the bus it holds; the agent shares that
    # bus, so both event types print in one stream.
    manager = BasicSecurityManager(events=bus, compute_bounds=BOUNDS)
    tool = AdvancedCalculusTool()
    registry = ToolRegistry()
    registry.register_tool(tool)
    executor = ToolExecutor(registry, manager)
    print(
        f"tool declares:    isolation={tool.isolation.value if tool.isolation else None}"
    )
    print(f"manager bounds:   {_describe(BOUNDS)}")
    dispatch = manager.compute_bounds_for(tool)
    print(f"effective bounds: {_describe(dispatch.bounds if dispatch else None)}")
    print(f"required level:   {dispatch.required.value if dispatch else 'none'}")
    print("(0 = unlimited; effective = the manager's bounds clamped to limits.compute)")

    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 512, "do_sample": False}
    )
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = ROLE
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=6,
        events=bus,
    )
    agent.events.subscribe(BoundedRunEvent, on_bounded_run)
    agent.events.subscribe(ToolCallPostEvent, on_tool_call_post)
    agent.events.subscribe(LoopGuardTrippedEvent, on_loop_guard)

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n=== Question {number}: {question}")
        try:
            answer = await agent.arun(question)
            print(f"final answer {number}: {answer}")
        except MaxStepsExceeded as exc:
            print(f"outcome {number}: MaxStepsExceeded: {exc}")
        except FairlibError as exc:
            print(f"outcome {number}: {type(exc).__name__}: {exc}")

    print("\nbounded tool evaluation demo complete.")


if __name__ == "__main__":
    asyncio.run(main())
