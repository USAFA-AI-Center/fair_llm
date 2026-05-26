"""
Demo for v0.3.4 SimpleAgent typed event bus. All surfaces below import
from the top-level fairlib namespace.

  SimpleAgent(events=..., repeat_signature_threshold=3, consecutive_error_threshold=3)
      The new constructor kwargs. events defaults to a fresh
      AgentEventBus; the two threshold kwargs configure the dual loop
      guards (detection only, never abort the loop).

  agent.events.subscribe(EventType, callback) -> SubscriptionHandle
      Multi-subscriber, sync, exact-type dispatch. Subscriber exceptions
      are caught and logged so a misbehaving consumer cannot break the
      loop.

  agent.events.unsubscribe(handle)
      Idempotent. Pass the handle returned from subscribe.

  Typed event payloads emitted from SimpleAgent._arun_loop:
    AgentStepEvent           — once at the start of every step.
    PlannerParseErrorEvent   — when the planner raises PlannerParseError.
    ToolCallPreEvent         — immediately before tool dispatch.
    ToolCallPostEvent        — immediately after (success or failure).
    LoopGuardTrippedEvent    — when a loop guard counter trips.

  Also routed through the bus:
    MemorySummarizedEvent    — from SummarizingMemory(events=bus).
    ResponseRepeatEvent      — from arun(validator=, on_response_repeat=).

The demo defaults to HuggingFaceAdapter("qwen25-14b"). Stages 1-3 use
a real tutor-style arithmetic prompt; stage 4 wires the SAME bus to
both SimpleAgent and SummarizingMemory to show cross-cutting routing.
"""

import asyncio
import logging
from typing import List

from fairlib import (
    AgentEventBus,
    AgentStepEvent,
    HuggingFaceAdapter,
    LoopGuardTrippedEvent,
    MemorySummarizedEvent,
    Message,
    PlannerParseErrorEvent,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    SummarizingMemory,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


def _print_section(title: str) -> None:
    bar = "=" * max(len(title), 60)
    print(f"\n{bar}\n{title}\n{bar}")


def _build_agent(llm, *, memory=None, events=None) -> SimpleAgent:
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    planner = SimpleReActPlanner(llm, tool_registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a precise assistant. Use the calculator for any arithmetic."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=memory if memory is not None else WorkingMemory(max_history_length=30),
        max_steps=4,
        events=events,
    )


async def stage_one_per_step_trace(llm) -> None:
    """Subscribe to AgentStepEvent and ToolCallPre/Post. Build a
    structured trace from the events alone; do not infer anything from
    framework internals."""
    _print_section("Stage 1: structured per-turn trace via bus subscriptions")

    steps: List[AgentStepEvent] = []
    tool_calls: List[tuple] = []  # (tool_name, succeeded)

    agent = _build_agent(llm)
    agent.events.subscribe(AgentStepEvent, steps.append)

    def _on_post(event: ToolCallPostEvent) -> None:
        tool_calls.append((event.tool_name, event.succeeded))

    agent.events.subscribe(ToolCallPostEvent, _on_post)

    print("\nCalling agent.arun('What is 9 * 11?') ...")
    response = await agent.arun("What is 9 * 11?")
    print(f"  agent: {response}")

    print(f"\nAgentStepEvent count: {len(steps)} (one per loop iteration)")
    print(f"Tool calls observed: {tool_calls}")


async def stage_two_loop_guard(llm) -> None:
    """Lower repeat-signature threshold so a tutor-style adversarial
    prompt that gets stuck on the same calculator call trips the guard.
    The event fires; the loop continues; max_steps remains the ceiling."""
    _print_section("Stage 2: dual loop guards (detection-only events)")

    guard_events: List[LoopGuardTrippedEvent] = []

    agent = _build_agent(llm)
    agent.repeat_signature_threshold = 2
    agent.events.subscribe(LoopGuardTrippedEvent, guard_events.append)

    print("\nCalling agent.arun() with a trivially-repeating prompt ...")
    # The exact prompt is less important than the guard wiring; in the
    # qwen25-14b regime the planner will frequently emit identical
    # action signatures on tight prompts, which is exactly the failure
    # mode the guard is designed to surface.
    try:
        await agent.arun(
            "Compute 1 + 1, then compute 1 + 1 again, then again, then again."
        )
    except Exception as exc:
        print(f"  (arun raised {type(exc).__name__}: {exc})")

    print(f"\nLoopGuardTrippedEvent count: {len(guard_events)}")
    for ev in guard_events:
        print(
            f"  guard={ev.guard_type} count={ev.count} "
            f"threshold={ev.threshold} step={ev.step}"
        )


async def stage_three_parse_error_event(llm) -> None:
    """Demonstrate PlannerParseErrorEvent. We do not force a parse
    error here — we just subscribe and observe whether the LLM
    produces unparseable output during a normal run. If the model is
    well-behaved the count will be zero; the event surface is wired
    either way."""
    _print_section("Stage 3: PlannerParseErrorEvent surface (observed)")

    parse_errors: List[PlannerParseErrorEvent] = []

    agent = _build_agent(llm)
    agent.events.subscribe(PlannerParseErrorEvent, parse_errors.append)

    print("\nRunning a normal arithmetic prompt; observing parse errors ...")
    await agent.arun("What is 25 * 4?")

    print(f"\nPlannerParseErrorEvent count: {len(parse_errors)}")
    for ev in parse_errors:
        print(
            f"  attempt={ev.attempt} will_retry={ev.will_retry} "
            f"raw_output={(ev.raw_output or '')[:60]!r}"
        )
    if not parse_errors:
        print("  (model produced well-formed output every step)")


async def stage_four_shared_bus_memory_and_agent(llm) -> None:
    """Wire the same bus to BOTH SimpleAgent and SummarizingMemory.
    The single subscription stream carries memory summarization events
    and agent loop events together — the v0.3.4 unified observability
    surface."""
    _print_section("Stage 4: shared bus across SimpleAgent + SummarizingMemory")

    shared_bus = AgentEventBus()
    received_events: List[object] = []

    shared_bus.subscribe(AgentStepEvent, received_events.append)
    shared_bus.subscribe(MemorySummarizedEvent, received_events.append)

    memory = SummarizingMemory(
        llm=llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        events=shared_bus,
    )
    agent = _build_agent(llm, memory=memory, events=shared_bus)

    print("\nFiring three short turns to push memory over max_history_length ...")
    for i, q in enumerate(["What is 2+2?", "What is 3+3?", "What is 4+4?"], start=1):
        print(f"\n  turn {i}: {q}")
        try:
            await agent.arun(q)
        except Exception as exc:
            print(f"  (turn raised {type(exc).__name__}: {exc})")

    step_events = [e for e in received_events if isinstance(e, AgentStepEvent)]
    summary_events = [e for e in received_events if isinstance(e, MemorySummarizedEvent)]
    print(
        f"\nReceived on the shared bus:\n"
        f"  AgentStepEvent       count = {len(step_events)}\n"
        f"  MemorySummarizedEvent count = {len(summary_events)}"
    )


async def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    llm = HuggingFaceAdapter("qwen25-14b")

    await stage_one_per_step_trace(llm)
    await stage_two_loop_guard(llm)
    await stage_three_parse_error_event(llm)
    await stage_four_shared_bus_memory_and_agent(llm)

    _print_section("Demo complete")
    print(
        "Exercised: agent.events.subscribe over five event payloads; "
        "the dual loop guards (detection-only); the shared-bus pattern "
        "that lets memory and agent events surface on a single "
        "subscription stream."
    )


if __name__ == "__main__":
    asyncio.run(main())
