"""
Demo for SimpleAgent typed event bus. All surfaces below import
from the top-level fairlib namespace.

  SimpleAgent(events=..., repeat_signature_threshold=3, consecutive_error_threshold=3)
      The new constructor kwargs. events defaults to a fresh
      AgentEventBus; the two threshold kwargs configure the dual loop
      guards (detection only, never abort the loop).

  AgentEventBus / AbstractEventBus contract:
    bus.subscribe(EventType, callback) -> SubscriptionHandle
        Multi-subscriber, sync, EXACT-type dispatch (a subscriber to a
        parent class does not receive subclass events). Subscriber
        exceptions are caught and logged so a misbehaving consumer
        cannot break the loop.
    bus.unsubscribe(handle)
        Idempotent. Pass the handle returned from subscribe; calling it
        twice, or with an unknown handle, is a no-op.
    bus.emit(event)
        Synchronous dispatch to every subscriber registered for the
        event's exact type.

  Typed event payloads emitted from SimpleAgent._arun_loop:
    AgentStepEvent           — once at the start of every step.
    PlannerParseErrorEvent   — when the planner raises PlannerParseError.
    ToolCallPreEvent         — immediately before tool dispatch.
    ToolCallPostEvent        — immediately after (success or failure).
    LoopGuardTrippedEvent    — when a loop guard counter trips.

  Also routed through the bus:
    MemorySummarizedEvent    — from SummarizingMemory(events=bus).
    ResponseRepeatEvent      — from arun(validator=, ...) retries.

Stage 1 exercises the bus contract directly with no LLM (deterministic).
Stages 2-6 drive a live agent; the demo defaults to
HuggingFaceAdapter("qwen25-14b").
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
    PlannerParseErrorEvent,
    ResponseRepeatEvent,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    SummarizingMemory,
    ToolCallPostEvent,
    ToolCallPreEvent,
    ToolExecutor,
    ToolRegistry,
    ValidatorRejectedError,
    Verdict,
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
        memory=memory if memory is not None else WorkingMemory(max_size=30),
        max_steps=4,
        events=events,
    )


def stage_one_bus_contract() -> None:
    """Exercise the AgentEventBus contract directly, no LLM involved.

    Demonstrates: multi-subscriber fan-out, subscriber-exception
    isolation, exact-type dispatch, and idempotent unsubscribe. Because
    we emit synthetic events ourselves, the output is fully
    deterministic — this is the spec of the bus made executable."""
    _print_section("Stage 1: AgentEventBus contract (no LLM, deterministic)")

    bus = AgentEventBus()
    seen_a: List[int] = []
    seen_b: List[int] = []
    pre_seen: List[str] = []

    # Multi-subscriber: two independent callbacks on the same event type.
    handle_a = bus.subscribe(AgentStepEvent, lambda e: seen_a.append(e.step))
    bus.subscribe(AgentStepEvent, lambda e: seen_b.append(e.step))

    # Subscriber-exception isolation: this one raises every time. The
    # bus must catch it (logged at WARNING) and still deliver to the
    # well-behaved subscribers above.
    def _boom(_event: AgentStepEvent) -> None:
        raise RuntimeError("subscriber blew up on purpose")

    bus.subscribe(AgentStepEvent, _boom)

    # Exact-type dispatch: a ToolCallPreEvent subscriber must NOT fire
    # when we emit an AgentStepEvent, even though both subclass
    # FairlibEvent.
    bus.subscribe(ToolCallPreEvent, lambda e: pre_seen.append(e.tool_name))

    print("\nEmitting two AgentStepEvents to three step-subscribers "
          "(one of which raises)...")
    bus.emit(AgentStepEvent(step=0, max_steps=4, history_length=0))
    bus.emit(AgentStepEvent(step=1, max_steps=4, history_length=2))
    print(f"  subscriber A saw steps: {seen_a}")
    print(f"  subscriber B saw steps: {seen_b}  "
          f"(both delivered despite the raising subscriber)")
    print(f"  ToolCallPreEvent subscriber saw: {pre_seen}  "
          f"(empty — exact-type dispatch, no AgentStepEvent leakage)")

    # Idempotent unsubscribe: drop A, emit again; A stops receiving,
    # B continues. Unsubscribing the same handle twice is a no-op.
    bus.unsubscribe(handle_a)
    bus.unsubscribe(handle_a)  # second call must not raise
    bus.emit(AgentStepEvent(step=2, max_steps=4, history_length=4))
    print(f"\nAfter unsubscribing A (twice, idempotent) and emitting step 2:")
    print(f"  subscriber A saw steps: {seen_a}  (no step 2 — unsubscribed)")
    print(f"  subscriber B saw steps: {seen_b}  (still receiving)")


async def stage_two_per_step_trace(llm) -> None:
    """Subscribe to AgentStepEvent and the ToolCall pre/post pair. Build
    a structured trace from the events alone; do not infer anything from
    framework internals. The pre/post events pair 1:1 on each dispatch."""
    _print_section("Stage 2: structured per-turn trace via bus subscriptions")

    steps: List[AgentStepEvent] = []
    pre_calls: List[tuple] = []   # (step, tool_name)
    post_calls: List[tuple] = []  # (step, tool_name, succeeded)

    agent = _build_agent(llm)
    agent.events.subscribe(AgentStepEvent, steps.append)

    def _on_pre(event: ToolCallPreEvent) -> None:
        pre_calls.append((event.step, event.tool_name))

    def _on_post(event: ToolCallPostEvent) -> None:
        post_calls.append((event.step, event.tool_name, event.succeeded))

    agent.events.subscribe(ToolCallPreEvent, _on_pre)
    agent.events.subscribe(ToolCallPostEvent, _on_post)

    print("\nCalling agent.arun('What is 9 * 11?') ...")
    response = await agent.arun("What is 9 * 11?")
    print(f"  agent: {response}")

    print(f"\nAgentStepEvent count: {len(steps)} (one per loop iteration)")
    print(f"ToolCallPreEvent  observed: {pre_calls}")
    print(f"ToolCallPostEvent observed: {post_calls}")
    print(f"pre/post pairing intact: {len(pre_calls) == len(post_calls)}")


async def stage_three_loop_guard(llm) -> None:
    """Lower repeat-signature threshold so a tutor-style adversarial
    prompt that gets stuck on the same calculator call trips the guard.
    The event fires; the loop continues; max_steps remains the ceiling."""
    _print_section("Stage 3: dual loop guards (detection-only events)")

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


async def stage_four_parse_error_event(llm) -> None:
    """Demonstrate PlannerParseErrorEvent. We do not force a parse
    error here — we just subscribe and observe whether the LLM
    produces unparseable output during a normal run. If the model is
    well-behaved the count will be zero; the event surface is wired
    either way."""
    _print_section("Stage 4: PlannerParseErrorEvent surface (observed)")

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


async def stage_five_response_repeat_event(llm) -> None:
    """Drive the arun(validator=) retry path so ResponseRepeatEvent
    surfaces on the bus. A validator that always rejects forces the
    direct-LLM rewrite retries; similarity_threshold is lowered to 0.0
    so any consecutive pair is reported, making the event fire
    deterministically regardless of how the model varies its wording."""
    _print_section("Stage 5: ResponseRepeatEvent via the validator retry path")

    repeats: List[ResponseRepeatEvent] = []

    agent = _build_agent(llm)
    agent.events.subscribe(ResponseRepeatEvent, repeats.append)

    async def always_reject(_response: str) -> Verdict:
        # Verdict.reject(feedback) — the feedback rides into the next
        # retry's corrective prompt. Verdict.approve() would short-circuit.
        return Verdict.reject("Not concise enough; shorten it.")

    print("\nCalling agent.arun(validator=always_reject, similarity_threshold=0.0) ...")
    try:
        await agent.arun(
            "What is 7 + 8?",
            validator=always_reject,
            max_retries=2,
            similarity_threshold=0.0,
        )
    except ValidatorRejectedError as exc:
        print(
            f"  (every attempt rejected, as designed: "
            f"ValidatorRejectedError after {exc.attempt_count} attempts)"
        )

    print(f"\nResponseRepeatEvent count: {len(repeats)} "
          f"(one per retry attempt past the first)")
    for ev in repeats:
        print(
            f"  attempt={ev.attempt} similarity={ev.similarity:.3f} "
            f"threshold={ev.threshold}"
        )


async def stage_six_shared_bus_memory_and_agent(llm) -> None:
    """Wire the same bus to BOTH SimpleAgent and SummarizingMemory.
    The single subscription stream carries memory summarization events
    and agent loop events together — the v0.3.4 unified observability
    surface."""
    _print_section("Stage 6: shared bus across SimpleAgent + SummarizingMemory")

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

    # Stage 1 is pure bus mechanics and needs no model.
    stage_one_bus_contract()

    llm = HuggingFaceAdapter("qwen25-14b")

    await stage_two_per_step_trace(llm)
    await stage_three_loop_guard(llm)
    await stage_four_parse_error_event(llm)
    await stage_five_response_repeat_event(llm)
    await stage_six_shared_bus_memory_and_agent(llm)

    _print_section("Demo complete")
    print(
        "Exercised the full bus contract (subscribe/unsubscribe/emit, "
        "multi-subscriber, exact-type dispatch, exception isolation) and "
        "all seven event payloads: AgentStepEvent, ToolCallPreEvent, "
        "ToolCallPostEvent, LoopGuardTrippedEvent, PlannerParseErrorEvent, "
        "ResponseRepeatEvent, and MemorySummarizedEvent (shared-bus pattern)."
    )


if __name__ == "__main__":
    asyncio.run(main())
