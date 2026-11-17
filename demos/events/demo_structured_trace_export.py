# demos/events/demo_structured_trace_export.py
"""
Record an agent run as a trace of typed events, grouped by agent step.

Overview:
    A TraceRecorder runs a calculator agent on "What is 18 + 27?" and keeps the
    run's trace. The demo prints the recorded events in order, then grouped by
    step, saves the trace as JSON and loads it back. Then a TraceRecorder
    records a session of two more questions as one trace. Last, a run allowed
    one step raises MaxStepsExceeded, and its recorder still holds its trace.

Teaches:
    - TraceRecorder(bus): subscribes to the bus the agent publishes on
    - recorder.arun(agent, question): calls agent.arun, returns its answer and
        records that one run
    - recorder.trace: the run's trace, stored also when the run raises, so a
        failed run stays readable
    - AgentRunTrace: the trace's output, status, events, steps, async save()
        and async AgentRunTrace.load(path), which reads a saved trace back
    - TraceEventRecord: one recorded event, its event_type and payload
    - TraceStepRecord: one step's records, grouped from the same events
    - with TraceRecorder(bus): records the bus while it is open, for what one
        recorder.arun call does not cover: a session of several runs, or a run
        fairlib starts itself, such as an orchestration runner's arun

You will see:
    Every event in order, then each step's events: the roles the model
    received, the model call with its token usage, and the tool call with its
    observation. The run's start and end events and the session records the
    log publishes (Commit, Range, Status and the rest) print as the names of
    their fields. Then the size of the saved JSON and the trace read back
    from it, its run, output and each step's records. Then the session's two
    answers and the calculator calls its one trace recorded. Last, the failed
    run's error, and its recorder's trace: status, error and its one step's
    records with their record types.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/events/demo_structured_trace_export.py
"""

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any

from fairlib import (
    AgentEventBus,
    AgentRunTrace,
    ChatModel,
    HuggingFaceAdapter,
    MaxStepsExceeded,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolExecutor,
    ToolRegistry,
    TraceEventRecord,
    TraceRecorder,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


def describe(event_type: str, payload: dict[str, Any]) -> str:
    """One readable line for a trace record, from the fields its event carries."""
    if event_type == "ModelInvocationEvent":
        usage = payload.get("usage") or {}
        return (
            f"model={payload.get('model_name')} outcome={payload.get('outcome')} "
            f"{payload.get('duration_ms', 0):.0f}ms "
            f"prompt_tokens={usage.get('prompt_tokens')} "
            f"completion_tokens={usage.get('completion_tokens')} "
            f"done_reason={usage.get('done_reason')}"
        )
    if event_type == "ModelRequestEvent":
        roles = ", ".join(payload.get("roles") or ())
        return f"roles as the provider received them: {roles}"
    if event_type == "AgentStepEvent":
        return (
            f"step {payload.get('step')} of max {payload.get('max_steps')}, "
            f"history_length={payload.get('history_length')}"
        )
    if event_type == "ToolCallPreEvent":
        return f"{payload.get('tool_name')} <- {payload.get('tool_input')}"
    if event_type == "ToolCallPostEvent":
        return (
            f"{payload.get('tool_name')} succeeded={payload.get('succeeded')} "
            f"->\n{payload.get('observation', '')}"
        )
    if event_type == "ToolBatchScheduledEvent":
        return (
            f"batch_size={payload.get('batch_size')} "
            f"max_parallel_tools={payload.get('max_parallel_tools')}"
        )
    keys = ", ".join(sorted(payload))
    return f"fields: {keys}"


def build_agent(llm: ChatModel, bus: AgentEventBus) -> SimpleAgent:
    """A minimal calculator agent (as in demo_single_agent_calculator) on bus."""
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a helpful calculator assistant. Use the simple_calculator tool for "
        "arithmetic, then give a concise final answer."
    )
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(registry),
        events=bus,
        max_steps=6,
    )


def print_record(record: TraceEventRecord, indent: str) -> None:
    detail = describe(record.event_type, record.payload)
    print(f"{indent}#{record.sequence:<3} {record.event_type:<20} {detail}")


def print_steps(trace: AgentRunTrace) -> None:
    """Print the trace's records grouped by agent step."""
    placed = len(trace.before_first_step)
    if trace.before_first_step:
        print("  Before the first step:")
        for record in trace.before_first_step:
            print_record(record, "    ")
    print(f"{len(trace.steps)} steps:")
    for step in trace.steps:
        print(f"  Step {step.step}:")
        for record in step.events:
            placed += 1
            print_record(record, "    ")
    print(f"{placed} of {len(trace.events)} recorded events placed in the view.")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    # The agent publishes every step on this bus; a TraceRecorder subscribes to it.
    bus = AgentEventBus()
    agent = build_agent(llm, bus)

    # 1. Record one run. recorder.arun calls agent.arun, returns its answer and
    # keeps the run's trace on recorder.trace.
    question = "What is 18 + 27?"
    print(f"\nUser: {question}")
    recorder = TraceRecorder(bus)
    answer = await recorder.arun(
        agent, question, metadata={"demo": "structured-trace-export"}
    )
    print("Agent:", answer)
    trace = recorder.trace
    if trace is None:
        print("The recorder kept no trace.")
        return

    print("\n--- Trace summary ---")
    print("Run id:", trace.run_id)
    print("Final output:", trace.output)
    print("Run status:", trace.status)
    print(f"Recorded {len(trace.events)} events, in order:")
    for record in trace.events:
        print(f"  #{record.sequence:<3} {record.event_type}")
    print("\nGrouped steps (causal inspection):")
    print_steps(trace)

    # 2. Save the trace as JSON and read it back. load groups the records by
    # step again.
    with tempfile.TemporaryDirectory() as tmp:
        saved = await trace.save(Path(tmp) / "run_trace.json")
        print(f"\nSaved the full trace as JSON: {saved.stat().st_size} bytes.")
        loaded = await AgentRunTrace.load(saved)
    print("Read back with AgentRunTrace.load:")
    print(f"  run {loaded.run_id}, status {loaded.status}, output {loaded.output!r}")
    for step in loaded.steps:
        kinds = ", ".join(record.event_type for record in step.events)
        print(f"  Step {step.step}: {kinds}")

    # 3. Record a session of several runs. The with block records every event
    # the bus carries while it is open; the runs are plain agent.arun calls,
    # and finish builds the trace.
    questions = ("What is 6 * 7?", "Now add 8 to that result.")
    with TraceRecorder(bus, metadata={"demo": "session"}) as session_recorder:
        for question in questions:
            print(f"\nUser: {question}")
            print("Agent:", await agent.arun(question))
    session = session_recorder.finish(input_text=" / ".join(questions))

    print(f"\nThe session trace holds {len(session.events)} events from both runs.")
    print("Its calculator calls:")
    for record in session.events:
        if record.event_type == "ToolCallPostEvent":
            print(f"  {describe(record.event_type, record.payload)}")

    # 4. Record a run that fails. One step leaves no room for a tool call and
    # an answer, so the run raises MaxStepsExceeded; the recorder keeps the
    # trace before the error propagates. A recorder records once, so this run
    # takes a new one.
    agent.max_steps = 1
    question = "Take 144 divided by 12, then multiply that result by 7."
    print(f"\nUser (max_steps=1): {question}")
    recorder = TraceRecorder(bus)
    try:
        await recorder.arun(agent, question)
    except MaxStepsExceeded as exc:
        print(f"The run raised MaxStepsExceeded: {exc}")

    failed = recorder.trace
    if failed is None:
        print("The recorder kept no trace of the failed run.")
        return
    print(f"recorder.trace: status={failed.status}")
    print(f"  error_type={failed.error_type}")
    print(f"  error_message={failed.error_message}")
    # The trace holds each step as a TraceStepRecord and each event as a
    # TraceEventRecord, both frozen dataclasses.
    for step in failed.steps:
        print(f"  Step {step.step}, a {type(step).__name__}:")
        for record in step.events:
            print(f"    a {type(record).__name__}:")
            print_record(record, "      ")


if __name__ == "__main__":
    asyncio.run(main())
