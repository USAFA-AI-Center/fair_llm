# <NOT_REVIEWED>
"""
Token counts and stop reason of every model call, read from the agent's events.

Overview:
    One function builds a SimpleAgent, subscribes to its events and asks one
    question. It runs under OllamaAdapter and then HuggingFaceAdapter without
    branching on which. The second run under each backend passes a 6-token
    max_tokens through arun, so the reply is cut off.

Teaches:
    - ModelInvocationEvent: each call's token counts, done_reason and wall
        clock time
    - arun(generation_options={"max_tokens": ...}): an output budget that
        means the same on every backend
    - DoneReason.LENGTH: the stop reason of a call cut off by its budget
    - PlannerParseErrorEvent: its truncated field says a turn was cut off,
        not malformed

You will see:
    One line per model call with its tokens, done_reason and wall clock.
    Under the 6-token budget a call reads done_reason=length and the parse
    event reads truncated=True.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB (for the Hugging Face model)
    - Services: Ollama on localhost:11434
    - Models: qwen3-vl-instruct-16k (Ollama) and qwen25-7b (Hugging Face); set
        FAIR_LLM_DEMO_MODEL and FAIR_LLM_DEMO_HF_MODEL to override

Run:
    python demos/demo_agent_usage_telemetry.py
"""

from __future__ import annotations

import asyncio
import os
from typing import List, Optional

from fairlib import (
    AbstractChatModel,
    DoneReason,
    HuggingFaceAdapter,
    ModelInvocationEvent,
    OllamaAdapter,
    PlannerParseError,
    PlannerParseErrorEvent,
    ReActPlanner,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)

OLLAMA_MODEL = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k")
HF_MODEL = os.environ.get("FAIR_LLM_DEMO_HF_MODEL", "qwen25-7b")
QUESTION = "In three sentences, why does the sky look blue?"
BUDGET = 6


def build_agent(llm: AbstractChatModel) -> SimpleAgent:
    """Assemble the smallest working agent around an interface-typed model."""
    # TODO:: if a user MUST pass an empty registry to initalize a simpleAgent() this is a design flaw, if a user doesnt give a tool_registry value, we should assume that they want an agent with no tools.
    # TODO:: check if the registry is a mandatory value, if its not this demo shouldnt have to define a tool_registry. If it is mandatory on the SimpleAgent class we shouldnt be doingthat. We should allow users to create agents with no tools, and they shouldnt have to pass an empty regstry to do so. Look into it. 
    tool_registry = ToolRegistry()
    planner = ReActPlanner(llm, tool_registry)
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(),
        max_steps=3,
    )


def describe(event: ModelInvocationEvent) -> str:
    usage = event.usage
    if usage is None:
        return f"  {event.provider}/{event.model_name}: no usage reported"
    done = usage.done_reason.value if usage.done_reason is not None else "unknown"
    return (
        f"  {event.provider}/{event.model_name}: "
        f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
        f"done_reason={done} wall_clock={event.duration_ms:.0f} ms "
        f"outcome={event.outcome.value}"
    )


async def run(
    llm: AbstractChatModel, label: str, max_tokens: Optional[int] = None
) -> None:
    """One agent run: subscribe, ask, report; the model is only ever the interface type."""
    agent = build_agent(llm)
    events: List[ModelInvocationEvent] = []
    parse_events: List[PlannerParseErrorEvent] = []
    agent.events.subscribe(ModelInvocationEvent, events.append)
    agent.events.subscribe(PlannerParseErrorEvent, parse_events.append)
    options = {"max_tokens": max_tokens} if max_tokens is not None else None

    print(f"\n--- {label} ---")
    try:
        answer = await agent.arun(QUESTION, generation_options=options)
    except PlannerParseError as exc:
        # A budget small enough to cut the planner's own turn short ends
        # the run on the typed parse error after the agent's retries; the
        # bus has already said why, one event per attempt.
        print(f"the run ended with {type(exc).__name__}: the planner turn was cut off")
    else:
        print(f"answer: {answer!r}")
    print("model calls seen on the bus:")
    for event in events:
        print(describe(event))

    stored = [m for m in agent.memory.get_history() if m.role == "assistant"]
    last = stored[-1].usage if stored else None
    if last is None:
        print("stored turn: carries no usage record")
    else:
        print(
            "stored turn: the assistant message in memory carries "
            f"done_reason={last.done_reason.value if last.done_reason else None}"
        )
    if any(
        e.usage is not None and e.usage.done_reason is DoneReason.LENGTH for e in events
    ):
        print("truncation detected: a call stopped on LENGTH, the overflow sentinel")
    for parse_event in parse_events:
        print(
            f"planner parse event: attempt {parse_event.attempt}, "
            f"truncated={parse_event.truncated}, will_retry={parse_event.will_retry}"
        )


async def main() -> None:
    print("Ollama backend")
    ollama = OllamaAdapter(model_name=OLLAMA_MODEL)
    await run(ollama, "normal budget")
    await run(ollama, f"budget of {BUDGET} tokens", max_tokens=BUDGET)

    print("\nHuggingFace backend")
    huggingface = HuggingFaceAdapter(HF_MODEL)
    await run(huggingface, "normal budget")
    await run(huggingface, f"budget of {BUDGET} tokens", max_tokens=BUDGET)
    print(
        "\nThe run function never named a provider: the budget, the event and "
        "the usage record have one shape under both backends."
    )


if __name__ == "__main__":
    asyncio.run(main())
