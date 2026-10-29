# <NEEDS_WORK>
"""
Token counts and stop reason of every model call, read from the agent's events.

Overview:
    One SimpleAgent on HuggingFaceAdapter asks the same question twice. The
    first run uses the default generation options. The second passes
    generation_options={"max_tokens": 6} through arun, so every reply is cut
    off. A listener on the agent's bus prints each model call's telemetry as
    the call finishes.

Teaches:
    - ModelInvocationEvent: one per model call, with its token counts, stop
        reason, outcome and wall-clock time
    - arun(generation_options={"max_tokens": ...}): an output budget for one
        run, with no change to the model or the agent
    - DoneReason.LENGTH: the stop reason of a reply cut off by its budget,
        which code branches on without reading the provider's own wording

You will see:
    A block per model call. In the first run the calls stop with
    done_reason=stop and the agent answers. Under the 6-token budget every
    call reads done_reason=length, and the run ends with PlannerParseError,
    because no planner turn fits in 6 tokens.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/usage_telemetry/demo_agent_usage_telemetry.py
"""

from __future__ import annotations

import asyncio
import os

from fairlib import (
    DoneReason,
    HuggingFaceAdapter,
    ModelInvocationEvent,
    PlannerParseError,
    ReActPlanner,
    SimpleAgent,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "In three sentences, why does the sky look blue?"
BUDGET = 6


def describe(event: ModelInvocationEvent) -> None:
    """Print one model call's telemetry as the agent's bus delivers it."""
    print(
        f"  model call: {event.provider}/{event.model_name}, "
        f"outcome={event.outcome.value}, {event.duration_ms:.0f} ms measured by fairlib"
    )
    usage = event.usage
    if usage is None:
        print("    the provider reported no usage")
        return
    print(
        f"    tokens: prompt={usage.prompt_tokens} completion={usage.completion_tokens}"
    )
    done = usage.done_reason.value if usage.done_reason is not None else None
    print(f"    done_reason={done}")
    if usage.total_duration_ms is None:
        print("    provider's own duration: not reported by this backend")
    else:
        print(f"    provider's own duration: {usage.total_duration_ms:.0f} ms")
    if usage.done_reason is DoneReason.LENGTH:
        print("    the reply was cut off by its output budget")


async def main() -> None:
    llm = HuggingFaceAdapter(MODEL_NAME)
    # stateless: each run starts from an empty memory, so both runs send the
    # same prompt and their token counts compare directly.
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm),
        memory=WorkingMemory(),
        max_steps=3,
        stateless=True,
    )
    agent.events.subscribe(ModelInvocationEvent, describe)

    print("--- default generation options ---")
    answer = await agent.arun(QUESTION)
    print(f"answer: {answer!r}")

    print(f"\n--- generation_options={{'max_tokens': {BUDGET}}} ---")
    try:
        answer = await agent.arun(QUESTION, generation_options={"max_tokens": BUDGET})
    except PlannerParseError as exc:
        # The agent retries a cut-off turn; when every attempt is cut off
        # too, the run ends on the typed parse error.
        print(
            f"the run ended with {type(exc).__name__}: every planner turn was "
            f"cut off at {BUDGET} tokens"
        )
    else:
        print(f"answer: {answer!r}")


if __name__ == "__main__":
    asyncio.run(main())
