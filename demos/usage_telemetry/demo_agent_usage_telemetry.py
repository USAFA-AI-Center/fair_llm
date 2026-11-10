# <NOT_REVIEWED>
# demos/usage_telemetry/demo_agent_usage_telemetry.py
"""
Token counts and stop reason of every model call, and what a LENGTH stop does to a run.

Overview:
    One SimpleAgent on HuggingFaceAdapter asks the same question three times,
    and a listener on the agent's bus prints each model call's telemetry as
    the call finishes. The first run uses the ChatModel's own output budget.
    The second passes generation_options={"max_tokens": ...} through arun
    with one token less than the first reply used: the model writes the same
    answer but has no room left for its end-of-sequence token, so the call
    stops on LENGTH. The agent cannot tell a whole answer from a cut one, so
    it returns the answer as written and fires TruncatedFinalAnswerEvent.
    The third run cuts the model off mid-answer under a 40-token budget,
    with the length-retry policy turned on in settings, so the cut turn is
    asked again with a larger budget.

Teaches:
    - ModelInvocationEvent: one per model call, with its token counts, stop
        reason, outcome and wall-clock time
    - ModelInvocationOutcome: whether the adapter returned a reply at all; a
        reply cut off by its budget is still COMPLETED
    - arun(generation_options={"max_tokens": ...}): an output budget for one
        run, with no change to the model or the agent
    - DoneReason.LENGTH: the stop reason of a reply cut off by its budget,
        which code branches on without reading the provider's own wording
    - TruncatedFinalAnswerEvent: a final answer returned although its model
        call stopped on LENGTH, with the step, the text and the usage
    - PlannerParseErrorEvent(truncated=True): a turn the planner could not
        read because its call stopped on LENGTH, with the budget its retry
        runs with (retry_max_tokens)
    - limits.agent.length_retry_max_tokens_step and
        length_retry_max_tokens_ceiling: the length-retry policy, off (0) by
        default; set here for one run with settings_overlay

You will see:
    A block per model call. The first run's call stops with
    done_reason=stop and the agent answers. In the second run the call reads
    done_reason=length, TruncatedFinalAnswerEvent prints the answer, and that
    answer is what arun returns. In the third run the first call is cut off
    at 40 tokens, PlannerParseErrorEvent reports that turn with
    truncated=True and the raised budget, the next call runs with that
    budget and stops on its own, and the whole answer is returned.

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
    ChatModel,
    DoneReason,
    HuggingFaceAdapter,
    ModelInvocationEvent,
    ModelInvocationOutcome,
    PlannerParseErrorEvent,
    ReActPlanner,
    SimpleAgent,
    TruncatedFinalAnswerEvent,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "In one sentence, why does the sky look blue?"
CUT_BUDGET = 40

# The length-retry policy: a planner turn cut off on LENGTH is asked again
# with max_tokens raised by the step, never past the ceiling.
LENGTH_RETRY_POLICY = {
    "limits.agent.length_retry_max_tokens_step": 100,
    "limits.agent.length_retry_max_tokens_ceiling": 120,
}


def describe(event: ModelInvocationEvent) -> None:
    """Print one model call's telemetry as the agent's bus delivers it."""
    print(
        f"  model call: {event.provider}/{event.model_name}, "
        f"outcome={event.outcome.value}, {event.duration_ms:.0f} ms measured by fairlib"
    )
    if event.outcome is ModelInvocationOutcome.FAILED:
        print(f"    the call raised {event.error_type}")
        return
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


def report_truncated(event: TruncatedFinalAnswerEvent) -> None:
    """Print the final answer the agent returns although its call stopped on LENGTH."""
    print(
        f"  TruncatedFinalAnswerEvent: step={event.step}, "
        f"completion_tokens={event.usage.completion_tokens}"
    )
    print(f"    output: '{event.output}'")


def report_parse_error(event: PlannerParseErrorEvent) -> None:
    """Print a turn the planner could not read, and whether a LENGTH stop cut it."""
    print(
        f"  PlannerParseErrorEvent: step={event.step}, truncated={event.truncated}, "
        f"retry_max_tokens={event.retry_max_tokens}"
    )


async def main() -> None:
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    # A reset before each later run starts it from an empty session log, so
    # every run sends the same prompt and their token counts compare directly.
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm),
        max_steps=3,
    )
    calls: list[ModelInvocationEvent] = []
    agent.events.subscribe(ModelInvocationEvent, calls.append)
    agent.events.subscribe(ModelInvocationEvent, describe)
    agent.events.subscribe(TruncatedFinalAnswerEvent, report_truncated)
    agent.events.subscribe(PlannerParseErrorEvent, report_parse_error)

    print("--- the adapter's own budget of 512 tokens ---")
    answer = await agent.arun(QUESTION)
    print(f"answer: '{answer}'")

    first_reply = calls[-1].usage
    if first_reply is None or first_reply.completion_tokens is None:
        print("this backend reported no completion tokens to size a budget from")
        return
    # The count includes the end-of-sequence token, so one token less lets
    # the model write the same answer and stops it before it can say it is
    # done.
    exact_budget = first_reply.completion_tokens - 1
    print(f"\n--- generation_options={{'max_tokens': {exact_budget}}} ---")
    await agent.session_log.reset()
    answer = await agent.arun(QUESTION, generation_options={"max_tokens": exact_budget})
    print(f"answer: '{answer}'")

    # The planner reads the final answer as one JSON object, so an answer
    # cut off mid-sentence leaves the object open and the turn fails to
    # parse. With the policy off, the agent asks again at the same budget
    # and the run ends on PlannerParseError. With it on, the retry gets
    # max_tokens raised by the step, up to the ceiling.
    print(
        f"\n--- generation_options={{'max_tokens': {CUT_BUDGET}}} "
        f"under {LENGTH_RETRY_POLICY} ---"
    )
    # settings_overlay sets the policy for this block only and restores the
    # packaged values (both 0, the policy off) when the block ends.
    await agent.session_log.reset()
    with settings_overlay(LENGTH_RETRY_POLICY):
        answer = await agent.arun(
            QUESTION, generation_options={"max_tokens": CUT_BUDGET}
        )
    print(f"answer: '{answer}'")


if __name__ == "__main__":
    asyncio.run(main())
