# <REVIEWED_APPROVED>
# demos/reliability/demo_parse_error_recovery.py
"""
A reply that breaks the planner's format is corrected and retried, until the attempts run out.

Overview:
    The planner asks the model for a reply in a fixed format and reads it
    strictly. When a reply breaks that format, the planner raises
    PlannerParseError and the agent does not give up: the error's message
    states the reply block the format requires and is the correction the
    model reads after a one-line frame, and the agent runs the planner
    again. max_parse_attempts bounds how many consecutive replies may fail;
    past it, arun raises the PlannerParseError to your code.

    A small model asked to explain photosynthesis breaks the key-value
    format on its own: it answers in one plain sentence, with none of the
    Thought:, Action:, tool_name: and tool_input: lines. The demo asks the
    same question twice, decoding greedily, so the first reply is the same
    both times. The first agent keeps the default of
    two attempts, reads the correction and answers. The second agent allows
    one attempt, so the same reply ends the run in PlannerParseError.

    The planner is built with constrained_decoding=False. The constrained
    path asks the model for a JSON action object under a response schema,
    which forces valid JSON, so no parse error could occur there.

Teaches:
    - ReActPlanner(reply_format=ReplyFormat.KEY_VALUE,
        constrained_decoding=False): the text path, where the reply is read
        in the key-value format and a reply that breaks it is refused
    - PlannerParseErrorEvent: one per failed reply, with attempt (1 on the
        first consecutive failure, 2 on the second), will_retry (True when
        the agent will correct and run the planner again) and raw_output
    - the correction: a user turn holding the agent's frame and the parse
        error's message, with Provenance.CORRECTION as its provenance, kept
        in the session log
    - SimpleAgent(max_parse_attempts=...): None reads
        agent.max_parse_attempts (2 in settings.yml); max_steps sits above
        it, because a retry needs a step left
    - PlannerParseError out of arun once the attempts run out, with the
        reply it could not read as raw_output

You will see:
    For each run, the reply that broke the format with its attempt and
    will_retry. The first run then prints the correction the model read and
    the answer it gave after it. The second run prints the PlannerParseError
    that arun raised.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 4 GB
    - Model: Qwen/Qwen2.5-1.5B-Instruct (set FAIR_LLM_DEMO_MODEL to override),
        small enough to break the reply
        format on its own

Run:
    python demos/reliability/demo_parse_error_recovery.py
"""

import asyncio
import os

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    PlannerParseError,
    PlannerParseErrorEvent,
    Provenance,
    ReActPlanner,
    ReplyFormat,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
QUESTION = "Explain photosynthesis in one sentence."


def build_agent(llm: ChatModel, max_parse_attempts: int | None) -> SimpleAgent:
    """An agent whose planner reads key-value replies on the text path."""
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=llm,
        # The constrained path would force a valid JSON reply, so nothing
        # could fail to parse; the text path reads the reply as written.
        planner=ReActPlanner(
            llm,
            registry,
            reply_format=ReplyFormat.KEY_VALUE,
            constrained_decoding=False,
        ),
        tool_executor=ToolExecutor(registry),
        max_steps=4,
        max_parse_attempts=max_parse_attempts,
    )
    agent.events.subscribe(PlannerParseErrorEvent, show_parse_error)
    return agent


def show_parse_error(event: PlannerParseErrorEvent) -> None:
    """Print a reply the planner could not read, with the agent's decision."""
    print(f"\n  [parse error] attempt {event.attempt}, will_retry={event.will_retry}")
    print("  the reply:")
    for line in (event.raw_output or "").splitlines():
        print(f"    | {line}")


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )

    print("\nRun 1, with the default max_parse_attempts of 2")
    print(f"You: {QUESTION}")
    agent = build_agent(llm, max_parse_attempts=None)
    answer = await agent.arun(QUESTION)
    for message in agent.transcript.messages:
        if message.provenance is Provenance.CORRECTION:
            print("\n  [correction] the turn the model read before its retry:")
            for line in str(message.text).splitlines():
                print(f"    | {line}")
    print(f"\nAgent: {answer}")

    print("\nRun 2, with max_parse_attempts=1")
    print(f"You: {QUESTION}")
    agent = build_agent(llm, max_parse_attempts=1)
    try:
        answer = await agent.arun(QUESTION)
        print(f"\nAgent: {answer}")
    except PlannerParseError as exc:
        print("\narun raised PlannerParseError:")
        for line in str(exc).splitlines():
            print(f"    | {line}")


if __name__ == "__main__":
    asyncio.run(main())
