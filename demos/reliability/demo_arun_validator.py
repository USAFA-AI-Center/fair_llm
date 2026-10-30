# <NOT_REVIEWED>
"""
A validator on arun holds every answer to a JSON schema.

Overview:
    A math help desk agent with SafeCalculatorTool must answer with a JSON
    object that parses as the HelpDeskAnswer Pydantic schema. arun hands each
    candidate answer to an async validator; a rejected answer is rewritten
    with the validator's feedback, and the tool work is kept. After one
    built-in question you can ask your own.

Teaches:
    - arun(validator=..., max_retries=...): check a final answer and have it
        rewritten
    - Verdict.approve and Verdict.reject: the validator's ruling, with
        feedback the model reads
    - ValidatorRejectedError: raised when every attempt is rejected, so the
        fallback is yours
    - ResponseRepeatEvent: two consecutive rewrites that are nearly the same

You will see:
    Each rejected draft as a [policy] line, then the answer parsed into the
    schema and printed as indented JSON, or the fallback line when every
    attempt was rejected. Type exit to quit.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/reliability/demo_arun_validator.py
"""

import asyncio
import json
import os

from pydantic import BaseModel, Field, ValidationError

from fairlib import (
    HuggingFaceAdapter,
    ReActPlanner,
    ResponseRepeatEvent,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    ValidatorRejectedError,
    Verdict,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")


class HelpDeskAnswer(BaseModel):
    """The form every help desk answer fills in."""

    expression: str = Field(..., description="The arithmetic that was evaluated.")
    result: float = Field(..., description="The value of the expression.")


async def answer_schema_policy(response: str) -> Verdict:
    """The help desk's response contract, expressed as a validator.

    A validator is just an async callable: str in, Verdict out. Real
    deployments typically close over per-turn context (the expected
    answer, a content classifier, a schema) - the closure is the
    consumer's business; the framework only sees the Verdict.

    The feedback string on reject() matters: it is shown to the model
    verbatim as the reason for the rewrite, so write it the way you
    would coach a person. Here it carries the schema's own error.
    """
    try:
        HelpDeskAnswer.model_validate_json(response.strip())
    except ValidationError as exc:
        print(f"  [policy] rejected draft: {response.strip()[:70]!r}")
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "the top level"
        return Verdict.reject(
            "Your reply must be ONLY a JSON object matching the schema, with no "
            f"other text. Validation error: {error['msg']} at {where}."
        )
    return Verdict.approve()


def notice_stuck_rewrites(event: ResponseRepeatEvent) -> None:
    """Operational signal: consecutive rewrites that are near-identical.

    When the model keeps producing the same rejected wording, the retry
    budget is being spent without progress. The framework fires this
    detection-only event so the application can surface it - here we
    print; production code would mark the session for review.
    """
    print(
        f"  [policy] rewrite {event.attempt} is {event.similarity:.0%} "
        f"similar to the previous one - the model may be stuck"
    )


def show_answer(response: str) -> None:
    """Print an approved answer as the schema reads it."""
    answer = HelpDeskAnswer.model_validate_json(response.strip())
    print(f"Help desk:\n{answer.model_dump_json(indent=2)}\n")


async def main() -> None:
    print("Assembling the math help desk (schema-checked answers)...\n")
    print(f"Loading {MODEL_NAME}...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    # The lesson is the validator's parse of the final answer, so the
    # planner takes the text path: the constrained path asks for the JSON
    # action whatever the reply format and parses it strictly.
    planner = ReActPlanner(llm, tool_registry, constrained_decoding=False)
    template = json.dumps({"expression": "...", "result": 0})
    planner.prompt_builder.role_definition = RoleDefinition(
        "You are a precise assistant. Use the calculator for any "
        "arithmetic. Your final answer is ONLY a JSON object of this "
        f"shape, with the values filled in: {template}"
    )
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=ToolExecutor(tool_registry),
        memory=WorkingMemory(max_size=30),
        max_steps=4,
    )

    # The repeat detector lives on the agent's own event bus - no extra
    # wiring; every SimpleAgent carries one.
    agent.events.subscribe(ResponseRepeatEvent, notice_stuck_rewrites)

    # --- One scripted question so you can see the contract in action ------
    # A draft that is not the bare JSON object (prose, a fence, a missing
    # field) is rejected, and the retry arrives with the schema's error as
    # feedback. The calculator work is NOT redone - only the wrap-up changes.

    question = "What is 13 * 17?"
    print(f"\nYou: {question}")
    try:
        response = await agent.arun(
            question,
            validator=answer_schema_policy,
            max_retries=2,
        )
        show_answer(response)
    except ValidatorRejectedError as exc:
        print(
            f"Help desk (fallback): I could not produce a well-formed "
            f"answer after {exc.attempt_count} attempts.\n"
        )

    print(
        "Every response you receive in this session parses as HelpDeskAnswer "
        "- or you get the fallback, never a malformed reply.\n"
    )

    # --- Your turn ---------------------------------------------------------
    print("Ask your own questions. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        try:
            response = await agent.arun(
                user_input,
                validator=answer_schema_policy,
                max_retries=2,
            )
            show_answer(response)
        except ValidatorRejectedError as exc:
            # The typed error carries everything needed for a deliberate
            # fallback: what the last attempt said, why it was rejected,
            # and how many attempts were spent. The framework never
            # substitutes a placeholder on its own - the application owns
            # what the user sees.
            print(
                f"Help desk (fallback): I could not format that answer "
                f"correctly (tried {exc.attempt_count} times; last "
                f"feedback: {exc.last_feedback[:60]!r}). Please rephrase "
                f"the question.\n"
            )
        except Exception as exc:
            print(f"Help desk could not finish: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    asyncio.run(main())
