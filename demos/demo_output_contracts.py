# demo_output_contracts.py
import asyncio
import os
import logging

"""
Tutorial demo for the planner and chat-model output contracts.

This script shows two additions to the framework through a small
end-to-end example:

1. AbstractPlanner.format_turn_for_memory — the planner now owns the
   memory serialization format for its own plan steps. SimpleAgent
   simply hands each plan result back to the planner and appends the
   resulting Message to memory; it never inspects the planner's concrete
   type or builds a JSON/KV template itself.

2. AbstractChatModel.ainvoke_structured — any adapter can now validate
   its output against a Pydantic schema with a single call. A default
   prompt-based implementation lives on the base class, and adapters
   (Anthropic, OpenAI) can override with native structured-output APIs.

Part 1 below drives a SimpleAgent through a short calculator task and
then prints the assistant turns the planner wrote to memory. Part 2
calls ainvoke_structured on the same LLM to extract a validated Pydantic
object from an unstructured sentence.

For the core single-agent walkthrough this builds on, see
demo_single_agent_calculator.py.
"""

# Quiet transformers/HF-hub chatter so the demo output stays readable.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
for _noisy in ("transformers", "accelerate", "huggingface_hub", "fairlib"):
    logging.getLogger(_noisy).setLevel(logging.ERROR)


# --- Step 1: Import the framework components we'll use ---
from pydantic import BaseModel, Field

from fairlib import (
    HuggingFaceAdapter,
    Message,
    SafeCalculatorTool,
    SimpleAgent,
    SimpleReActPlanner,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


# --- Step 2: Define the Pydantic schema we'll extract into in Part 2 ---
# The schema is the contract: ainvoke_structured will reject any LLM
# response that does not validate against this shape, retrying with the
# validation error fed back as feedback until it succeeds or raises
# AdapterError.

class Person(BaseModel):
    name: str = Field(..., description="The person's full name.")
    age: int = Field(..., description="The person's age in years.")
    city: str = Field(..., description="The city the person lives in.")


async def main():
    """Run both parts of the demo."""
    print("Initializing model (dolphin3-qwen25-3b)...")

    # One LLM, two uses — first as the agent's brain, then directly for
    # structured extraction. Both exercise the new contracts.
    llm = HuggingFaceAdapter("dolphin3-qwen25-3b", verbose=False)

    # ======================================================================
    # Part 1 — A ReAct agent run exercises format_turn_for_memory.
    # ======================================================================
    print("\n--- Part 1: SimpleAgent writes memory via planner.format_turn_for_memory ---")

    tool_registry = ToolRegistry()
    tool_registry.register_tool(SafeCalculatorTool())
    executor = ToolExecutor(tool_registry)
    memory = WorkingMemory()
    planner = SimpleReActPlanner(llm, tool_registry)

    # SimpleAgent only ever sees `planner: AbstractPlanner`. Swapping in a
    # different concrete planner (or a custom subclass) requires no change
    # to the agent or to this demo.
    agent = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=memory,
        max_steps=5,
    )

    question = "What is 12 multiplied by 7?"
    print(f"👤 User:  {question}")
    answer = await agent.arun(question)
    print(f"🤖 Agent: {answer}")

    # Peek at the memory the agent just wrote — each assistant turn was
    # serialized by SimpleReActPlanner.format_turn_for_memory, so it's
    # in the exact shape the planner will parse on the next turn.
    print("\n  Assistant turns in memory (each produced by format_turn_for_memory):")
    for i, msg in enumerate(await memory.aget_history()):
        if msg.role == "assistant":
            first_line = msg.content.splitlines()[0]
            print(f"    turn {i}: {first_line}")

    # ======================================================================
    # Part 2 — ainvoke_structured returns a validated Pydantic instance.
    # ======================================================================
    print("\n--- Part 2: ainvoke_structured extracts a validated object ---")

    source_text = "Alice is 30 years old and lives in Denver."
    print(f"Source: {source_text}")

    messages = [
        Message(
            role="user",
            content=(
                "Extract the person described in the following sentence as a "
                f"JSON object.\n\nSentence: {source_text}"
            ),
        )
    ]

    # One call. No manual JSON parsing, no manual retry loop at the caller.
    # The base implementation handles prompt-engineering, parse, validate,
    # and retry-on-failure, raising AdapterError only after max_retries+1
    # attempts fail.
    person = await llm.ainvoke_structured(messages, Person, max_retries=3)
    print(f"Extracted: {person!r}")


if __name__ == "__main__":
    asyncio.run(main())
