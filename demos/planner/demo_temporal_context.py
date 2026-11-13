# <REVIEWED_APPROVED>
# demos/planner/demo_temporal_context.py
"""
Tell the model what time it is with the Current Time section of the system prompt.

Overview:
    A model has no clock: it knows the date and time only when the prompt
    states them. A PromptBuilder whose temporal_context is True renders a
    Current Time section after the role, read from the local clock as the
    prompt renders. The demo asks the same question twice, once through a
    builder with the section and once through a builder without it.

Teaches:
    - PromptBuilder.temporal_context: True adds the Current Time section,
        False leaves it out
    - ReActPlanner(prompt_builder=...): the planner renders its system
        prompt from the builder you pass
    - capture_rendered_prompt=True and ModelRequestEvent.rendered: the exact
        prompt the local model read

You will see:
    The local clock as the demo starts, then for each builder the opening of
    the rendered prompt and the model's answer: the date, time and weekday
    of this run when the section is there, and no date of its own when it
    is not.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_temporal_context.py
"""

import asyncio
import os
from datetime import datetime
from typing import List

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    ModelRequestEvent,
    PromptBuilder,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is the date and time right now, and what day of the week is it?"


def build_agent(llm: ChatModel, temporal_context: bool) -> SimpleAgent:
    """Build a tool-free agent whose prompt builder carries the given time switch."""
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition("You are a helpful assistant.")
    builder.temporal_context = temporal_context
    planner = ReActPlanner(llm, prompt_builder=builder)
    return SimpleAgent(llm, planner, max_steps=3)


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False),
        options={"max_tokens": 256},
        capture_rendered_prompt=True,
    )
    now = datetime.now().astimezone()
    print(f"\nThe local clock reads {now:%A, %Y-%m-%d %H:%M:%S %z}.")
    print(f"Question: {QUESTION}")

    for temporal_context in (True, False):
        print(f"\n=== PromptBuilder.temporal_context={temporal_context} ===")
        agent = build_agent(llm, temporal_context)
        requests: List[ModelRequestEvent] = []
        agent.events.subscribe(ModelRequestEvent, requests.append)
        answer = await agent.arun(QUESTION)

        rendered = requests[0].rendered or ""
        opening, _, rest = rendered.partition("# --- Output Format ---")
        print("--- The opening of the prompt the model read ---")
        print(opening.rstrip())
        print(f"[then the Output Format section and the question, {len(rest)} chars]")
        print("--- The model's answer ---")
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
