# <NOT_REVIEWED>
# demos/planner/demo_temporal_context.py
"""
Tell the model what time it is with the Current Time section of the system prompt.

Overview:
    A model has no clock: it knows today's date only when the prompt states
    it. PromptBuilder renders a Current Time section after the role when its
    temporal_context switch resolves on. The setting prompts.temporal_context
    turns the section on for every builder, the builder's own switch beats
    the setting with True or False, and None, the default, follows the
    setting. The setting prompts.temporal_context_time pins the instant the
    section states, so this run is reproducible; without it the section
    reads the clock at each render. The same date question runs three
    times, each under settings_overlay, and each run prints the opening of
    the prompt the model read and the model's answer.

Teaches:
    - PromptBuilder.temporal_context: the builder's switch; True or False
        beats the setting, None follows it
    - prompts.temporal_context: the setting that turns the Current Time
        section on for every builder that does not say otherwise; off by
        default
    - prompts.temporal_context_time: the setting that pins the instant the
        section states, an ISO-8601 time with its UTC offset
    - settings_overlay: sets both settings for one block and restores them
    - ReActPlanner(prompt_builder=...): the planner renders its system
        prompt from the builder you pass
    - capture_rendered_prompt=True and ModelRequestEvent.rendered: the exact
        prompt the local model read

You will see:
    For each run, the setting and the builder's switch, the opening of the
    rendered prompt with or without its Current Time section, and the
    model's answer: the pinned date when the section is there, and no date
    of its own when it is not.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_temporal_context.py
"""

import asyncio
import os
from typing import List, Optional

from fairlib import (
    ChatModel,
    HuggingFaceAdapter,
    ModelRequestEvent,
    PromptBuilder,
    ReActPlanner,
    RoleDefinition,
    SimpleAgent,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is today's date, and what day of the week will it be tomorrow?"

# The instant the Current Time section states while the setting pins it.
PINNED_TIME = "2026-07-04T09:30:00-06:00"

# Each run: the setting prompts.temporal_context, then the builder's switch.
RUNS = (
    (True, None),
    (True, False),
    (False, True),
)


def build_agent(llm: ChatModel, temporal_context: Optional[bool]) -> SimpleAgent:
    """Build a tool-free agent whose prompt builder carries the given time switch."""
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition(
        "You are a helpful assistant. Answer in one or two sentences. "
        "If you do not know a fact, say that you do not know it."
    )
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
    print(f"\nQuestion: {QUESTION}")

    for setting, switch in RUNS:
        print(
            f"\n=== prompts.temporal_context={setting}, "
            f"PromptBuilder.temporal_context={switch} ==="
        )
        agent = build_agent(llm, switch)
        requests: List[ModelRequestEvent] = []
        agent.events.subscribe(ModelRequestEvent, requests.append)

        # The settings are read when the prompt renders, inside arun, so the
        # run stays inside the block.
        overlay = {
            "prompts.temporal_context": setting,
            "prompts.temporal_context_time": PINNED_TIME,
        }
        with settings_overlay(overlay):
            answer = await agent.arun(QUESTION)

        # The prompt opens with the role, the Current Time section when it
        # is on, and the tool catalog. The Output Format section and the
        # question follow.
        rendered = requests[0].rendered or ""
        opening, _, rest = rendered.partition("# --- Output Format ---")
        print("--- The opening of the prompt the model read ---")
        print(opening.rstrip())
        print(f"[then the Output Format section and the question, {len(rest)} chars]")
        print("--- The model's answer ---")
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
