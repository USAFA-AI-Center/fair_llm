# <NOT_REVIEWED>
# demos/planner/demo_reply_formats.py
"""
Show what each ReActPlanner reply format asks the model to write, and how a reply parses.

Overview:
    One agent answers the same arithmetic question twice. Between the runs
    its planner is swapped: first a ReActPlanner that asks for KEY_VALUE
    replies, then one that asks for JSON_ACTION replies. For each format the
    demo prints the prompt the model read on the agent's first call, prints
    the agent's first reply as its history holds it and the ToolCallBatch
    the session log stored for it, and prints the agent's final answer:
    the agent's last reply, in the same format, calls final_answer and
    parses into a FinalAnswer whose text arun returns. Both planners are
    built with constrained_decoding=False: a constrained call asks for
    JSON_ACTION whatever the reply format, so the KEY_VALUE run would never
    ask for its own format.

Teaches:
    - ReplyFormat.KEY_VALUE: a reply of Thought, Action, tool_name and
        tool_input lines
    - ReplyFormat.JSON_ACTION: a reply of one JSON object holding a thought
        and an action
    - ReActPlanner(reply_format=..., constrained_decoding=False): the format a
        text-path call asks for, fixed for the planner's lifetime
    - SimpleAgent.planner = ...: installs another planner under the
        construction checks; it must share the agent's llm and the executor's
        registry, and the history it reads renders in its format
    - agent.session_log.reset(): run before each run, so neither run reads
        the other's turns
    - SimpleAgent.transcript: messages, the history rendered in the planner's
        format, and records, the steps the session log stored
    - capture_rendered_prompt=True and ModelRequestEvent.rendered: the exact
        prompt the local model read

You will see:
    For each format, the rendered prompt whose Output Format section states
    the format, the agent's first reply in that format, the thought and the
    simple_calculator action it parsed into, and the agent's final answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/planner/demo_reply_formats.py
"""

import asyncio
import os
from typing import List, Union

from fairlib import (
    ChatModel,
    Commit,
    FinalAnswer,
    HuggingFaceAdapter,
    ModelRequestEvent,
    ReActPlanner,
    ReplyFormat,
    SimpleAgent,
    SimpleCalculatorTool,
    ToolCallBatch,
    ToolExecutor,
    ToolRegistry,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "What is 4821 * 37?"


def show_step(step: Union[ToolCallBatch, FinalAnswer]) -> None:
    """Print what a stored plan step holds."""
    if isinstance(step, ToolCallBatch):
        print("--- Parsed into a ToolCallBatch ---")
        print(f"thought: {step.thought.text}")
        for action in step.actions:
            print(f"action:  {action.tool_name} {action.tool_input}")
    else:
        print("--- Parsed into a FinalAnswer ---")
        print(f"text: {step.text}")


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False),
        options={"max_tokens": 256},
        capture_rendered_prompt=True,
    )
    registry = ToolRegistry()
    registry.register_tool(SimpleCalculatorTool())

    # constrained_decoding=False keeps each planner on the text path, where
    # the call asks for the planner's own reply format.
    key_value = ReActPlanner(
        llm, registry, reply_format=ReplyFormat.KEY_VALUE, constrained_decoding=False
    )
    json_action = ReActPlanner(
        llm, registry, reply_format=ReplyFormat.JSON_ACTION, constrained_decoding=False
    )

    agent = SimpleAgent(
        llm,
        key_value,
        tool_executor=ToolExecutor(registry),
        max_steps=4,
    )
    requests: List[ModelRequestEvent] = []
    agent.events.subscribe(ModelRequestEvent, requests.append)

    print(f"\nQuestion: {QUESTION}")
    for planner in (key_value, json_action):
        # The setter refuses, before anything changes, a planner over another
        # llm or registry, or one stating fewer calls per turn than a step the
        # log holds; this one shares both and states the same count, so it is
        # installed.
        agent.planner = planner
        print(f"\n=== {planner.reply_format.name} ===")

        # A reset empties the view, so each run reads only its own question.
        # Without it the second planner would read the first run's steps too,
        # rendered again in its own format.
        await agent.session_log.reset()
        requests.clear()
        answer = await agent.arun(QUESTION)

        print("--- The prompt the model read on the agent's first call ---")
        print(requests[0].rendered)

        # The agent's first reply as its history holds it, rendered in the
        # planner's format, then the step the session log stored for it.
        print("--- The agent's first reply, as its history holds it ---")
        print(next(m.text for m in agent.transcript.messages if m.role == "assistant"))
        show_step(
            next(
                record.content
                for record in agent.transcript.records
                if isinstance(record, Commit) and record.kind == "step"
            )
        )

        print(f"--- The agent's final answer, after {len(requests)} model calls ---")
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
