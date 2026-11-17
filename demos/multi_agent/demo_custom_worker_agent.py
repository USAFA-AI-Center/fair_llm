# demos/multi_agent/demo_custom_worker_agent.py
"""
Write your own worker agent by subclassing AbstractAgent, then let a manager delegate to it.

Overview:
    The demo writes GlossaryWriter, an AbstractAgent of its own with no tools
    and no planner: each run is one model call that answers the subtask in the
    role the agent was given. The role is a plain attribute it declares, and
    the same text is the description the manager reads for the worker.
    WorkerAgentTool wraps the worker as a tool whose input adds the reader the
    entries are written for, and its compose_task folds that field into the
    task text the worker runs. build_worker_manager builds a manager over it,
    and the manager delegates a glossary task to it.

Teaches:
    - AbstractAgent: subclass it and implement arun, its one abstract method,
        which returns the final answer as a non-empty str
    - normalize_user_input: turns what arun received into a user Message and its
        text, and refuses anything that is not a user turn
    - AbstractAgent.role_description: a declared attribute, None until the worker
        is given its role
    - ChatModel.ainvoke: the worker's one model call per run
    - WorkerAgentTool(worker, name=, description=): wraps any AbstractAgent as a
        tool a manager calls
    - WorkerSubtaskInput, input_schema= and compose_task=: an input with a
        field of your own, and the callable that turns it into the worker's task
    - build_worker_manager(llm, worker_tools): the manager, a plain
        SimpleAgent over the worker tools
    - ToolCallPostEvent: the observation each delegation hands the manager

You will see:
    The worker's role before and after it is set, then the manager's run: each
    task the worker receives, with its reader folded in, and the reply its one
    model call wrote, the observation the manager's model reads for that
    delegation, and the manager's final answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/multi_agent/demo_custom_worker_agent.py
"""

import asyncio
import os
from typing import cast

from pydantic import BaseModel, Field

from fairlib import (
    AbstractAgent,
    AgentEventBus,
    ChatModel,
    ConfigurationError,
    HuggingFaceAdapter,
    Message,
    ToolCallPostEvent,
    WorkerAgentTool,
    WorkerSubtaskInput,
    build_worker_manager,
    normalize_user_input,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

TASK = "Write glossary entries for the terms 'latency' and 'throughput'."


class GlossaryWriter(AbstractAgent):
    """A worker of your own: one model call per run, in the role it was given."""

    def __init__(self, llm: ChatModel) -> None:
        self.llm = llm

    async def arun(self, user_input: object, *, resume: bool = False) -> str:
        # The worker keeps no conversation, so resume has nothing to resume.
        # A run's generation options need no line here: the chat model reads
        # them from the scope the manager's run opened.
        _, subtask = normalize_user_input(user_input)
        print(f"  [worker] subtask: {subtask}")
        if self.llm is None:
            raise ConfigurationError("GlossaryWriter needs a model to run.")
        reply = await self.llm.ainvoke(
            [
                Message.system(self.role_description or ""),
                Message.user(subtask),
            ]
        )
        print(f"  [worker] reply:   {reply.text}")
        return reply.text.strip()


class GlossaryRequest(WorkerSubtaskInput):
    """What the manager's model fills to delegate: the subtask and its reader."""

    audience: str = Field(
        default="a first-year cadet", description="Who the entries are written for."
    )


def glossary_task(request: BaseModel) -> str:
    """The task text the worker reads: the subtask with its reader folded in."""
    glossary = cast(GlossaryRequest, request)
    return f"{glossary.subtask} Write for {glossary.audience}."


def print_observation(event: ToolCallPostEvent) -> None:
    print(f"  [manager reads] {event.tool_name}: {event.observation}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    writer = GlossaryWriter(llm)
    print(f"Worker role, unset: {writer.role_description}")
    writer.role_description = (
        "Glossary writer: writes a one-sentence, plain-language definition "
        "of one technical term."
    )
    print(f"Worker role, set:   {writer.role_description}")

    # The worker's role is also what the manager's model reads about it in
    # the rendered tool catalog.
    glossary_tool = WorkerAgentTool(
        writer,
        name="glossary_writer",
        description=writer.role_description,
        input_schema=GlossaryRequest,
        # The worker runs on text: compose_task folds the reader into it.
        compose_task=glossary_task,
    )

    bus = AgentEventBus()
    bus.subscribe(ToolCallPostEvent, print_observation)
    manager = build_worker_manager(llm, [glossary_tool], events=bus)

    print(f"\nYou: {TASK}")
    answer = await manager.arun(TASK)
    print(f"\nManager: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
