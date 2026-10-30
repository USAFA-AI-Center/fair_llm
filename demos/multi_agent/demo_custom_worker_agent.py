# <NOT_REVIEWED>
"""
Write your own worker agent by subclassing BaseAgent, then let a manager delegate to it.

Overview:
    The demo writes GlossaryWriter, a BaseAgent of its own with no tools and
    no planner: each run is one model call that answers the subtask in the
    role the agent was given. The role is set through the role_description
    setter, and the same text is the description the manager reads for the
    worker. WorkerAgentTool wraps the worker as a tool, build_worker_manager
    builds a manager over it, and the manager delegates a glossary task to
    it.

Teaches:
    - BaseAgent: subclass it and implement arun, its one abstract method,
        which returns the final answer as a non-empty str
    - BaseAgent.role_description: unset it reads the default; the setter
        gives the worker its role
    - AbstractChatModel.ainvoke: the worker's one model call per run
    - WorkerAgentTool(worker, name=, description=): wraps any BaseAgent as a
        tool a manager calls
    - build_worker_manager(llm, worker_tools): the manager, a plain
        SimpleAgent over the worker tools
    - ToolCallPostEvent: the observation each delegation hands the manager

You will see:
    The worker's role before and after the setter, then the manager's run:
    each subtask the worker receives and the reply its one model call wrote,
    the observation the manager's model reads for that delegation, and the
    manager's final answer.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/multi_agent/demo_custom_worker_agent.py
"""

import asyncio
import os
from typing import Any, Mapping, Optional, Union

from fairlib import (
    AbstractChatModel,
    AgentEventBus,
    BaseAgent,
    HuggingFaceAdapter,
    Message,
    ToolCallPostEvent,
    WorkerAgentTool,
    build_worker_manager,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

TASK = "Write glossary entries for the terms 'latency' and 'throughput'."


class GlossaryWriter(BaseAgent):
    """A worker of your own: one model call per run, in the role it was given."""

    def __init__(self, llm: AbstractChatModel) -> None:
        self.llm = llm

    async def arun(
        self,
        user_input: Union[str, Message],
        *,
        resume: bool = False,
        generation_options: Optional[Mapping[str, Any]] = None,
    ) -> str:
        # The worker keeps no conversation, so resume has nothing to resume.
        # generation_options needs no line here: BaseAgent runs this body
        # inside the options' scope, and the chat model applies them.
        if isinstance(user_input, Message):
            subtask = user_input.content
        else:
            subtask = user_input
        print(f"  [worker] subtask: {subtask}")
        reply = await self.llm.ainvoke(
            [
                Message(role="system", content=self.role_description),
                Message(role="user", content=subtask),
            ]
        )
        print(f"  [worker] reply:   {reply.content}")
        return reply.content.strip()


def print_observation(event: ToolCallPostEvent) -> None:
    print(f"  [manager reads] {event.tool_name}: {event.observation}")


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 512, "do_sample": False}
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
        writer, name="glossary_writer", description=writer.role_description
    )

    bus = AgentEventBus()
    bus.subscribe(ToolCallPostEvent, print_observation)
    manager = build_worker_manager(llm, [glossary_tool], events=bus)

    print(f"\nYou: {TASK}")
    answer = await manager.arun(TASK)
    print(f"\nManager: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
