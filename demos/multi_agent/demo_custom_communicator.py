# <NOT_REVIEWED>
"""
Write your own communicator by implementing AbstractCommunicator, then hand it to a manager.

Overview:
    The demo writes MailboxCommunicator, which keeps one mailbox per agent
    id in this process and prints each message as it is delivered. It is
    passed to build_worker_manager, which hands it to every worker tool.
    When a delegation finishes, fairlib posts the worker's summary on it
    with asend_message, addressed to the manager's id. After the run, main
    reads the manager's mailbox back with receive_message.

Teaches:
    - AbstractCommunicator: send_message, asend_message, receive_message,
        areceive_message and broadcast, the five methods every communicator
        implements
    - build_worker_manager(communicator=, parent_agent_id=): the seam a
        communicator is passed to, and the id the worker summaries are
        addressed to
    - Message: the role "tool" summary fairlib posts, named for the worker
        tool, with the delegation's details in its metadata
    - WORKER_SUMMARY_MARKER_KEY and has_marker: the metadata key that marks
        a message as a worker summary, and the check that reads it

You will see:
    The summary arriving in the manager's mailbox while the manager runs,
    the manager's final answer, then each message read back from the
    mailbox: whether it is a worker summary, its role, name, content and
    metadata.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/multi_agent/demo_custom_communicator.py
"""

import asyncio
import os
from collections import deque
from typing import Deque, Dict, Optional, Sequence

from fairlib import (
    WORKER_SUMMARY_MARKER_KEY,
    AbstractChatModel,
    AbstractCommunicator,
    HuggingFaceAdapter,
    Message,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
    has_marker,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

MANAGER_ID = "manager"
QUESTION = "What is 37 * 43?"


class MailboxCommunicator(AbstractCommunicator):
    """One mailbox per agent id, kept in this process; each delivery is printed.

    broadcast reaches the agent ids the communicator is built with.
    """

    def __init__(self, agent_ids: Sequence[str]) -> None:
        self.agent_ids = list(agent_ids)
        self.mailboxes: Dict[str, Deque[Message]] = {}

    def send_message(self, recipient_agent_id: str, message: Message) -> None:
        print(
            f"  [mailbox] {message.role} message for {recipient_agent_id}: "
            f"{message.content}"
        )
        if recipient_agent_id not in self.mailboxes:
            self.mailboxes[recipient_agent_id] = deque()
        self.mailboxes[recipient_agent_id].append(message)

    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        self.send_message(recipient_agent_id, message)

    def receive_message(self, agent_id: str) -> Optional[Message]:
        mailbox = self.mailboxes.get(agent_id)
        if not mailbox:
            return None
        return mailbox.popleft()

    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        return self.receive_message(agent_id)

    def broadcast(self, message: Message) -> None:
        for agent_id in self.agent_ids:
            self.send_message(agent_id, message)


def build_analyst(llm: AbstractChatModel) -> SimpleAgent:
    """An ordinary worker agent with a calculator."""
    registry = ToolRegistry()
    registry.register_tool(SafeCalculatorTool())
    return SimpleAgent(
        llm,
        ReActPlanner(llm, registry),
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        stateless=True,
        role_description="Analyst: works out one math question with a calculator.",
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 512, "do_sample": False}
    )

    analyst = build_analyst(llm)
    analyst_tool = WorkerAgentTool(
        analyst, name="analyst", description=analyst.role_description
    )

    mailbox = MailboxCommunicator(agent_ids=[MANAGER_ID, "analyst"])
    manager = build_worker_manager(
        llm, [analyst_tool], communicator=mailbox, parent_agent_id=MANAGER_ID
    )

    print(f"\nYou: {QUESTION}")
    answer = await manager.arun(QUESTION)
    print(f"Manager: {answer}")

    print(f"\nThe {MANAGER_ID} mailbox, read back:")
    message = mailbox.receive_message(MANAGER_ID)
    while message is not None:
        # A mailbox may hold other messages too; the marker key in the
        # metadata is what tells a worker summary apart.
        if has_marker(message, WORKER_SUMMARY_MARKER_KEY):
            print("  A worker summary")
        else:
            print("  A message")
        print(f"  role:    {message.role}")
        print(f"  name:    {message.name}")
        print(f"  content: {message.content}")
        print("  metadata:")
        for key, value in message.metadata.items():
            print(f"    {key}: {value}")
        message = mailbox.receive_message(MANAGER_ID)


if __name__ == "__main__":
    asyncio.run(main())
