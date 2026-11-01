# <NOT_REVIEWED>
"""
Write your own communicator by implementing AbstractCommunicator, prove it, then hand it to a manager.

Overview:
    The demo writes MailboxCommunicator, which keeps one mailbox per
    registered agent id in this process, runs the conformance suite over it
    and prints the report. It then passes one that prints each delivery to
    build_worker_manager, which hands it to every worker tool. At the start
    of a delegation fairlib registers the manager's id and the worker's id
    on it, so the demo never registers anyone. When the delegation finishes,
    fairlib posts the worker's summary on it with asend_message, addressed
    to the manager's id. After the run, main reads the manager's mailbox
    back with areceive_message.

Teaches:
    - AbstractCommunicator: aregister_agent, asend_message, areceive_message
        and abroadcast, the four async methods every communicator implements
    - CommunicatorCase and check_conformance: make builds a fresh
        communicator for each check, so no check sees another's mail
    - build_worker_manager(communicator=, parent_agent_id=): the seam a
        communicator is passed to, and the id the worker summaries are
        addressed to
    - Message: the role "tool" summary fairlib posts, named for the worker
        tool, with the delegation's details in its metadata

You will see:
    The suite's report, thirteen checks with every one passed. Then the
    summary arriving in the manager's mailbox while the manager runs, the
    manager's final answer, then each message read back from the mailbox:
    whether it is a worker summary, its role, name, content and metadata.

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
from typing import Deque, Dict, Optional

from fairlib import (
    AbstractCommunicator,
    ChatModel,
    CommunicatorCase,
    ConfigurationError,
    HuggingFaceAdapter,
    Message,
    ReActPlanner,
    SafeCalculatorTool,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    ToolResultBlock,
    WorkerAgentTool,
    WorkingMemory,
    build_worker_manager,
    check_conformance,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

MANAGER_ID = "manager"
QUESTION = "What is 37 * 43?"


class MailboxCommunicator(AbstractCommunicator):
    """One mailbox per registered agent id, kept in this process.

    With print_deliveries on, each delivery is printed; the suite's many
    checks run with it off.
    """

    def __init__(self, print_deliveries: bool = False) -> None:
        self.print_deliveries = print_deliveries
        self.mailboxes: Dict[str, Deque[Message]] = {}

    def _deliver(self, agent_id: str, message: Message) -> None:
        if self.print_deliveries:
            print(f"  [mailbox] {message.role} message for {agent_id}: {message.text}")
        self.mailboxes[agent_id].append(message)

    async def aregister_agent(self, agent_id: str) -> None:
        # Registering an id again keeps the mail already in its mailbox.
        self.mailboxes.setdefault(agent_id, deque())

    async def asend_message(self, recipient_agent_id: str, message: Message) -> None:
        if recipient_agent_id not in self.mailboxes:
            raise ConfigurationError(
                f"No mailbox is registered for {recipient_agent_id}."
            )
        self._deliver(recipient_agent_id, message)

    async def areceive_message(self, agent_id: str) -> Optional[Message]:
        mailbox = self.mailboxes.get(agent_id)
        if not mailbox:
            return None
        return mailbox.popleft()

    async def abroadcast(self, message: Message, *, sender_id: str) -> None:
        for agent_id in self.mailboxes:
            if agent_id != sender_id:
                self._deliver(agent_id, message)


def build_analyst(llm: ChatModel) -> SimpleAgent:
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
    print("--- The conformance suite over MailboxCommunicator ---")
    report = await check_conformance(CommunicatorCase(make=MailboxCommunicator))
    print(report.render())

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )

    analyst = build_analyst(llm)
    analyst_tool = WorkerAgentTool(
        analyst, name="analyst", description=analyst.role_description
    )

    mailbox = MailboxCommunicator(print_deliveries=True)
    manager = build_worker_manager(
        llm, [analyst_tool], communicator=mailbox, parent_agent_id=MANAGER_ID
    )

    print(f"\nYou: {QUESTION}")
    answer = await manager.arun(QUESTION)
    print(f"Manager: {answer}")

    print(f"\nThe {MANAGER_ID} mailbox, read back:")
    message = await mailbox.areceive_message(MANAGER_ID)
    while message is not None:
        # A mailbox may hold other messages too; a worker summary is the
        # role "tool" one, a tool's result posted with no call to answer.
        if message.role == "tool":
            print("  A worker summary")
        else:
            print("  A message")
        print(f"  role:    {message.role}")
        # A message holds blocks, and the tool's name is on its result block.
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                print(f"  name:    {block.name}")
        print(f"  content: {message.text}")
        print("  metadata:")
        for key, value in message.metadata.items():
            print(f"    {key}: {value}")
        message = await mailbox.areceive_message(MANAGER_ID)


if __name__ == "__main__":
    asyncio.run(main())
