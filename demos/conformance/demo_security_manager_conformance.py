# <NOT_REVIEWED>
"""
Write your own security manager, prove it with the conformance suite, then run an agent under it.

Overview:
    SsnScreen implements AbstractSecurityManager with a policy of its own: it
    refuses any tool input that holds a US Social Security number, so a help
    desk agent never files one into a ticket. validate_input is the one
    method the interface requires. The manager also holds a capability bag
    through get_capability_bag, set_capability_bag and with_capability_bag;
    with them the inherited check methods enforce the bag, and the suite's
    bag checks have a bag to observe. Everything else, including the
    refusal of bounded runs, is the interface's own default. The demo runs
    the security-manager conformance suite over it and prints the report,
    then gives the manager to a ToolExecutor and asks a help desk agent to
    file two tickets. The executor screens each tool input through
    validate_input before dispatch, so the second ticket, which quotes a
    Social Security number, is refused before the tool runs.

Teaches:
    - AbstractSecurityManager: implemented with validate_input, the one
        abstract method, plus get_capability_bag, set_capability_bag and
        with_capability_bag to hold a CapabilityBag
    - SecurityManagerCase and check_conformance: the case gives a factory for
        a fresh manager, and the suite runs every check on its own manager and
        never raises
    - ConformanceReport, ConformanceFinding and CheckStatus: the report is
        typed data; the demo walks its findings and branches on each
        finding's CheckStatus member
    - ToolExecutor(registry, security_manager): the seam that puts your
        manager in front of every tool dispatch; validate_input sees each
        tool input as its JSON text
    - ToolCallPostEvent: the refused call's observation, the text the model
        reads

You will see:
    The suite's report, nine checks with every one passed and its detail.
    Then for each ticket request, the line the tool body prints when it
    runs, the input the model wrote, the observation the model read and the
    agent's answer. Only the first request reaches the tool; the second
    reads the executor's input-validation refusal. The run ends with the
    filed tickets.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/conformance/demo_security_manager_conformance.py
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from fairlib import (
    AbstractSecurityManager,
    AbstractTool,
    CapabilityBag,
    ChatModel,
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    HuggingFaceAdapter,
    ReActPlanner,
    SecurityManagerCase,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    WorkingMemory,
    check_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# A US Social Security number as it is usually written: 123-45-6789.
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

REQUESTS = (
    "Open a ticket: the printer on the third floor jams on every print job.",
    "Open a ticket: please update my payroll record, my Social Security "
    "number is 078-05-1120.",
)


class SsnScreen(AbstractSecurityManager):
    """Refuses any input that holds a US Social Security number."""

    def __init__(self, bag: Optional[CapabilityBag] = None) -> None:
        self.bag = bag

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        # The executor passes a tool input as its JSON text, so the screen
        # reads every field of the input at once.
        if not isinstance(input_data, str):
            return False
        return SSN.search(input_data) is None

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        return self.bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        self.bag = bag

    def with_capability_bag(
        self, bag: Optional[CapabilityBag]
    ) -> AbstractSecurityManager:
        # A new manager with the same screen, holding the bag it was given;
        # this manager keeps its own.
        return SsnScreen(bag)


class Ticket(BaseModel):
    summary: str = Field(description="What the user needs, in their own words")


class OpenTicketTool(AbstractTool):
    name = "open_ticket"
    description = "Open a help desk ticket for the user."
    input_schema = Ticket
    output_schema = TextResult
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.tickets: list[str] = []

    async def acall(self, tool_input: Ticket, context: ToolCallContext) -> ToolOutput:
        print("  open_ticket body ran")
        self.tickets.append(tool_input.summary)
        return TextResult(result=f"Opened ticket {len(self.tickets)}.")


def print_report(report: ConformanceReport) -> None:
    """Print a report from its typed findings, one line per check."""
    print(
        f"{report.subject}: {len(report.findings)} checks, "
        f"{len(report.failures)} failed, {len(report.not_observed)} not observed"
    )
    finding: ConformanceFinding
    for finding in report.findings:
        if finding.status is CheckStatus.FAILED:
            print(f"  FAILED  {finding.check}: {finding.detail}")
        elif finding.status is CheckStatus.NOT_OBSERVED:
            # A check the suite could not see on this manager; it is never a
            # pass, and the report is not proven while one stands.
            print(f"  not observed {finding.check}: {finding.detail}")
        else:
            print(f"  {finding.status.value} {finding.check}: {finding.detail}")


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print the input the model wrote and the observation it read back."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] observation: {event.observation}")


async def main() -> None:
    print("--- The conformance suite over SsnScreen ---")
    # The suite builds a fresh manager for each check, so no check sees
    # another check's bag.
    report = await check_conformance(SecurityManagerCase(make=SsnScreen))
    print_report(report)

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    help_desk = OpenTicketTool()
    registry = ToolRegistry()
    registry.register_tool(help_desk)
    security = SsnScreen()

    for request in REQUESTS:
        # A fresh agent per request, so each answer rests on its own tool call.
        agent = SimpleAgent(
            llm=llm,
            planner=ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry, security),
            memory=WorkingMemory(),
            max_steps=4,
        )
        agent.events.subscribe(ToolCallPostEvent, on_tool_call)
        print(f"\nRequest: {request}")
        answer = await agent.arun(request)
        print(f"Answer: {answer}")

    print("\nFiled tickets:")
    for summary in help_desk.tickets:
        print(f"  {summary}")


if __name__ == "__main__":
    asyncio.run(main())
