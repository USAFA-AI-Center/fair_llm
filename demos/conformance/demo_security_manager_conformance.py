# <NOT_REVIEWED>
"""
Give a security manager a policy of your own, prove it with the conformance suite, then run an agent under it.

Overview:
    refuse_ssn is an input screen with a policy of its own: it rejects any
    text that holds a US Social Security number, so a help desk agent never
    files one into a ticket. The manager is built with it as its
    input_screen. Everything else, the capability bag and the checks that
    enforce it included, is the manager's own, and bounded runs go to the
    LocalWorkspace it is given. The demo proves refuse_ssn with the input
    screen suite and the manager with the security-manager suite, prints
    both reports, then gives the manager to a ToolExecutor and asks a help
    desk agent to file two tickets.
    A screen passed to the manager judges each user turn before its run
    starts, each tool input before dispatch and each tool result before the
    model reads it. So the request for the second ticket, which quotes a
    Social Security number, is refused before the run starts: arun raises
    InvalidAgentInputError, and neither the model nor the tool ever reads
    the number.

Teaches:
    - SecurityManager(input_screen=): the InputScreen the manager screens
        each user turn, tool input and tool result with, and the workspace it
        is built over, here a LocalWorkspace
    - InputScreenCase and check_conformance: the case gives the screen, a
        text it must approve and one it must reject, and declares with
        never_fails that no text makes it fail; the suite checks the screen
        against the InputScreen contract
    - SecurityManagerCase and check_conformance: the case gives a factory for
        a fresh manager, and the suite runs every check on its own manager and
        never raises
    - ConformanceReport, ConformanceFinding and CheckStatus: the report is
        typed data; the demo walks its findings and branches on each
        finding's CheckStatus member
    - ToolExecutor(registry, security_manager): the seam that puts your
        manager in front of every tool dispatch; its input screen reads each
        tool input as its JSON text
    - InvalidAgentInputError: what arun raises when the screen rejects the
        request itself; no run starts and nothing is written to the session
        log
    - ToolCallPostEvent: the call's input and the tool's result, which the
        input screen then judges before the model reads it

You will see:
    The input screen suite's report on refuse_ssn, eight checks with none
    failed: it approves the clean text and rejects the flagged one with a str
    reason, and the failure row is not applicable, since the case declares
    that the screen never fails.
    Then the manager suite's report, eight checks with none failed, each with
    its detail: one is not applicable, since this workspace reaches every
    isolation level and leaves no refusal to prove, and the rest passed.
    Then for the first ticket request, the line the tool body prints when it
    runs, the input the model wrote, the tool's result and the agent's
    answer. The request carrying the Social Security number never reaches
    the model: the log carries the screen's reason in the line "The input
    screen refused the request, so no run starts: It holds a Social Security
    number.", and in place of an answer the demo prints the refusal arun
    raised, which names neither the number nor the screen's reason. The run
    ends with the filed tickets: only the first.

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

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    CheckStatus,
    ConformanceFinding,
    ConformanceReport,
    HuggingFaceAdapter,
    InputScreenCase,
    InvalidAgentInputError,
    LocalWorkspace,
    ReActPlanner,
    SecurityManager,
    SecurityManagerCase,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolCallPostEvent,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    Verdict,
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


async def refuse_ssn(text: str) -> Verdict:
    """An InputScreen that rejects any text holding a US Social Security number."""
    # A user turn reaches the screen as the request text, a tool input as its
    # JSON text, so every field of the input at once, and a tool result as the
    # text the model would read.
    if SSN.search(text):
        return Verdict.reject("It holds a Social Security number.")
    return Verdict.approve()


def make_manager() -> SecurityManager:
    """A fresh manager, for the suite to build one per check."""
    # The manager runs bounded and isolated work on the workspace it is given, here this host.
    return SecurityManager(LocalWorkspace(), input_screen=refuse_ssn)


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
    """Print the input the model wrote and the tool's result, before the screen judges it."""
    print(f"  [{event.tool_name}] input: {event.tool_input}")
    print(f"  [{event.tool_name}] result: {event.observation}")


async def main() -> None:
    print("--- The input screen suite over refuse_ssn ---")
    screen_report = await check_conformance(
        InputScreenCase(
            make=lambda: refuse_ssn,
            clean="My printer jams.",
            flagged="My Social Security number is 078-05-1120.",
            never_fails=True,
        )
    )
    print_report(screen_report)

    print("\n--- The conformance suite over a manager screening with refuse_ssn ---")
    # The suite builds a fresh manager for each check, so no check sees
    # another check's bag.
    report = await check_conformance(SecurityManagerCase(make=make_manager))
    print_report(report)

    print(f"\nLoading {MODEL_NAME} via the HuggingFaceAdapter...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    help_desk = OpenTicketTool()
    registry = ToolRegistry()
    registry.register_tool(help_desk)
    security = make_manager()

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
        try:
            answer = await agent.arun(request)
        except InvalidAgentInputError as refusal:
            # The screen rejected the request itself, so no run started: the
            # model never read it and no tool ran.
            print(f"Refused: {refusal}")
            continue
        print(f"Answer: {answer}")

    print("\nFiled tickets:")
    for summary in help_desk.tickets:
        print(f"  {summary}")


if __name__ == "__main__":
    asyncio.run(main())
