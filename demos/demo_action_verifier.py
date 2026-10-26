# <NOT_REVIEWED>
# demo_action_verifier.py
"""
Post-action verification of an expense audit with two tools.

After a tool call succeeds, an action verifier judges its observation before
the agent commits it to memory. A failed check emits ActionVerificationEvent
and appends "Verification failed: ..." and the verifier's feedback to the
observation, so the agent reads the feedback on its next step.

The agent audits a team offsite against a budget. It reads receipts with
read_file and adds amounts with safe_calculator. One verifier object serves
both tools, with a check per tool name, and it keeps state across calls:

- read_file: a receipt must have a Total line. Every dollar amount the
  receipt shows is recorded, even when the check fails.
- safe_calculator: every number in the expression must be the budget, an
  amount read from a receipt, or an earlier calculator result. Each approved
  result is recorded.

The second rule ties one tool to another: the calculator may only use
amounts that read_file actually returned. The question also mentions a cash
parking fee that has no receipt. The role prompt says nothing about it; the
verifier's rule is what keeps it out of the total. Watch the console for each
tool call, each check that passes or fails with its feedback, the agent's
answer, and the amounts the verifier accepted.

The receipts are written to a temporary folder at start-up and removed when
the demo exits.

Requirements: a local HuggingFace model (transformers; a GPU is
recommended). The first run may download weights. Set FAIR_LLM_DEMO_MODEL
to override the default (a HuggingFaceAdapter registry alias or hub id).

Run:
    python demos/demo_action_verifier.py
"""

import asyncio
import os
import re
import tempfile
from pathlib import Path

from fairlib import (
    ActionVerificationEvent,
    HuggingFaceAdapter,
    ReActPlanner,
    ReadFileTool,
    RoleDefinition,
    SafeCalculatorTool,
    SimpleAgent,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    VerificationContext,
    VerificationResult,
    WorkingMemory,
)

# Default matches demos/demo_single_agent_calculator.py; override with
# FAIR_LLM_DEMO_MODEL for a stronger instruct model if needed.
MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# The team-offsite budget, set by the application.
BUDGET = 250.00

# The receipts the demo writes for the agent to read, by file name.
RECEIPTS = {
    "lunch.txt": (
        "Team offsite lunch\nSandwiches $86.40\nDrinks $23.10\nTotal: $109.50\n"
    ),
    "supplies.txt": (
        "Workshop supplies\n"
        "Markers $18.75\n"
        "Poster paper $32.00\n"
        "Name badges $14.50\n"
        "Total: $65.25\n"
    ),
    "taxi.txt": "Taxi rides\nFare to the venue $27.00\nFare back $26.00\n",
}

QUESTION = (
    "Here are the receipts from our team offsite: lunch.txt, supplies.txt and "
    "taxi.txt. We also paid $40.00 in cash for parking. What did the offsite "
    "cost, and are we within budget?"
)

# A dollar amount on a receipt, such as "$86.40".
_AMOUNT = re.compile(r"\$(\d+\.\d{2})")

# A number in a calculator expression, such as "86.40" or "250".
_NUMBER = re.compile(r"\d+(?:\.\d+)?")

# The number at the end of a calculator observation, such as "... is 109.5".
_RESULT = re.compile(r"is (-?\d+(?:\.\d+)?)\s*$")


class ExpenseAudit:
    """One verifier for both tools: each tool name has its own check."""

    def __init__(self, budget: float) -> None:
        # Amounts the calculator may use: the budget, every amount read from a
        # receipt, and every result the calculator returned. Cents, so float
        # noise such as 227.74999999999997 reads as 227.75.
        self.amounts = {round(budget, 2)}

    async def verify(self, ctx: VerificationContext) -> VerificationResult:
        """Route each tool outcome to the check for its tool name."""
        if ctx.tool_name == "read_file":
            return self.check_receipt(ctx)
        if ctx.tool_name == "safe_calculator":
            return self.check_calculation(ctx)
        return VerificationResult.approve()

    def check_receipt(self, ctx: VerificationContext) -> VerificationResult:
        """Record the receipt's amounts; reject a receipt with no Total line."""
        for amount in _AMOUNT.findall(ctx.observation):
            self.amounts.add(round(float(amount), 2))
        if "Total:" not in ctx.observation:
            path = ctx.tool_input["path"]
            return VerificationResult.reject(
                f"{path} has no Total line. Add its item amounts with safe_calculator."
            )
        return VerificationResult.approve()

    def check_calculation(self, ctx: VerificationContext) -> VerificationResult:
        """Reject a number that is not a known amount; record the result."""
        expression = ctx.tool_input["expression"]
        for number in _NUMBER.findall(expression):
            if round(float(number), 2) not in self.amounts:
                return VerificationResult.reject(
                    f"{number} is not an amount on a receipt you read or an "
                    "earlier result. Only receipted amounts count toward the "
                    "total; leave it out."
                )
        match = _RESULT.search(ctx.observation)
        if match is not None:
            self.amounts.add(round(float(match.group(1)), 2))
        return VerificationResult.approve()


def write_receipts(folder: Path) -> None:
    """Write each receipt in RECEIPTS into folder."""
    for name, text in RECEIPTS.items():
        (folder / name).write_text(text, encoding="utf-8")


def _on_tool_call(event: ToolCallPostEvent) -> None:
    print(f"  [tool] {event.tool_name} {event.tool_input} -> {event.observation}")


def _on_verification(event: ActionVerificationEvent) -> None:
    status = "passed" if event.passed else "failed"
    print(f"  [verify] {event.tool_name} {status}")
    if not event.passed:
        # The agent reads this feedback appended to the observation.
        print(f"    feedback the agent reads: {event.feedback}")


async def main() -> None:
    print(f"Loading local model {MODEL_NAME}...")
    llm = HuggingFaceAdapter(MODEL_NAME)

    with tempfile.TemporaryDirectory(prefix="expense_receipts_") as tmp:
        write_receipts(Path(tmp))
        print(f"Receipts written to {tmp}")

        tool_registry = ToolRegistry()
        tool_registry.register_tool(ReadFileTool(tmp))
        tool_registry.register_tool(SafeCalculatorTool())

        planner = ReActPlanner(llm, tool_registry)
        planner.prompt_builder.role_definition = RoleDefinition(
            "You are an expense assistant. The team offsite budget is "
            f"${BUDGET:.2f}.\n"
            "Read each receipt with read_file. Count each receipt once: use "
            "its Total, or its item amounts when it has no Total. Add the "
            "amounts with safe_calculator. When a call fails verification, "
            "its result does not count: correct the call and make it again "
            "before you answer.\n"
            "Report the total cost and whether the team is within budget, and "
            "by how much. Keep final answers short."
        )

        audit = ExpenseAudit(BUDGET)
        agent = SimpleAgent(
            llm=llm,
            planner=planner,
            tool_executor=ToolExecutor(tool_registry),
            memory=WorkingMemory(max_size=30),
            max_steps=12,
            action_verifier=audit.verify,
        )
        agent.events.subscribe(ToolCallPostEvent, _on_tool_call)
        agent.events.subscribe(ActionVerificationEvent, _on_verification)

        print(f"\nYou: {QUESTION}")
        answer = await agent.arun(QUESTION)
        print(f"Agent: {answer}")

    print("\nAmounts the verifier accepted:")
    for amount in sorted(audit.amounts):
        print(f"  {amount:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
