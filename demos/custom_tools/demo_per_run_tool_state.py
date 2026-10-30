# <NOT_REVIEWED>
"""
Keep a tool's state for one agent run and start it again at the next with on_run_start.

Overview:
    An expense tool of your own keeps the expenses of the current run and
    answers each call with the run's running total. SimpleAgent calls the
    tool's on_run_start once at the start of every run, before the run's
    first model call, with a ToolRunContext that carries the run's id. The
    tool clears its list there, so a new run's total starts from zero. The
    demo runs the agent twice: the first run records two expenses, the
    second records one. After each run it prints the run id the tool was
    given and the expenses the tool holds, which stay readable until the
    next run starts.

Teaches:
    - AbstractTool.on_run_start: the hook where a tool starts its per-run
        state again; synchronous, returns None, does no I/O
    - ToolRunContext.run_id: an id unique to the run, the same for every tool
        of that run
    - SideEffect.MUTATING: the declaration of a tool that changes state it
        holds
    - SimpleAgent(stateless=True): unrelated runs start from empty memory as
        well, so neither the tool nor the model carries the last run's
        expenses
    - ToolCallPostEvent.observation: the text each call put in front of the
        model

You will see:
    Each tool call with the observation the model read, then the run id the
    tool was given, the expenses it holds and the agent's answer. The second
    run's id differs from the first and its total counts only its own
    expense.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/custom_tools/demo_per_run_tool_state.py
"""

import asyncio
import os
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    HuggingFaceAdapter,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    ToolCallPostEvent,
    ToolOutput,
    ToolRegistry,
    ToolRunContext,
    WorkingMemory,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

QUESTIONS = (
    "Record my lunch for $12.50 and a book for $30, one expense per call, "
    "then tell me the running total.",
    "Record a taxi ride for $25, then tell me the running total.",
)


class ExpenseInput(BaseModel):
    """One expense to record."""

    item: str = Field(description="What the money was spent on")
    amount: float = Field(description="The amount spent, in dollars")


class ExpenseRecorded(ToolOutput):
    """The recorded expense and the total of every expense this run recorded."""

    entry: int
    item: str
    amount: float
    run_total: float


class ExpenseLogTool(AbstractTool):
    """Records expenses and keeps the running total of the current run."""

    name = "record_expense"
    description = (
        "Record one expense and return the running total of the expenses "
        "recorded so far."
    )
    input_schema = ExpenseInput
    output_schema = ExpenseRecorded
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.run_id: Optional[str] = None
        self.expenses: List[Tuple[str, float]] = []

    def on_run_start(self, context: ToolRunContext) -> None:
        """Start a new expense list for the run that is starting."""
        self.run_id = context.run_id
        self.expenses = []

    async def acall(self, tool_input: ExpenseInput) -> ToolOutput:
        self.expenses.append((tool_input.item, tool_input.amount))
        total = 0.0
        for _, amount in self.expenses:
            total += amount
        return ExpenseRecorded(
            entry=len(self.expenses),
            item=tool_input.item,
            amount=tool_input.amount,
            run_total=total,
        )


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call and the observation the model read for it."""
    print(f"  [{event.tool_name}] {event.tool_input}")
    print(f"    -> {event.observation}")


def build_agent(llm: HuggingFaceAdapter, tool: ExpenseLogTool) -> SimpleAgent:
    """Build an agent whose only tool is the expense log."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    planner = ReActPlanner(llm, registry)
    # stateless=True clears memory at the start of each run, so the second
    # run does not read the first run's turns.
    return SimpleAgent(
        llm,
        planner,
        WorkingMemory(),
        max_steps=6,
        stateless=True,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = HuggingFaceAdapter(
        MODEL_NAME, options={"max_tokens": 256, "do_sample": False}
    )
    tool = ExpenseLogTool()
    agent = build_agent(llm, tool)
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n=== Run {number} ===")
        print(f"Question: {question}")
        answer = await agent.arun(question)

        # What the run left in the tool stays readable until the next run
        # calls on_run_start.
        print(f"The run id on_run_start gave the tool: {tool.run_id}")
        print("The expenses the tool holds:")
        for item, amount in tool.expenses:
            print(f"  {item}: {amount}")
        print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
