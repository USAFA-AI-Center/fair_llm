# <REVIEWED_APPROVED>
# demos/custom_tools/demo_per_run_tool_state.py
"""
Keep a tool's state per agent run, keyed by the run's id.

Overview:
    An expense tool of your own keeps one list of expenses per run and answers
    each call with its own run's running total. The executor awaits the tool's
    on_run_start once per run id, before the run's first model call, with a
    ToolRunContext that carries the run's id, and the tool opens the run's list
    there. Each call then gets a ToolCallContext carrying the same id, and acall
    records under it, so no run touches another's list and a new run's total
    starts from zero. The demo runs the agent twice: the first run records two
    expenses, the second records one. After each run it prints what the tool
    holds under each run id. The tool keeps every run's list for as long as it
    lives.

Teaches:
    - AbstractTool.on_run_start: the hook where a tool opens its per-run state;
        async, returns None
    - ToolRunContext.run_id: an id unique to the run, the same for every tool
        of that run
    - ToolCallContext.run_id: the same id on each call of that run, the key a
        tool's acall reads its state by
    - SideEffect.MUTATING: the declaration of a tool that changes state it
        holds
    - agent.session_log.reset(): the demo resets the agent's log before each
        unrelated run, so neither the tool nor the model carries the last
        run's expenses
    - ToolCallPostEvent.observation: the text each call put in front of the
        model

You will see:
    Each tool call with the observation the model read, then the expenses the
    tool holds under each run id and the agent's answer. The second run's id
    differs from the first, the first run's expenses stay under their own id,
    and the second run's total counts only its own expense.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/custom_tools/demo_per_run_tool_state.py
"""

import asyncio
import os
from typing import Dict, List, Tuple

from pydantic import BaseModel, Field

from fairlib import (
    AbstractTool,
    ChatModel,
    HuggingFaceAdapter,
    ReActPlanner,
    SideEffect,
    SimpleAgent,
    ToolCallContext,
    ToolCallPostEvent,
    ToolOutput,
    ToolRegistry,
    ToolRunContext,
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
    """Records expenses and keeps each run's list under that run's id."""

    name = "record_expense"
    description = (
        "Record one expense and return the running total of the expenses "
        "recorded so far."
    )
    input_schema = ExpenseInput
    output_schema = ExpenseRecorded
    side_effect = SideEffect.MUTATING

    def __init__(self) -> None:
        self.expenses_by_run: Dict[str, List[Tuple[str, float]]] = {}

    async def on_run_start(self, context: ToolRunContext) -> None:
        """Open the expense list of the run that is starting."""
        self.expenses_by_run.setdefault(context.run_id, [])

    async def acall(
        self, tool_input: ExpenseInput, context: ToolCallContext
    ) -> ToolOutput:
        expenses = self.expenses_by_run[context.run_id]
        expenses.append((tool_input.item, tool_input.amount))
        total = 0.0
        for _, amount in expenses:
            total += amount
        return ExpenseRecorded(
            entry=len(expenses),
            item=tool_input.item,
            amount=tool_input.amount,
            run_total=total,
        )


def on_tool_call(event: ToolCallPostEvent) -> None:
    """Print one tool call and the observation the model read for it."""
    print(f"  [{event.tool_name}] {event.tool_input}")
    print(f"    -> {event.observation}")


def build_agent(llm: ChatModel, tool: ExpenseLogTool) -> SimpleAgent:
    """Build an agent whose only tool is the expense log."""
    registry = ToolRegistry()
    registry.register_tool(tool)
    planner = ReActPlanner(llm, registry)
    return SimpleAgent(
        llm,
        planner,
        max_steps=6,
    )


async def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 256}
    )
    tool = ExpenseLogTool()
    agent = build_agent(llm, tool)
    agent.events.subscribe(ToolCallPostEvent, on_tool_call)

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n=== Run {number} ===")
        print(f"Question: {question}")
        # The runs are unrelated: a reset starts each one from an empty
        # session log, so the second run does not read the first run's turns.
        await agent.session_log.reset()
        answer = await agent.arun(question)

        print("The expenses the tool holds, by run id:")
        for run_id, expenses in tool.expenses_by_run.items():
            print(f"  {run_id}:")
            for item, amount in expenses:
                print(f"    {item}: {amount}")
        print(f"Answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
