# <NOT_REVIEWED>
# demos/usage_telemetry/demo_token_cost_budgeting.py
"""
CostBudget lets a model call through, then refuses the next, and names the ceiling it hit.

Overview:
    A SimpleAgent runs under a CostBudget whose session ceiling and day
    ceiling are both above one call's estimate and below two. The first call
    runs, and its spend is settled from the reported token usage into the
    session total and into a day ledger file. The next call is refused; the
    session ceiling is checked first, so the refusal names it. A second
    budget is then built from settings on the same ledger, as another
    process would build one: its session has spent nothing, its day spend
    is read from the ledger, and its first call is refused on the day
    ceiling. Last, a security manager allows one EXTERNAL tool call and
    refuses the second. Each refusal is routed by its BudgetScope.

Teaches:
    - CostBudget(session_usd_ceiling=, day_usd_ceiling=, pricing=, ledger=):
        a session ceiling, and a UTC-day ceiling shared through a ledger by
        every budget on it
    - FileCostLedger: the shipped ledger, a JSON file on this host
    - CostRates: the shipped pricing, per-token prices behind every estimate
        and settle
    - CostBudget.estimate_call_usd: the pre-call estimate of a message list
    - CostBudget.cost_usd: a call's Usage priced by the budget's pricing
    - CostBudget.from_settings: a budget built from limits.budget.*, set
        here for one block with settings_overlay
    - BudgetExceededError, BudgetExceededEvent: the typed refusal and its event
    - BudgetScope: which ceiling a refusal names (SESSION, DAY, EXTERNAL_TOOL)
    - SecurityManager(external_call_ceiling=): caps calls to tools declared
        SideEffect.EXTERNAL

You will see:
    The estimate of the question alone, then the first call's Usage priced
    by the pricing beside the settled session and day totals. The second call
    refused on scope session, with the estimate of the whole prompt the
    model would have read. The second budget's session and day spend, and
    its first call refused on scope day. Then the second EXTERNAL tool call
    refused on scope external_tool.

Prerequisites:
    - Packages: pip install "fair-llm[local]"
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/usage_telemetry/demo_token_cost_budgeting.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from pydantic import BaseModel

from fairlib import (
    AbstractTool,
    BudgetExceededError,
    BudgetExceededEvent,
    BudgetScope,
    ChatModel,
    CostBudget,
    CostRates,
    FileCostLedger,
    HuggingFaceAdapter,
    LocalWorkspace,
    Message,
    ModelInvocationEvent,
    ReActPlanner,
    SecurityManager,
    SideEffect,
    SimpleAgent,
    TextResult,
    ToolCallContext,
    ToolExecutor,
    ToolOutput,
    ToolRegistry,
    settings_overlay,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
QUESTION = "Reply with exactly the word ok."
USD_PER_PROMPT_TOKEN = 0.001
USD_PER_COMPLETION_TOKEN = 0.002
# One call's estimate at these rates is about 0.32 USD, so a 0.5 USD
# ceiling lets one call through and refuses the second.
CEILING_USD = 0.5


class NoInput(BaseModel):
    pass


class PingTool(AbstractTool):
    name = "external_ping"
    description = "counts against the EXTERNAL budget"
    input_schema = NoInput
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: NoInput, context: ToolCallContext) -> ToolOutput:
        return TextResult(result="pong")


def report_exceeded(event: BudgetExceededEvent) -> None:
    """Print the event a budget publishes the first time a ceiling is crossed."""
    print(
        f"  BudgetExceededEvent: scope={event.scope.value} limit={event.limit} "
        f"observed={event.observed:.4f}"
    )


def report_refusal(exc: BudgetExceededError) -> None:
    """Print a refusal and the ceiling its scope names."""
    print(f"  refused: scope={exc.scope.value} limit={exc.limit}")
    if exc.scope is BudgetScope.SESSION:
        print(f"    this budget's own spend so far: {exc.observed:.4f} USD")
    elif exc.scope is BudgetScope.DAY:
        print(f"    today's spend on the ledger, every budget: {exc.observed:.4f} USD")
    else:
        print(f"    EXTERNAL tool calls already made: {exc.observed:.0f}")
    if exc.estimate is not None:
        print(f"    estimate of the refused call: {exc.estimate:.4f} USD")


def build_agent(llm: ChatModel, budget: CostBudget) -> SimpleAgent:
    """An agent with no tools whose every model call is gated by budget."""
    agent = SimpleAgent(
        llm=llm,
        planner=ReActPlanner(llm),
        max_steps=2,
        budget=budget,
    )
    agent.events.subscribe(BudgetExceededEvent, report_exceeded)
    return agent


async def main() -> None:
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 64}
    )
    rates = CostRates(
        usd_per_prompt_token=USD_PER_PROMPT_TOKEN,
        usd_per_completion_token=USD_PER_COMPLETION_TOKEN,
    )
    with tempfile.TemporaryDirectory() as folder:
        ledger = Path(folder) / "day_ledger.json"

        print(f"--- session and day ceilings of {CEILING_USD} USD on {MODEL_NAME} ---")
        budget = CostBudget(
            session_usd_ceiling=CEILING_USD,
            day_usd_ceiling=CEILING_USD,
            pricing=rates,
            estimated_completion_tokens=16,
            ledger=FileCostLedger(ledger),
        )
        agent = build_agent(llm, budget)
        calls: list[ModelInvocationEvent] = []
        agent.events.subscribe(ModelInvocationEvent, calls.append)

        question_only = await budget.estimate_call_usd(llm, [Message.user(QUESTION)])
        print(f"estimate of the question alone: {question_only:.4f} USD")
        answer = await agent.arun(QUESTION)
        print(f"first call answered: '{answer}'")
        usage = calls[-1].usage
        if usage is not None:
            priced = await budget.cost_usd(usage)
            print(
                f"  usage: prompt={usage.prompt_tokens} "
                f"completion={usage.completion_tokens}, priced at {priced:.4f} USD"
            )
        print(f"  session spent: {budget.session_spent_usd:.4f} USD")
        print(f"  day spent:     {await budget.day_spent_usd():.4f} USD")

        try:
            answer = await agent.arun(QUESTION)
            print(f"second call answered: '{answer}'")
        except BudgetExceededError as exc:
            report_refusal(exc)

        # A budget is one session; the day ledger outlives it. Another
        # process configured with the same ledger path starts its own
        # session at 0 and reads today's spend from the file.
        print("\n--- a budget built from settings, on the same day ledger ---")
        overlay = {
            "limits.budget.day_usd_ceiling": CEILING_USD,
            "limits.budget.usd_per_prompt_token": USD_PER_PROMPT_TOKEN,
            "limits.budget.usd_per_completion_token": USD_PER_COMPLETION_TOKEN,
            "limits.budget.estimated_completion_tokens": 16,
            "limits.budget.day_ledger_path": str(ledger),
        }
        with settings_overlay(overlay):
            next_budget = CostBudget.from_settings()
        print(f"  session spent: {next_budget.session_spent_usd:.4f} USD")
        print(
            f"  day spent:     {await next_budget.day_spent_usd():.4f} USD, read from the ledger"
        )
        # Its session has spent nothing, but today's spend and the call's
        # estimate pass the day ceiling, so its first call is refused.
        try:
            await build_agent(llm, next_budget).arun(QUESTION)
        except BudgetExceededError as exc:
            report_refusal(exc)

    print("\n--- EXTERNAL tool-call budget ---")
    security = SecurityManager(LocalWorkspace(), external_call_ceiling=1)
    registry = ToolRegistry()
    registry.register_tool(PingTool())
    executor = ToolExecutor(registry, security_manager=security)
    async with executor.run():
        await executor.aexecute("external_ping", {})
        print(f"after the first call: count={security.get_external_tool_count()}")
        try:
            await executor.aexecute("external_ping", {})
            print("the second EXTERNAL call ran")
        except BudgetExceededError as exc:
            report_refusal(exc)


if __name__ == "__main__":
    asyncio.run(main())
