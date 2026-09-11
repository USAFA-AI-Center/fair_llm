"""Demo: CostBudget refuses a billable call on a real model.

Builds a SimpleAgent on FAIR_LLM_DEMO_MODEL with a tiny session ceiling,
runs until the pre-transport gate refuses, and prints the refusal together
with any settled spend taken from the model's reported usage. Also shows
the EXTERNAL tool-call ceiling on BasicSecurityManager.

Requires a local model; defaults to HuggingFaceAdapter("dolphin3-qwen25-3b").
Set FAIR_LLM_DEMO_MODEL to override.
"""

from __future__ import annotations

import asyncio
import os

from pydantic import BaseModel

from fairlib import (
    BasicSecurityManager,
    BudgetExceededError,
    BudgetExceededEvent,
    CostBudget,
    CostRates,
    HuggingFaceAdapter,
    SideEffect,
    SimpleAgent,
    SimpleReActPlanner,
    TextResult,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.tools import AbstractTool, ToolOutput

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "dolphin3-qwen25-3b")


class _Empty(BaseModel):
    pass


class _ExternalPing(AbstractTool):
    name = "external_ping"
    description = "counts against the EXTERNAL budget"
    input_schema = _Empty
    output_schema = TextResult
    side_effect = SideEffect.EXTERNAL

    async def acall(self, tool_input: _Empty) -> ToolOutput:
        return TextResult(result="pong")


async def demo_cost_gate() -> bool:
    bus = AgentEventBus()
    seen: list[BudgetExceededEvent] = []
    bus.subscribe(BudgetExceededEvent, seen.append)
    # High per-token rates + tiny ceiling: the planner's real prompt (system
    # + tools + examples) trips the gate before provider I/O.
    budget = CostBudget(
        session_usd_ceiling=0.01,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        estimated_completion_tokens=16,
        events=bus,
    )
    llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=64)
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=llm,
        planner=SimpleReActPlanner(llm, registry),
        tool_executor=ToolExecutor(registry, BasicSecurityManager()),
        memory=WorkingMemory(),
        max_steps=2,
        budget=budget,
    )
    print(f"--- cost gate on {MODEL_NAME} ---")
    print(f"ceiling=0.01 USD; session_spent before run={budget.session_spent_usd:.6f}")
    ok = False
    try:
        answer = await agent.arun("Reply with exactly the word ok.")
        print(f"unexpected: agent answered {answer!r}")
    except BudgetExceededError as exc:
        print(f"refused: scope={exc.scope} limit={exc.limit} observed={exc.observed}")
        print(f"estimate={exc.estimate}")
        ok = True
    print(f"settled spend after run={budget.session_spent_usd:.6f} USD")
    print(f"BudgetExceededEvent count={len(seen)}")
    return ok


async def demo_external_budget() -> bool:
    bus = AgentEventBus()
    security = BasicSecurityManager(external_call_ceiling=1, events=bus)
    registry = ToolRegistry()
    registry.register_tool(_ExternalPing())
    executor = ToolExecutor(registry, security_manager=security)
    print("--- EXTERNAL tool-call budget ---")
    await executor.aexecute("external_ping", {})
    print(f"after first call: count={security.get_external_tool_count()}")
    ok = False
    try:
        await executor.aexecute("external_ping", {})
        print("unexpected: second EXTERNAL call allowed")
    except BudgetExceededError as exc:
        print(f"refused second call: scope={exc.scope} limit={exc.limit}")
        ok = True
    return ok


def main() -> None:
    cost_ok = asyncio.run(demo_cost_gate())
    external_ok = asyncio.run(demo_external_budget())
    if not (cost_ok and external_ok):
        raise SystemExit(1)
    print("demo_token_cost_budgeting: ok")


if __name__ == "__main__":
    main()
