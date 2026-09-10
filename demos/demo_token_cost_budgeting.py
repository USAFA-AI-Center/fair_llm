"""Demo: token and cost budgeting gate refuses a billable call before it runs.

Builds a CostBudget with a tiny session ceiling, estimates a request, and
shows BudgetExceededError firing before any model transport. Also shows the
EXTERNAL tool-call ceiling on BasicSecurityManager.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from fairlib import (
    BasicSecurityManager,
    BudgetExceededError,
    BudgetExceededEvent,
    CostBudget,
    CostRates,
    SideEffect,
    TextResult,
    ToolExecutor,
    ToolRegistry,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.tools import AbstractTool, ToolOutput
from fairlib.core.message import Message


class _StubLLM:
    def estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)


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


def demo_cost_gate() -> None:
    bus = AgentEventBus()
    seen = []
    bus.subscribe(BudgetExceededEvent, seen.append)
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
        estimated_completion_tokens=10,
        events=bus,
    )
    llm = _StubLLM()
    messages = [Message(role="user", content="x" * 200)]
    print("--- cost pre-call gate ---")
    try:
        budget.gate_before_model(llm, messages)
        print("unexpected: gate allowed the call")
    except BudgetExceededError as exc:
        print(f"refused: scope={exc.scope} limit={exc.limit} observed={exc.observed}")
        print(f"estimate={exc.estimate}")
    print(f"BudgetExceededEvent count={len(seen)}")


async def demo_external_budget() -> None:
    bus = AgentEventBus()
    security = BasicSecurityManager(external_call_ceiling=1, events=bus)
    registry = ToolRegistry()
    registry.register_tool(_ExternalPing())
    executor = ToolExecutor(registry, security_manager=security)
    print("--- EXTERNAL tool-call budget ---")
    await executor.aexecute("external_ping", {})
    print(f"after first call: count={security.get_external_tool_count()}")
    try:
        await executor.aexecute("external_ping", {})
        print("unexpected: second EXTERNAL call allowed")
    except BudgetExceededError as exc:
        print(f"refused second call: scope={exc.scope} limit={exc.limit}")


def main() -> None:
    demo_cost_gate()
    asyncio.run(demo_external_budget())
    print("demo_token_cost_budgeting: ok")


if __name__ == "__main__":
    main()
