# tests/modules/agent/test_cost_budget_gate.py
"""Regression locks for cost-budget gate and factory wiring."""

from __future__ import annotations

from typing import Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import BudgetExceededError
from fairlib.core.message import Message, Usage
from fairlib.core.security_manager import SecurityManager
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelDescription
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.local_workspace import LocalWorkspace
from tests.fake_adapter import FakeAdapter


class _GatingAdapter(FakeAdapter):
    """Reaches its transport only past ChatModel's budget gate, like a shipped adapter."""

    def __init__(self) -> None:
        super().__init__(
            Message.assistant("ok", usage=Usage(prompt_tokens=1, completion_tokens=1)),
            description=ModelDescription("test", "gate-stub", "test", {}),
        )

    def estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)


def _build_agent(
    *,
    budget: Optional[CostBudget] = None,
    security: Optional[SecurityManager] = None,
) -> tuple[SimpleAgent, _GatingAdapter, SecurityManager]:
    adapter = _GatingAdapter()
    model = ChatModel(adapter)
    mgr = security or SecurityManager(LocalWorkspace())
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry, mgr),
        budget=budget,
    )
    return agent, adapter, mgr


def test_cost_budget_does_not_invent_external_ceiling():
    """Attaching a spend CostBudget must not invent an EXTERNAL call ceiling."""
    budget = CostBudget(
        session_usd_ceiling=1.0,
        pricing=CostRates(usd_per_prompt_token=0.01),
    )
    security = SecurityManager(LocalWorkspace())  # ceiling 0 == unlimited
    _agent, _llm, mgr = _build_agent(budget=budget, security=security)
    assert mgr.get_external_tool_ceiling() == 0
    assert mgr.get_external_tool_count() == 0


@pytest.mark.asyncio
async def test_simple_agent_bound_ainvoke_refuses_before_transport():
    """A budget in force gates a bare call on the exact transported messages."""
    budget = CostBudget(
        session_usd_ceiling=0.05,
        pricing=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
    )
    adapter = _GatingAdapter()
    llm = ChatModel(adapter)

    history_only = [Message.user("hi")]
    prepared = [
        Message.system("x" * 20_000),
        Message.user("hi"),
    ]
    assert await budget.estimate_call_usd(llm, history_only) < 0.05
    assert await budget.estimate_call_usd(llm, prepared) > 0.05

    with cost_budget_scope(budget):
        await llm.ainvoke(history_only)
        assert len(adapter.requests) == 1
        adapter.requests.clear()

        with pytest.raises(BudgetExceededError):
            await llm.ainvoke(prepared)
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_simple_agent_arun_refuses_before_transport():
    """SimpleAgent.arun surfaces BudgetExceededError before provider I/O."""
    budget = CostBudget(
        session_usd_ceiling=0.05,
        pricing=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    agent, adapter, _mgr = _build_agent(budget=budget)

    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_simple_agent_caller_budget_bus_receives_exceeded_event():
    """Caller CostBudget bus must receive BudgetExceededEvent after agent attach.

    One shared budget attaches to the caller's bus and the agent's bus;
    construction must not raise, and the caller must still see the event.
    """
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BudgetExceededEvent

    caller_bus = AgentEventBus()
    seen: list[BudgetExceededEvent] = []
    caller_bus.subscribe(BudgetExceededEvent, seen.append)
    budget = CostBudget(
        session_usd_ceiling=0.05,
        pricing=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
        events=caller_bus,
    )
    agent, adapter, _mgr = _build_agent(budget=budget)
    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert adapter.requests == []
    assert len(seen) >= 1


@pytest.mark.asyncio
async def test_simple_agent_caller_budget_on_agent_bus_emits_event():
    """Pass the agent's bus into CostBudget so attach is a no-op; event must land."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import BudgetExceededEvent

    bus = AgentEventBus()
    seen: list[BudgetExceededEvent] = []
    bus.subscribe(BudgetExceededEvent, seen.append)
    budget = CostBudget(
        session_usd_ceiling=0.05,
        pricing=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
        events=bus,
    )
    adapter = _GatingAdapter()
    model = ChatModel(adapter)
    mgr = SecurityManager(LocalWorkspace())
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry, mgr),
        budget=budget,
        events=bus,
    )
    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert adapter.requests == []
    assert len(seen) >= 1


def test_factory_builds_under_unlimited_settings_hold_no_budget():
    """Default limits.budget is all-zero (unlimited), so no build holds a budget."""
    from fairlib.core.agent_config import parse_agent_document
    from fairlib.modules.agent.factory import AgentFactory

    llm = ChatModel(_GatingAdapter())
    factory = AgentFactory(llm)
    doc = parse_agent_document({"prompts": {}, "agent": {"tools": [], "max_steps": 2}})
    agent1 = factory.from_document(doc)
    agent2 = factory.from_document(doc)
    assert agent1.llm is agent2.llm is llm
    assert agent1.budget is None
    assert agent2.budget is None


def test_two_builds_of_one_factory_share_one_settings_budget(monkeypatch):
    """A session ceiling from settings holds across a factory's builds."""
    from fairlib.core.agent_config import parse_agent_document
    from fairlib.core.config import settings
    from fairlib.modules.agent.factory import AgentFactory

    monkeypatch.setattr(settings.limits.budget, "session_usd_ceiling", 1.0)
    monkeypatch.setattr(settings.limits.budget, "usd_per_prompt_token", 0.001)
    factory = AgentFactory(ChatModel(_GatingAdapter()))
    doc = parse_agent_document({"prompts": {}, "agent": {"tools": [], "max_steps": 2}})
    first = factory.from_document(doc)
    second = factory.from_document(doc)
    assert first.budget is not None
    assert second.budget is first.budget
    assert (
        AgentFactory(ChatModel(_GatingAdapter())).from_document(doc).budget
        is not first.budget
    )


def test_factory_multi_agent_with_session_ceiling_shares_one_budget(monkeypatch):
    """Manager + worker under a non-zero session ceiling must build."""
    from fairlib.core.agent_config import parse_agent_document
    from fairlib.core.config import settings
    from fairlib.modules.agent.factory import AgentFactory

    monkeypatch.setattr(settings.limits.budget, "session_usd_ceiling", 1.0)
    monkeypatch.setattr(settings.limits.budget, "usd_per_prompt_token", 0.001)
    llm = ChatModel(_GatingAdapter())
    factory = AgentFactory(llm)
    doc = parse_agent_document(
        {
            "prompts": {},
            "agent": {"tools": [], "max_steps": 2},
            "workers": {
                "helper": {
                    "prompts": {},
                    "agent": {"tools": [], "max_steps": 1},
                }
            },
        }
    )
    manager = factory.from_document(doc)
    assert manager.budget is not None
    assert manager.planner.tool_registry is not None
    helper = manager.planner.tool_registry.get_all_tools()["helper"]
    assert isinstance(helper, WorkerAgentTool)
    assert isinstance(helper.worker, SimpleAgent)
    assert helper.worker.budget is manager.budget


def test_a_budget_that_is_not_a_cost_budget_is_refused_before_it_is_attached():
    from fairlib.core.errors import ConfigurationError

    class _DuckBudget:
        def __init__(self) -> None:
            self.attached = []

        def attach(self, events) -> None:
            self.attached.append(events)

    llm = ChatModel(_GatingAdapter())
    registry = ToolRegistry()
    duck = _DuckBudget()
    with pytest.raises(ConfigurationError, match="CostBudget"):
        SimpleAgent(
            llm,
            ReActPlanner(llm, registry),
            tool_executor=ToolExecutor(registry),
            budget=duck,  # pyright: ignore[reportArgumentType]
        )
    assert duck.attached == []
