# <NOT_REVIEWED>
"""Regression locks for cost-budget gate and factory wiring."""

from __future__ import annotations

from typing import Any, AsyncIterator, List, Optional

import pytest

from fairlib.core.budget import CostBudget, CostRates, cost_budget_scope
from fairlib.core.errors import BudgetExceededError
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message, Usage
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelCapabilities, ModelDescription
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager


class _GatingLLM(AbstractChatModel):
    """Stub adapter that reserves via ModelInvocation like production MAL adapters."""

    def __init__(self) -> None:
        self.transport_entered = False

    def estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="test",
            model_name="gate-stub",
            provider="test",
            adapter_kwargs={},
        )

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self.transport_entered = True
            return call.completed(
                Message.assistant(
                    "ok", usage=Usage(prompt_tokens=1, completion_tokens=1)
                )
            )

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        with self._invocation(messages) as call:
            self.transport_entered = True
            return call.completed(
                Message.assistant(
                    "ok", usage=Usage(prompt_tokens=1, completion_tokens=1)
                )
            )

    def stream(self, messages: List[Message], **kwargs: Any):
        yield Message.assistant("ok")

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield Message.assistant("ok")


def _build_agent(
    *,
    llm: Optional[AbstractChatModel] = None,
    budget: Optional[CostBudget] = None,
    security: Optional[BasicSecurityManager] = None,
) -> tuple[SimpleAgent, AbstractChatModel, BasicSecurityManager]:
    model = llm or _GatingLLM()
    mgr = security or BasicSecurityManager()
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry, mgr),
        memory=WorkingMemory(),
        budget=budget,
    )
    return agent, model, mgr


def test_cost_budget_does_not_invent_external_ceiling():
    """Attaching a spend CostBudget must not invent an EXTERNAL call ceiling."""
    budget = CostBudget(
        session_usd_ceiling=1.0,
        rates=CostRates(usd_per_prompt_token=0.01),
    )
    security = BasicSecurityManager()  # ceiling 0 == unlimited
    _agent, _llm, mgr = _build_agent(budget=budget, security=security)
    assert mgr.get_external_tool_ceiling() == 0
    assert mgr.get_external_tool_count() == 0


@pytest.mark.asyncio
async def test_simple_agent_bound_ainvoke_refuses_before_transport():
    """A budget in force gates a bare call on the exact transported messages."""
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=0.001),
        estimated_completion_tokens=0,
    )
    llm = _GatingLLM()

    history_only = [Message.user("hi")]
    prepared = [
        Message.system("x" * 20_000),
        Message.user("hi"),
    ]
    assert budget.estimate_call_usd(llm, history_only) < 0.05
    assert budget.estimate_call_usd(llm, prepared) > 0.05

    with cost_budget_scope(budget):
        await llm.ainvoke(history_only)
        assert llm.transport_entered is True
        llm.transport_entered = False

        with pytest.raises(BudgetExceededError):
            await llm.ainvoke(prepared)
    assert llm.transport_entered is False


@pytest.mark.asyncio
async def test_simple_agent_arun_refuses_before_transport():
    """SimpleAgent.arun surfaces BudgetExceededError before provider I/O."""
    budget = CostBudget(
        session_usd_ceiling=0.05,
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
    )
    agent, llm, _mgr = _build_agent(budget=budget)

    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert llm.transport_entered is False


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
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
        events=caller_bus,
    )
    agent, llm, _mgr = _build_agent(budget=budget)
    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert llm.transport_entered is False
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
        rates=CostRates(usd_per_prompt_token=1.0),
        estimated_completion_tokens=0,
        events=bus,
    )
    model = _GatingLLM()
    mgr = BasicSecurityManager()
    registry = ToolRegistry()
    agent = SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, registry),
        tool_executor=ToolExecutor(registry, mgr),
        memory=WorkingMemory(),
        budget=budget,
        events=bus,
    )
    with pytest.raises(BudgetExceededError):
        await agent.arun("hi")
    assert model.transport_entered is False
    assert len(seen) >= 1


def test_factory_builds_under_unlimited_settings_hold_no_budget():
    """Default limits.budget is all-zero (unlimited), so no build holds a budget."""
    from fairlib.core.agent_config import parse_agent_document
    from fairlib.modules.agent.factory import AgentFactory

    llm = _GatingLLM()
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
    factory = AgentFactory(_GatingLLM())
    doc = parse_agent_document({"prompts": {}, "agent": {"tools": [], "max_steps": 2}})
    first = factory.from_document(doc)
    second = factory.from_document(doc)
    assert first.budget is not None
    assert second.budget is first.budget
    assert AgentFactory(_GatingLLM()).from_document(doc).budget is not first.budget


def test_factory_multi_agent_with_session_ceiling_shares_one_budget(monkeypatch):
    """Manager + worker under a non-zero session ceiling must build."""
    from fairlib.core.agent_config import parse_agent_document
    from fairlib.core.config import settings
    from fairlib.modules.agent.factory import AgentFactory

    monkeypatch.setattr(settings.limits.budget, "session_usd_ceiling", 1.0)
    monkeypatch.setattr(settings.limits.budget, "usd_per_prompt_token", 0.001)
    llm = _GatingLLM()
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
    helper = manager.planner.tool_registry.get_all_tools()["helper"]
    assert helper.worker.budget is manager.budget


def test_a_budget_that_is_not_a_cost_budget_is_refused_before_it_is_attached():
    from fairlib.core.errors import ConfigurationError

    class _DuckBudget:
        def __init__(self) -> None:
            self.attached = []

        def attach(self, events) -> None:
            self.attached.append(events)

    llm = _GatingLLM()
    registry = ToolRegistry()
    duck = _DuckBudget()
    with pytest.raises(ConfigurationError, match="CostBudget"):
        SimpleAgent(
            llm,
            ReActPlanner(llm, registry),
            WorkingMemory(),
            tool_executor=ToolExecutor(registry),
            budget=duck,  # type: ignore[arg-type]
        )
    assert duck.attached == []
