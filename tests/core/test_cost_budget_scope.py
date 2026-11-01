# <NOT_REVIEWED>
"""A run's budget is a scope on the call path, so agents can share one model."""

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import (
    CostBudget,
    CostRates,
    cost_budget_scope,
    current_cost_budget,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.events import StreamSource
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message, Usage
from fairlib.core.model_events import ModelEvent
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import SideEffect
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner

CONVERSATION = [Message.user("hello")]


def _budget(usd_per_call: float = 1.0) -> CostBudget:
    return CostBudget(rates=CostRates(usd_per_prompt_token=usd_per_call))


def _billed(text: str) -> Message:
    """A reply whose usage costs a budget exactly its rate per prompt token."""
    return Message.assistant(text, usage=Usage(prompt_tokens=1, completion_tokens=0))


def _turn(name: str, tool_input: Dict[str, Any]) -> Message:
    return _billed(
        json.dumps(
            {
                "thought": "act",
                "action": {"tool_name": name, "tool_input": tool_input},
            }
        )
    )


def _final(text: str = "done") -> Message:
    return _turn("final_answer", {"text": text})


class _HeldTogether(ScriptedAdapter):
    """Holds its first calls until they are in flight together, so runs overlap."""

    def __init__(self, replies: List[Message], *, together: int) -> None:
        super().__init__(replies)
        self._barrier = asyncio.Barrier(together)
        self._waiting = together

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        if self._waiting > 0:
            self._waiting -= 1
            await asyncio.wait_for(self._barrier.wait(), 5)
        async for event in super().generate(payload):
            yield event


class _NotesTheBudget(ScriptedAdapter):
    """Records the budget in force at each transport call."""

    def __init__(self, replies: List[Message]) -> None:
        super().__init__(replies)
        self.in_force: List[Optional[CostBudget]] = []

    async def generate(self, payload: object) -> AsyncIterator[ModelEvent]:
        self.in_force.append(current_cost_budget())
        async for event in super().generate(payload):
            yield event


def _agent(
    model: AbstractChatModel,
    budget: Optional[CostBudget] = None,
    *,
    registry: Optional[ToolRegistry] = None,
) -> SimpleAgent:
    tools = registry if registry is not None else ToolRegistry()
    return SimpleAgent(
        llm=model,
        planner=ReActPlanner(model, tools),
        tool_executor=ToolExecutor(tools),
        memory=WorkingMemory(),
        budget=budget,
    )


def _delegating_manager(
    model: AbstractChatModel,
    worker: SimpleAgent,
    budget: Optional[CostBudget],
) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(
        WorkerAgentTool(
            worker,
            name="helper",
            description="Does the subtask.",
            side_effect=SideEffect.READ_ONLY,
        )
    )
    return _agent(model, budget, registry=registry)


class TestTheScope:
    def test_no_budget_is_in_force_outside_a_scope(self) -> None:
        assert current_cost_budget() is None

    def test_a_scope_puts_its_budget_in_force_and_takes_it_away(self) -> None:
        budget = _budget()
        with cost_budget_scope(budget):
            assert current_cost_budget() is budget
        assert current_cost_budget() is None

    def test_none_leaves_the_enclosing_budget_in_force(self) -> None:
        outer = _budget()
        with cost_budget_scope(outer):
            with cost_budget_scope(None):
                assert current_cost_budget() is outer
            assert current_cost_budget() is outer

    def test_an_inner_budget_replaces_the_enclosing_one_for_its_block(self) -> None:
        outer, inner = _budget(), _budget()
        with cost_budget_scope(outer):
            with cost_budget_scope(inner):
                assert current_cost_budget() is inner
            assert current_cost_budget() is outer

    def test_a_scope_closes_on_an_exception(self) -> None:
        with pytest.raises(LookupError):
            with cost_budget_scope(_budget()):
                raise LookupError("out of the block")
        assert current_cost_budget() is None

    @pytest.mark.parametrize("wrong", ["budget", 1.0, object()])
    def test_what_is_not_a_budget_is_refused(self, wrong: object) -> None:
        with pytest.raises(ConfigurationError, match="CostBudget"):
            with cost_budget_scope(wrong):  # type: ignore[arg-type]
                pytest.fail("the block runs under no refused budget")

    @pytest.mark.asyncio
    async def test_it_follows_the_threads_a_copy_of_the_context_reaches(self) -> None:
        budget = _budget()
        with cost_budget_scope(budget):
            seen = await asyncio.wait_for(asyncio.to_thread(current_cost_budget), 5)
        assert seen is budget


class TestABareModelCall:
    @pytest.mark.asyncio
    async def test_a_call_outside_any_scope_charges_nothing_and_raises_nothing(
        self,
    ) -> None:
        budget = _budget()
        model = ChatModel(ScriptedAdapter([_billed("one"), _billed("two")]))
        _agent(model, budget)
        assert (await model.ainvoke(CONVERSATION)).text == "one"
        result = await consume_model_stream(
            model, CONVERSATION, events=None, source=StreamSource.PLANNER
        )
        assert result.text == "two"
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_ainvoke_under_a_scope_is_charged(self) -> None:
        budget = _budget(2.0)
        model = ChatModel(ScriptedAdapter([_billed("one")]))
        with cost_budget_scope(budget):
            await model.ainvoke(CONVERSATION)
        assert budget.session_spent_usd == 2.0
        assert budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_stream_under_a_scope_is_charged(self) -> None:
        budget = _budget(2.0)
        model = ChatModel(ScriptedAdapter([_billed("one")]))
        with cost_budget_scope(budget):
            await consume_model_stream(
                model, CONVERSATION, events=None, source=StreamSource.PLANNER
            )
        assert budget.session_spent_usd == 2.0
        assert budget.reserved_usd == 0.0

    def test_a_sync_invoke_with_no_loop_running_is_charged(self) -> None:
        """No loop runs on this thread, so the call runs here and reads the scope."""
        budget = _budget(2.0)
        model = ChatModel(ScriptedAdapter([_billed("one")]))
        with cost_budget_scope(budget):
            model.invoke(CONVERSATION)
        assert budget.session_spent_usd == 2.0

    @pytest.mark.asyncio
    async def test_invoke_inside_a_running_loop_charges_from_its_worker_thread(
        self,
    ) -> None:
        """A running loop sends the call to a worker thread, which the scope reaches."""
        budget = _budget(2.0)
        model = ChatModel(ScriptedAdapter([_billed("one")]))
        with cost_budget_scope(budget):
            model.invoke(CONVERSATION)
        assert budget.session_spent_usd == 2.0
        assert budget.reserved_usd == 0.0

    def test_a_sync_stream_under_a_scope_reads_the_same_budget(self) -> None:
        budget = _budget(2.0)
        model = ChatModel(ScriptedAdapter([_billed("one")]))
        with cost_budget_scope(budget):
            assert "".join(c.text for c in model.stream(CONVERSATION)) == "one"
        assert budget.reserved_usd == 0.0


class TestAgentsSharingOneModel:
    @pytest.mark.asyncio
    async def test_two_budgets_on_one_model_each_pay_for_their_own_calls(self) -> None:
        one_budget, two_budget = _budget(1.0), _budget(10.0)
        model = ChatModel(
            _HeldTogether([_final(), _final(), _final()], together=2),
        )
        one = _agent(model, one_budget)
        two = _agent(model, two_budget)

        async def two_runs() -> None:
            await two.arun("first")
            await two.arun("second")

        await asyncio.wait_for(asyncio.gather(one.arun("only"), two_runs()), 15)
        assert one_budget.session_spent_usd == 1.0
        assert two_budget.session_spent_usd == 20.0
        assert one_budget.reserved_usd == 0.0
        assert two_budget.reserved_usd == 0.0

    @pytest.mark.asyncio
    async def test_a_later_agent_without_a_budget_is_not_charged_to_the_first(
        self,
    ) -> None:
        budget = _budget()
        model = ChatModel(ScriptedAdapter([_final(), _final()]))
        first = _agent(model, budget)
        await first.arun("mine")
        assert budget.session_spent_usd == 1.0
        second = _agent(model)
        await second.arun("not on that budget")
        assert second.budget is None
        assert budget.session_spent_usd == 1.0

    @pytest.mark.asyncio
    async def test_an_idle_agents_budget_is_not_charged_by_another_agents_run(
        self,
    ) -> None:
        idle_budget, busy_budget = _budget(), _budget()
        model = ChatModel(ScriptedAdapter([_final()]))
        idle = _agent(model, idle_budget)
        busy = _agent(model, busy_budget)
        await busy.arun("working")
        assert idle.budget is idle_budget
        assert idle_budget.session_spent_usd == 0.0
        assert busy_budget.session_spent_usd == 1.0

    @pytest.mark.asyncio
    async def test_a_nested_run_with_no_budget_is_charged_to_its_parent(self) -> None:
        parent_budget = _budget()
        model = ChatModel(
            ScriptedAdapter(
                [_turn("helper", {"subtask": "go"}), _final("worked"), _final()]
            )
        )
        worker = _agent(model)
        manager = _delegating_manager(model, worker, parent_budget)
        await manager.arun("delegate")
        assert parent_budget.session_spent_usd == 3.0

    @pytest.mark.asyncio
    async def test_a_nested_run_with_its_own_budget_is_charged_to_that_alone(
        self,
    ) -> None:
        parent_budget, worker_budget = _budget(), _budget()
        model = ChatModel(
            ScriptedAdapter(
                [_turn("helper", {"subtask": "go"}), _final("worked"), _final()]
            )
        )
        worker = _agent(model, worker_budget)
        manager = _delegating_manager(model, worker, parent_budget)
        await manager.arun("delegate")
        assert parent_budget.session_spent_usd == 2.0
        assert worker_budget.session_spent_usd == 1.0

    @pytest.mark.asyncio
    async def test_a_run_ends_its_scope_when_it_succeeds_and_when_it_raises(
        self,
    ) -> None:
        budget = _budget()
        adapter = _NotesTheBudget([_final()])
        agent = _agent(ChatModel(adapter), budget)
        await agent.arun("fine")
        assert current_cost_budget() is None
        with pytest.raises(ConfigurationError, match="script"):
            await agent.arun("the script has run out")
        assert current_cost_budget() is None
        assert adapter.in_force == [budget, budget]

    @pytest.mark.asyncio
    async def test_a_run_charges_a_model_call_a_tool_makes_on_another_model(
        self,
    ) -> None:
        budget = _budget()
        other = ChatModel(ScriptedAdapter([_final("from the tool's model")]))
        tool_worker = _agent(other)
        model = ChatModel(
            ScriptedAdapter([_turn("helper", {"subtask": "go"}), _final()])
        )
        manager = _delegating_manager(model, tool_worker, budget)
        await manager.arun("delegate")
        assert budget.session_spent_usd == 3.0
