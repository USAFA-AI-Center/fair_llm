# tests/modules/agent/test_planner_count_rule.py
"""An agent refuses a planner stating fewer calls than a step its log's view holds.

The count is the planner's stated max_actions_per_turn; None states no bound.
It is checked, and the whole view rendered once, when a planner is assigned
and when a run starts, so a refused assignment keeps the current planner and a
refused run appends nothing. A Range's literal messages are not steps.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import FinalAnswer, Message, ToolCallBlock
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Range
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import ModelNeeds
from fairlib.modules.agent.simple_agent import SimpleAgent
from tests.core.log_view import TEXT, observation_of, step_of
from tests.core.settable_planner import SettablePlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _planner(count=None) -> SettablePlanner:
    """A planner stating count that renders as TEXT and answers "done"."""
    return SettablePlanner(
        max_actions_per_turn=count,
        render_step=MagicMock(side_effect=TEXT.render_step),
        render_observation=MagicMock(side_effect=TEXT.render_observation),
        aplan=AsyncMock(return_value=FinalAnswer("done")),
    )


def _agent(planner: AbstractPlanner, log: SessionLog) -> SimpleAgent:
    return SimpleAgent(
        ChatModel(FakeAdapter(capabilities=fake_capabilities(streaming=False))),
        planner,
        tool_executor=ToolExecutor(ToolRegistry()),
        session_log=log,
    )


async def _log_with_calls(count: int) -> SessionLog:
    """A log holding one answered request whose step called a tool count times."""
    log = SessionLog()
    ids = [f"c{number}" for number in range(count)]
    await log.append(
        [
            Commit("user", Message.user("ask")),
            step_of("look", *ids),
            *(observation_of(call_id) for call_id in ids),
            step_of("answer"),
        ]
    )
    return log


class TestTheSetter:
    @pytest.mark.asyncio
    async def test_a_planner_stating_fewer_calls_than_a_stored_step_is_refused(
        self,
    ) -> None:
        log = await _log_with_calls(3)
        current = _planner(3)
        agent = _agent(current, log)
        with pytest.raises(ConfigurationError) as caught:
            agent.planner = _planner(2)
        text = str(caught.value)
        assert "SettablePlanner states max_actions_per_turn=2" in text
        assert (
            f"the step at position 1 of session {log.session_id!r} holds 3 calls"
            in (text)
        )
        assert "reset or fork" in text
        assert agent.planner is current

    @pytest.mark.asyncio
    async def test_a_planner_stating_the_stored_count_is_taken(self) -> None:
        log = await _log_with_calls(3)
        agent = _agent(_planner(3), log)
        taken = _planner(3)
        agent.planner = taken
        assert agent.planner is taken

    @pytest.mark.asyncio
    async def test_a_planner_stating_none_states_no_bound(self) -> None:
        log = await _log_with_calls(5)
        agent = _agent(_planner(5), log)
        taken = _planner(None)
        agent.planner = taken
        assert agent.planner is taken

    @pytest.mark.asyncio
    async def test_after_a_reset_the_smaller_planner_is_taken(self) -> None:
        log = await _log_with_calls(3)
        agent = _agent(_planner(3), log)
        await agent.session_log.reset()
        taken = _planner(1)
        agent.planner = taken
        assert agent.planner is taken

    @pytest.mark.asyncio
    async def test_a_ranges_literal_messages_are_not_counted(self) -> None:
        log = await _log_with_calls(3)
        literal = Message(
            "assistant",
            tuple(ToolCallBlock(f"k{number}", "f", {}) for number in range(3)),
        )
        await log.append([Range(1, 5, "compaction", messages=(literal,))])
        agent = _agent(_planner(3), log)
        taken = _planner(1)
        agent.planner = taken
        assert agent.planner is taken

    @pytest.mark.asyncio
    async def test_a_planner_refusing_to_render_the_view_is_refused(self) -> None:
        log = await _log_with_calls(1)
        current = _planner(1)
        agent = _agent(current, log)
        refusing = _planner(1)
        refusing.render_step = MagicMock(
            side_effect=ConfigurationError("cannot render it")
        )
        with pytest.raises(ConfigurationError, match="cannot render it"):
            agent.planner = refusing
        assert agent.planner is current


class TestTheRunEntry:
    @pytest.mark.asyncio
    async def test_a_run_over_a_log_with_a_larger_step_appends_nothing(self) -> None:
        log = await _log_with_calls(3)
        planner = _planner(2)
        agent = _agent(planner, log)
        before = log.records
        with pytest.raises(ConfigurationError) as caught:
            await agent.arun("again")
        assert "SettablePlanner states max_actions_per_turn=2" in str(caught.value)
        assert "holds 3 calls" in str(caught.value)
        assert log.records == before
        assert isinstance(planner.aplan, AsyncMock)
        planner.aplan.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_run_whose_view_does_not_render_appends_nothing(self) -> None:
        log = await _log_with_calls(1)
        planner = _planner(1)
        agent = _agent(planner, log)
        planner.render_step = MagicMock(
            side_effect=ConfigurationError("cannot render it")
        )
        before = log.records
        with pytest.raises(ConfigurationError, match="cannot render it"):
            await agent.arun("again")
        assert log.records == before

    @pytest.mark.asyncio
    async def test_a_run_under_a_planner_stating_none_runs(self) -> None:
        log = await _log_with_calls(4)
        agent = _agent(_planner(None), log)
        assert await agent.arun("again") == "done"

    @pytest.mark.asyncio
    async def test_after_a_reset_a_run_under_the_smaller_planner_runs(self) -> None:
        log = await _log_with_calls(3)
        agent = _agent(_planner(2), log)
        await log.reset()
        assert await agent.arun("again") == "done"


class TestThePlannerType:
    def test_an_agent_refuses_a_planner_that_is_not_one(self) -> None:
        llm = ChatModel(FakeAdapter(capabilities=fake_capabilities(streaming=False)))
        mock = MagicMock(
            spec=AbstractPlanner,
            tool_registry=None,
            llm=None,
            max_actions_per_turn=None,
            model_needs=ModelNeeds(),
        )
        with pytest.raises(ConfigurationError, match="takes an AbstractPlanner"):
            SimpleAgent(llm, mock, tool_executor=ToolExecutor(ToolRegistry()))

    def test_the_setter_refuses_a_planner_that_is_not_one(self) -> None:
        current = _planner()
        agent = _agent(current, SessionLog())
        with pytest.raises(
            ConfigurationError, match="takes an AbstractPlanner; got MagicMock"
        ):
            agent.planner = MagicMock(spec=AbstractPlanner)  # type: ignore[assignment]
        assert agent.planner is current

    def test_a_view_refuses_a_planner_that_is_not_one(self) -> None:
        with pytest.raises(ConfigurationError, match="takes an AbstractPlanner"):
            TranscriptView(SessionLog(), MagicMock(spec=AbstractPlanner))
