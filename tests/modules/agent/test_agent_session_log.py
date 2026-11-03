# <NOT_REVIEWED>
"""Every SimpleAgent holds a session log, and its loop commits through append."""

import asyncio
from typing import List, Sequence, Union

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Range, Reset
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    SideEffect,
    StringInput,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_manager import build_worker_manager
from fairlib.modules.agent.worker_tool import WorkerAgentTool, WorkerSubtaskInput
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory
from tests.tool_context import call_context

_Plan = Union[ToolCallBatch, FinalAnswer]


class _EchoTool(AbstractTool):
    name = "echo"
    description = "Echoes the input string."
    input_schema = StringInput
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    async def acall(
        self, tool_input: StringInput, context: ToolCallContext
    ) -> ToolOutput:
        return TextResult(result=f"echo {tool_input.input}")


class _ScriptPlanner(AbstractPlanner):
    """Plays its plans in order and renders each as one assistant turn."""

    def __init__(self, plans: Sequence[_Plan]) -> None:
        self._plans = list(plans)
        self.read: List[List[str]] = []

    def plan(self, messages, user_input=None, **kwargs) -> _Plan:
        return self._plans.pop(0)

    async def aplan(self, messages, user_input=None, **kwargs) -> _Plan:
        self.read.append([message.text for message in messages])
        return self._plans.pop(0)

    def format_turn_for_memory(self, step) -> Message:
        if isinstance(step, FinalAnswer):
            return Message.assistant(step.text)
        return Message.assistant(step.thought.text)


def _call(text: str, call_id=None) -> ToolCallBatch:
    return ToolCallBatch(
        Thought(text), (Action("echo", {"input": text}, call_id=call_id),)
    )


def _agent(plans: Sequence[_Plan], **options) -> SimpleAgent:
    registry = ToolRegistry()
    registry.register_tool(_EchoTool())
    memory = options.pop("memory", None) or WorkingMemory()
    return SimpleAgent(
        ChatModel(ScriptedAdapter([])),
        _ScriptPlanner(plans),
        memory,
        tool_executor=ToolExecutor(registry),
        **options,
    )


def _commits(log: SessionLog) -> List[Commit]:
    return [record for record in log.records if isinstance(record, Commit)]


class TestTheAgentHoldsALog:
    def test_an_agent_holds_its_memory_log_from_construction(self):
        memory = WorkingMemory()
        agent = _agent([], memory=memory)
        assert isinstance(agent.session_log, SessionLog)
        assert agent.session_log is memory.session_log

    @pytest.mark.asyncio
    async def test_the_agent_binds_its_bus_to_the_log_it_takes(self):
        agent = _agent([])
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        await agent.session_log.append([Commit("user", Message.user("hi"))])
        assert [record.message.text for record in heard] == ["hi"]

    @pytest.mark.asyncio
    async def test_a_log_a_runner_sets_is_bound_and_read(self):
        agent = _agent([FinalAnswer("done")])
        first = agent.session_log
        log = SessionLog()
        agent.session_log = log
        heard: List[Commit] = []
        agent.events.subscribe(Commit, heard.append)
        assert await agent.arun("go") == "done"
        assert [record.kind for record in heard] == ["user", "step"]
        assert [message.text for message in agent.memory.get_history()] == [
            "go",
            "done",
        ]
        assert first.records == ()

    @pytest.mark.asyncio
    async def test_the_memory_views_a_log_a_runner_sets_at_once(self):
        agent = _agent([])
        log = SessionLog()
        await log.append(
            [
                Commit("user", Message.user("old")),
                Commit("step", Message.assistant("older")),
            ]
        )
        agent.session_log = log
        assert agent.session_log is log
        assert [m.text for m in agent.memory.get_history()] == ["old", "older"]
        agent.memory.clear()
        assert agent.transcript.messages == ()
        assert isinstance(log.records[-1], Reset)

    @pytest.mark.asyncio
    async def test_a_delegation_clears_the_log_the_workers_runner_set(self):
        worker = _agent([FinalAnswer("done")])
        log = SessionLog()
        await log.append([Commit("user", Message.user("old"))])
        worker.session_log = log
        tool = WorkerAgentTool(worker, name="echo_worker", description="Echoes.")
        result = await asyncio.wait_for(
            tool.acall(WorkerSubtaskInput(subtask="task"), call_context(tool)), 5
        )
        assert result.summary == "done"
        (read,) = worker.planner.read
        assert read == []
        assert [type(record).__name__ for record in log.records][:3] == [
            "Commit",
            "Reset",
            "Commit",
        ]

    def test_two_agents_sharing_a_memory_read_and_write_one_log(self):
        memory = WorkingMemory()
        first, second = _agent([], memory=memory), _agent([], memory=memory)
        log = SessionLog()
        first.session_log = log
        assert first.memory.session_log is first.session_log is log
        assert second.session_log is second.memory.session_log

    @pytest.mark.parametrize("value", [None, "log", WorkingMemory()])
    def test_a_log_that_is_not_a_session_log_is_refused_where_it_is_set(self, value):
        agent = _agent([])
        log = agent.session_log
        with pytest.raises(ConfigurationError, match="SessionLog"):
            agent.session_log = value
        assert agent.session_log is log
        assert agent.memory.session_log is log
        assert agent.transcript.messages == ()

    @pytest.mark.asyncio
    async def test_the_transcript_reads_the_view(self):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        assert isinstance(agent.transcript, TranscriptView)
        assert list(agent.transcript.messages) == agent.memory.get_history()


class TestTheLoopCommitsRecords:
    @pytest.mark.asyncio
    async def test_a_turn_is_one_append_of_its_records(self):
        agent = _agent([_call("look"), FinalAnswer("done")])
        await agent.arun("go")
        commits = _commits(agent.session_log)
        assert [commit.kind for commit in commits] == [
            "user",
            "step",
            "observation",
            "step",
        ]
        assert [commit.boundary for commit in commits] == [False, False, True, True]
        step, observation = commits[1], commits[2]
        assert len(step.call_ids) == 1 and step.call_ids[0]
        assert observation.call_ids == step.call_ids
        assert commits[3].call_ids == ()

    @pytest.mark.asyncio
    async def test_a_provider_id_used_twice_gets_a_fresh_record_id(self):
        agent = _agent(
            [_call("one", "call_0"), _call("two", "call_0"), FinalAnswer("done")]
        )
        assert await agent.arun("go") == "done"
        steps = [c for c in _commits(agent.session_log) if c.kind == "step"]
        assert steps[0].call_ids == ("call_0",)
        assert steps[1].call_ids != ("call_0",)
        assert [message.text for message in agent.memory.get_history()] == [
            "go",
            "one",
            '<observation tool="echo">\necho one\n</observation>',
            "two",
            '<observation tool="echo">\necho two\n</observation>',
            "done",
        ]

    @pytest.mark.asyncio
    async def test_a_stateless_run_starts_from_a_reset(self):
        agent = _agent([FinalAnswer("one"), FinalAnswer("two")], stateless=True)
        await agent.arun("first")
        await agent.arun("second")
        assert sum(isinstance(r, Reset) for r in agent.session_log.records) == 2
        assert [message.text for message in agent.memory.get_history()] == [
            "second",
            "two",
        ]

    @pytest.mark.asyncio
    async def test_the_window_holds_after_each_append(self):
        agent = _agent(
            [_call("a"), _call("b"), _call("c"), FinalAnswer("done")],
            memory=WorkingMemory(max_size=3),
        )
        await agent.arun("go")
        texts = [message.text for message in agent.memory.get_history()]
        assert texts == ["go", "done"]
        trims = [r for r in agent.session_log.records if isinstance(r, Range)]
        assert trims and all(r.cause == "trim" for r in trims)


class _CustomMemory(AbstractMemory):
    """A memory of an adopter's own, which the agent refuses."""

    def add_message(self, message: Message) -> None:
        pass

    def get_history(self) -> List[Message]:
        return []

    def clear(self) -> None:
        pass


class _WindowSubclass(WorkingMemory):
    """A subclass of a shipped memory is a custom memory too."""


class TestACustomMemoryIsRefused:
    @pytest.mark.parametrize("memory_type", [_CustomMemory, _WindowSubclass])
    def test_construction_refuses_a_custom_memory_saying_what_to_use(self, memory_type):
        with pytest.raises(ConfigurationError) as refused:
            _agent([], memory=memory_type())
        text = str(refused.value)
        assert memory_type.__name__ in text
        assert "WorkingMemory" in text and "SummarizingMemory" in text
        assert "session_log" in text

    def test_the_setter_refuses_a_custom_memory_and_keeps_the_log(self):
        agent = _agent([])
        memory, log = agent.memory, agent.session_log
        with pytest.raises(ConfigurationError, match="_CustomMemory"):
            agent.memory = _CustomMemory()
        assert agent.memory is memory
        assert agent.session_log is log

    def test_both_shipped_memories_are_taken(self):
        llm = ChatModel(ScriptedAdapter([]))
        for memory in (WorkingMemory(), SummarizingMemory(llm)):
            agent = _agent([], memory=memory)
            assert agent.memory is memory
            assert agent.session_log is memory.session_log

    def test_the_worker_manager_refuses_a_custom_memory(self):
        llm = ChatModel(ScriptedAdapter([]))
        with pytest.raises(ConfigurationError, match="_CustomMemory"):
            build_worker_manager(llm, [_EchoTool()], memory=_CustomMemory())
