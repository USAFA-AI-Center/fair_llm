# tests/modules/agent/test_tool_run_start.py
"""SimpleAgent starts every registered tool's run-scoped state at the start of each run."""

import asyncio
import json
from typing import List

import pytest
from pydantic import BaseModel

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.events import LoopGuardTrippedEvent
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import Message
from fairlib.core.model_events import ModelRequest
from fairlib.core.session_records import Commit
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_observations import repeated_call_note
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    Document,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
)
from fairlib.modules.action.tools.rag_tool import RAGQueryTool
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.fake_adapter import FakeAdapter, fake_capabilities


def _final(text: str) -> str:
    return json.dumps(
        {
            "thought": "done",
            "action": {"tool_name": "final_answer", "tool_input": {"text": text}},
        }
    )


def _call(tool_name: str, tool_input: dict) -> str:
    return json.dumps(
        {
            "thought": "look it up",
            "action": {"tool_name": tool_name, "tool_input": tool_input},
        }
    )


class _Input(BaseModel):
    text: str


class _RunScopedTool(AbstractTool):
    """Counts its run starts and records the run ids it saw."""

    description = "Records each run start."
    input_schema = _Input
    output_schema = TextResult
    side_effect = SideEffect.READ_ONLY

    def __init__(self, name: str) -> None:
        self.name = name
        self.run_ids: List[str] = []

    async def on_run_start(self, context: ToolRunContext) -> None:
        self.run_ids.append(context.run_id)

    async def acall(self, tool_input: _Input, context: ToolCallContext) -> ToolOutput:
        return TextResult(result=tool_input.text)


def _agent(model, *tools: AbstractTool) -> SimpleAgent:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    planner = ReActPlanner(llm=model, tool_registry=registry, stream=False)
    return SimpleAgent(
        model,
        planner,
        tool_executor=ToolExecutor(registry),
    )


def test_two_runs_on_one_rag_tool_each_start_at_s1():
    class _Retriever(AbstractRetriever):
        async def aretrieve(self, query: str, top_k: int = 2, **kwargs):
            return [Document(page_content=f"passage about {query}")]

    rag_tool = RAGQueryTool(_Retriever(), top_k=1)
    one_run = [
        _call("search_knowledge_base", {"query": "frost"}),
        _final("Frost [S1]."),
    ]
    model = ChatModel(
        ScriptedAdapter(one_run * 2, capabilities=fake_capabilities(streaming=False))
    )
    agent = _agent(model, rag_tool)
    markers = []
    for _ in range(2):
        assert asyncio.run(agent.arun("what about frost?")) == "Frost [S1]."
        # The grounded context stays readable after the run.
        context = rag_tool.grounded_context
        assert context is not None
        markers.append([source.marker for source in context.sources])
    assert markers == [["[S1]"], ["[S1]"]]


def test_the_same_search_repeated_in_a_run_trips_the_loop_guard_and_the_model_reads_the_note():
    class _Retriever(AbstractRetriever):
        async def aretrieve(self, query: str, top_k: int = 2, **kwargs):
            return [Document("snow falls"), Document("ice melts")]

    script = [_call("search_knowledge_base", {"query": "frost"})] * 2
    script.append(_final("Frost [S1]."))
    requests: List[ModelRequest] = []

    def reply(request: ModelRequest) -> str:
        requests.append(request)
        return script[len(requests) - 1]

    model = ChatModel(
        FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
    )
    registry = ToolRegistry()
    registry.register_tool(RAGQueryTool(_Retriever()))
    agent = SimpleAgent(
        model,
        ReActPlanner(llm=model, tool_registry=registry, stream=False),
        tool_executor=ToolExecutor(registry),
        repeated_call_threshold=2,
    )
    trips: List[LoopGuardTrippedEvent] = []
    agent.events.subscribe(LoopGuardTrippedEvent, trips.append)

    assert asyncio.run(agent.arun("what about frost?")) == "Frost [S1]."
    assert [trip.count for trip in trips] == [2]
    last = "\n".join(message.text for message in requests[-1].messages)
    assert repeated_call_note(["search_knowledge_base"]) in last


def test_every_registered_tool_starts_once_per_run_before_the_first_model_call():
    first, second = _RunScopedTool("first"), _RunScopedTool("second")
    seen_at_first_call: List[tuple] = []

    def reply(request: ModelRequest) -> str:
        if not seen_at_first_call:
            seen_at_first_call.append((len(first.run_ids), len(second.run_ids)))
        return _final("ok")

    model = ChatModel(
        FakeAdapter(reply, capabilities=fake_capabilities(streaming=False))
    )
    agent = _agent(model, first, second)
    asyncio.run(agent.arun("one"))
    asyncio.run(agent.arun("two"))
    assert len(first.run_ids) == 2 and len(second.run_ids) == 2
    assert seen_at_first_call[0] == (1, 1)
    # One run id per run, shared by every tool, different across runs.
    assert first.run_ids == second.run_ids
    assert first.run_ids[0] != first.run_ids[1]


def test_a_resumed_run_starts_its_tools_too():
    tool = _RunScopedTool("tool")
    model = ChatModel(
        ScriptedAdapter([_final("ok")], capabilities=fake_capabilities(streaming=False))
    )
    agent = _agent(model, tool)
    asyncio.run(
        agent.session_log.append([Commit("user", Message.user("restored request"))])
    )
    assert asyncio.run(agent.arun("restored request", resume=True)) == "ok"
    assert len(tool.run_ids) == 1


def test_a_tool_whose_run_start_raises_fails_the_run_before_the_first_model_call():
    for raised, expected in (
        (ValueError("state store unreachable"), ToolInvocationError),
        (ConfigurationError("tool misconfigured"), ConfigurationError),
    ):

        class _Failing(_RunScopedTool):
            async def on_run_start(self, context: ToolRunContext) -> None:
                raise raised

        # An empty script refuses a model call, so reaching the model fails the test.
        model = ChatModel(
            ScriptedAdapter([], capabilities=fake_capabilities(streaming=False))
        )
        agent = _agent(model, _Failing("failing"))
        with pytest.raises(expected) as caught:
            asyncio.run(agent.arun("go"))
        if expected is ToolInvocationError:
            assert isinstance(caught.value, ToolInvocationError)
            assert caught.value.tool_name == "failing"
            assert "state store unreachable" in str(caught.value)
        else:
            # A fairlib error from the tool propagates unchanged.
            assert caught.value is raised
