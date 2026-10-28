# <NOT_REVIEWED>
"""SimpleAgent starts every registered tool's run-scoped state at the start of each run."""

import asyncio
import json
from typing import Any, List

import pytest
from pydantic import BaseModel

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
    ToolRunContext,
)
from fairlib.core.message import Message
from fairlib.core.types import Document
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.rag_tool import RAGQueryTool
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.react_planner import ReActPlanner
from tests.modules.planning.scripted_model import ReplyModel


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


class _ScriptedModel(ReplyModel):
    """Answers each call with the next scripted reply and runs a probe before it."""

    def __init__(self, *replies: str, probe=None) -> None:
        super().__init__(replies[0])
        self.replies = list(replies)
        self.calls = 0
        self.probe = probe

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        if self.probe is not None:
            self.probe()
        reply = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        return Message(role="assistant", content=reply)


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

    def on_run_start(self, context: ToolRunContext) -> None:
        self.run_ids.append(context.run_id)

    async def acall(self, tool_input: _Input) -> ToolOutput:
        return TextResult(result=tool_input.text)


def _agent(model, *tools: AbstractTool, stateless: bool = True) -> SimpleAgent:
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    planner = ReActPlanner(llm=model, tool_registry=registry, stream=False)
    return SimpleAgent(
        model,
        planner,
        WorkingMemory(),
        tool_executor=ToolExecutor(registry),
        stateless=stateless,
    )


def test_two_runs_on_one_rag_tool_each_start_at_s1():
    class _Retriever:
        async def aretrieve(self, query: str, top_k: int = 2, **kwargs):
            return [Document(page_content=f"passage about {query}")]

    rag_tool = RAGQueryTool(_Retriever(), top_k=1)
    model = _ScriptedModel(
        _call("search_knowledge_base", {"query": "frost"}), _final("Frost [S1].")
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


def test_every_registered_tool_starts_once_per_run_before_the_first_model_call():
    first, second = _RunScopedTool("first"), _RunScopedTool("second")
    seen_at_first_call: List[tuple] = []

    def probe() -> None:
        if model.calls == 0 or not seen_at_first_call:
            seen_at_first_call.append((len(first.run_ids), len(second.run_ids)))

    model = _ScriptedModel(_final("ok"), probe=probe)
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
    model = _ScriptedModel(_final("ok"))
    agent = _agent(model, tool, stateless=False)
    agent.memory.add_message(Message(role="user", content="restored request"))
    assert asyncio.run(agent.arun("restored request", resume=True)) == "ok"
    assert len(tool.run_ids) == 1


def test_a_tool_whose_run_start_raises_fails_the_run_before_the_first_model_call():
    for raised, expected in (
        (ValueError("state store unreachable"), ToolInvocationError),
        (ConfigurationError("tool misconfigured"), ConfigurationError),
    ):

        class _Failing(_RunScopedTool):
            def on_run_start(self, context: ToolRunContext) -> None:
                raise raised

        model = _ScriptedModel(_final("ok"))
        agent = _agent(model, _Failing("failing"))
        with pytest.raises(expected) as caught:
            asyncio.run(agent.arun("go"))
        assert model.calls == 0
        if expected is ToolInvocationError:
            assert caught.value.tool_name == "failing"
            assert "state store unreachable" in str(caught.value)
        else:
            # A fairlib error from the tool propagates unchanged.
            assert caught.value is raised
