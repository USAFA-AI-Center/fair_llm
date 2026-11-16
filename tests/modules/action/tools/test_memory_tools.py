# tests/modules/action/tools/test_memory_tools.py
"""RememberTool and RecallTool, and a fact one run remembers reaching the next run's model."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

from fairlib.conformance.partners import (
    MinimalEmbedder,
    MinimalLongTermMemory,
    MinimalPlanner,
    ScriptedAdapter,
)
from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ContextContributedEvent, FairlibEvent
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.message import Message
from fairlib.core.tool_executor import ToolExecutor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import Taint, ToolCallContext
from fairlib.modules.action.tools.memory_tools import (
    RecallInput,
    RecallTool,
    RememberInput,
    RememberTool,
)
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.long_term import (
    RecallContextProvider,
    VectorLongTermMemory,
)
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore


def _context(tool: AbstractTool, taint: Taint = Taint.UNTRUSTED) -> ToolCallContext:
    return ToolCallContext(
        "run-1", "c1", ManagedWorkspace(None, tool), None, taint, (), None
    )


def test_remember_stamps_the_run_and_its_taint_so_forget_undoes_the_run() -> None:
    memory = MinimalLongTermMemory()
    tool = RememberTool(memory)
    text = "The build server is ci-7."
    asyncio.run(tool.acall(RememberInput(text=text), _context(tool)))
    [kept] = asyncio.run(memory.recall(text))
    assert dict(kept.metadata) == {"run_id": "run-1", "taint": "untrusted"}
    assert asyncio.run(memory.forget({"taint": Taint.UNTRUSTED})) == 1
    assert asyncio.run(memory.recall(text)) == []


def test_recall_lists_what_it_recalls_or_says_it_recalled_nothing() -> None:
    memory = MinimalLongTermMemory()
    tool = RecallTool(memory, top_k=1)
    query = RecallInput(query="build server")
    empty = asyncio.run(tool.acall(query, _context(tool)))
    assert empty.render() == "Nothing was recalled for this query."
    for text in ("The build server is ci-7.", "Lunch is at noon."):
        asyncio.run(memory.remember(Message.user(text)))
    found = asyncio.run(tool.acall(query, _context(tool)))
    assert found.render() == (
        "Facts kept from earlier (they may be out of date; if this conversation says otherwise, it wins):\n"
        "- The build server is ci-7."
    )


def test_a_fact_remembered_in_one_run_reaches_the_model_in_the_next() -> None:
    memory = VectorLongTermMemory(InMemoryVectorStore(MinimalEmbedder()))
    registry = ToolRegistry()
    registry.register_tool(RememberTool(memory))
    call = {"tool": "remember", "input": {"text": "The build server is ci-7."}}
    llm = ChatModel(
        ScriptedAdapter(
            [f"CALL\n{json.dumps(call)}", "ANSWER\nRemembered.", "ANSWER\nci-7"]
        )
    )
    agent = SimpleAgent(
        llm,
        MinimalPlanner(llm, registry),
        tool_executor=ToolExecutor(registry),
        context_providers=[RecallContextProvider(memory)],
    )
    contributed: List[ContextContributedEvent] = []
    agent.events.subscribe(ContextContributedEvent, contributed.append)

    async def two_sessions() -> object:
        await agent.arun("Remember that my build server is ci-7.")
        await agent.session_log.reset()
        contributed.clear()
        return await agent.arun("Which build server do I use?")

    assert asyncio.run(asyncio.wait_for(two_sessions(), 30)) == "ci-7"
    assert [(event.provider_id, event.step) for event in contributed] == [("recall", 0)]
    assert "- The build server is ci-7." in contributed[0].messages[0].text


@dataclass(frozen=True)
class _MemoryHeard(FairlibEvent):
    member: str


class _PublishingMemory(MinimalLongTermMemory):
    """Publishes one event per remember and recall on the bus it is bound to."""

    events: Optional[AgentEventBus] = None

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self.events = events

    async def remember(self, message: Message) -> None:
        if self.events is not None:
            self.events.emit(_MemoryHeard("remember"))
        await super().remember(message)

    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        if self.events is not None:
            self.events.emit(_MemoryHeard("recall"))
        return await super().recall(query, top_k)


def test_a_memory_wired_through_the_tools_publishes_on_the_agent_bus_for_the_run() -> (
    None
):
    memory = _PublishingMemory()
    registry = ToolRegistry()
    registry.register_tool(RememberTool(memory))
    registry.register_tool(RecallTool(memory))
    calls = [
        {"tool": "remember", "input": {"text": "The build server is ci-7."}},
        {"tool": "recall", "input": {"query": "build server"}},
    ]
    script = [f"CALL\n{json.dumps(call)}" for call in calls] + ["ANSWER\nci-7"]
    llm = ChatModel(ScriptedAdapter(script))
    agent = SimpleAgent(
        llm, MinimalPlanner(llm, registry), tool_executor=ToolExecutor(registry)
    )
    heard: List[str] = []
    agent.events.subscribe(_MemoryHeard, lambda event: heard.append(event.member))
    assert asyncio.run(asyncio.wait_for(agent.arun("Keep and find it."), 30)) == "ci-7"
    assert heard == ["remember", "recall"]
    assert memory.events is None
