"""Shared deterministic components for runnable FAIR-LLM demos.

These helpers keep demos self-contained and offline while still exercising the
real framework loop: SimpleAgent -> ReActPlanner -> ToolExecutor -> Tool.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, Iterable

from fairlib import (
    AbstractChatModel,
    AbstractTool,
    Message,
    ReActPlanner,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)


def react_json(tool_name: str, tool_input: str, thought: str) -> str:
    """Return one JSON ReAct planner response."""

    return json.dumps(
        {
            "thought": thought,
            "action": {"tool_name": tool_name, "tool_input": tool_input},
        }
    )


class ScriptedChatModel(AbstractChatModel):
    """Deterministic chat model for demos.

    Each planner call consumes one pre-scripted assistant message. This behaves
    like a small offline LLM adapter, which means demos run without API keys but
    still go through the real ReActPlanner parser and SimpleAgent loop.
    """

    def __init__(self, responses: Iterable[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def _next_message(self, messages: list[Message]) -> Message:
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("ScriptedChatModel has no responses left.")
        return Message(role="assistant", content=self._responses.pop(0))

    def invoke(self, messages: list[Message], **kwargs: Any) -> Message:
        return self._next_message(messages)

    async def ainvoke(self, messages: list[Message], **kwargs: Any) -> Message:
        return self._next_message(messages)

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages, **kwargs)

    async def astream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[Message]:
        yield await self.ainvoke(messages, **kwargs)

    def get_model_capabilities(self) -> dict[str, Any]:
        return {"function_calling": False, "tool_calling": False, "max_context_window": 8192}


class StaticLookupTool(AbstractTool):
    """Small deterministic lookup tool used by agentic demos."""

    name = "static_lookup"
    description = "Looks up facts from a small in-memory demo knowledge base."

    def __init__(self, facts: dict[str, str]) -> None:
        self._facts = dict(facts)

    def use(self, tool_input: str) -> str:
        return self._facts.get(tool_input, f"No stored fact for {tool_input!r}.")


def build_agent(llm: AbstractChatModel, tools: Iterable[AbstractTool], *, max_steps: int = 5) -> SimpleAgent:
    """Build a real SimpleAgent using fairlib's planner, executor, registry, and memory."""

    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    planner = ReActPlanner(llm, registry)
    executor = ToolExecutor(registry)
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=WorkingMemory(),
        max_steps=max_steps,
    )
