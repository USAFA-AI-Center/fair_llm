# <NOT_REVIEWED>
# tests/modules/planning/scripted_model.py
"""Scripted models and a sample tool registry, for driving a planner through aplan."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from pydantic import BaseModel, Field

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch
from fairlib.core.tool_registry import ToolRegistry
from fairlib.core.types import (
    ModelCapabilities,
    ModelDescription,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
)
from tests.fake_adapter import FakeAdapter, fake_capabilities

# A one-message history, for a planner call that is not the first turn.
HISTORY = [Message.user("hello")]


class _FieldyInput(BaseModel):
    query: str = Field(description="What to look for.")
    limit: int = Field(default=3, description="How many results.")


def _make_tool(tool_name: str) -> AbstractTool:
    """A read-only tool named tool_name that takes a query and a limit."""

    class _Tool(AbstractTool):
        name = tool_name
        description = f"Test tool {tool_name}."
        input_schema = _FieldyInput
        output_schema = TextResult
        side_effect = SideEffect.READ_ONLY

        async def acall(self, tool_input, context: ToolCallContext) -> ToolOutput:
            return TextResult(result=tool_name)

    return _Tool()


def _registry(n: int = 12) -> ToolRegistry:
    """A registry of n such tools, named tool_00, tool_01 and on."""
    registry = ToolRegistry()
    for i in range(n):
        registry.register_tool(_make_tool(f"tool_{i:02d}"))
    return registry


_REPLY_CAPABILITIES = fake_capabilities(streaming=False)
_NO_DIALECT = "this adapter names no response_schema dialect"


def reply_adapter(*texts: str) -> FakeAdapter:
    """An adapter that returns its completions in order, the last one repeating.

    It declares no response_schema, so a planner takes the text path, and it does not
    stream. Each request is on requests.
    """
    return FakeAdapter(
        list(texts) or [""], capabilities=_REPLY_CAPABILITIES, refusal=_NO_DIALECT
    )


def reply_model(*texts: str) -> ChatModel:
    """A ChatModel that returns its completions in order and refuses a call beyond them.

    It declares what reply_adapter does, for a test that reads nothing it was sent.
    """
    return ChatModel(
        ScriptedAdapter(list(texts) or [""], capabilities=_REPLY_CAPABILITIES)
    )


SCHEMA_CAPABILITIES = fake_capabilities(
    generation_options=frozenset({"max_tokens", "stop", "response_schema"})
)


def schema_adapter(
    *texts: str,
    refusal: Optional[str] = None,
    capabilities: ModelCapabilities = SCHEMA_CAPABILITIES,
) -> FakeAdapter:
    """An adapter that returns fixed completions and declares response_schema.

    texts are returned in order, the last one repeating. refusal is what
    response_schema_refusal answers (None: the model carries any schema). Each
    request is on requests; a reply streams in pieces of seven characters.
    """
    return FakeAdapter(
        list(texts) or [""], capabilities=capabilities, refusal=refusal, chunk_size=7
    )


def schema_reply_model(*texts: str, refusal: Optional[str] = None) -> ChatModel:
    """A ChatModel over schema_adapter, for a test that reads nothing it recorded."""
    return ChatModel(schema_adapter(*texts, refusal=refusal))


def plan_text(
    planner_class: Any,
    registry: Any,
    text: str,
    *,
    bus: Optional[AgentEventBus] = None,
) -> FinalAnswer | ToolCallBatch:
    """Run one aplan of planner_class over registry with text as the model's completion.

    planner_class is any callable that takes the planner's llm and
    tool_registry keywords, a configuration of ReActPlanner included.
    """
    planner = planner_class(llm=reply_model(text), tool_registry=registry, stream=False)
    if bus is not None:
        planner.bind_event_bus(bus)
    return asyncio.run(
        planner.aplan(
            [Message.user("go")], Message.user("go"), step=0, generation_options={}
        )
    )


def gated_adapter(*texts: str, model_name: str = "gated-model") -> FakeAdapter:
    """An adapter that returns its completions in order, the last one repeating.

    The model id is model_name, so a capability bag can grant or deny it. A denied
    call raises CapabilityDeniedError before the adapter is reached.
    """
    return FakeAdapter(
        list(texts) or [""],
        capabilities=_REPLY_CAPABILITIES,
        description=ModelDescription("gated", model_name, "fake", {}),
        refusal=_NO_DIALECT,
    )


def gated_script_model(*texts: str, model_name: str = "gated-model") -> ChatModel:
    """A ChatModel over gated_adapter, for a test that reads nothing it recorded."""
    return ChatModel(gated_adapter(*texts, model_name=model_name))
