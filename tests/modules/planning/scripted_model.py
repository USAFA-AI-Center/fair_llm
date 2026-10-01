"""A chat model that returns one fixed completion, for driving a planner through aplan."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Iterator, List, Optional

from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.message import FinalAnswer, Message, ToolCallBatch


class ReplyModel(AbstractChatModel):
    """Returns one fixed completion."""

    def __init__(self, text: str) -> None:
        self.text = text

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return Message(role="assistant", content=self.text)

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages)

    def stream(self, messages: List[Message], **kwargs: Any) -> Iterator[Message]:
        yield self.invoke(messages)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        yield self.invoke(messages)

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset(GENERATION_OPTION_NAMES),
            tool_results=False,
            max_stop_sequences=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


def plan_text(
    planner_class: Any,
    registry: Any,
    text: str,
    *,
    bus: Optional[AbstractEventBus] = None,
    provider: str = "test",
) -> FinalAnswer | ToolCallBatch:
    """Run one aplan of planner_class over registry with text as the model's completion."""
    planner = planner_class(
        llm=ReplyModel(text), tool_registry=registry, provider=provider, stream=False
    )
    if bus is not None:
        planner.bind_event_bus(bus)
    return asyncio.run(planner.aplan([], "go"))
