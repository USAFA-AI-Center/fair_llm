# <NOT_REVIEWED>
"""A chat model that returns one fixed completion, for driving a planner through aplan."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Dict, Iterator, List, Mapping, Optional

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
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="fake", model_name="fake", provider="fake", adapter_kwargs={}
        )


class SchemaReplyModel(ReplyModel):
    """Returns fixed completions and declares response_schema, recording each call's options.

    texts are returned in order, the last one repeating. refusal is what
    response_schema_refusal answers (None: the model carries any schema).
    """

    def __init__(self, *texts: str, refusal: Optional[str] = None) -> None:
        super().__init__(texts[0] if texts else "")
        self.texts = list(texts) or [""]
        self.refusal = refusal
        self.calls: List[Dict[str, Any]] = []

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self.calls.append(dict(kwargs))
        index = min(len(self.calls) - 1, len(self.texts) - 1)
        return Message(role="assistant", content=self.texts[index])

    async def ainvoke(self, messages: List[Message], **kwargs: Any) -> Message:
        return self.invoke(messages, **kwargs)

    async def astream(
        self, messages: List[Message], **kwargs: Any
    ) -> AsyncIterator[Message]:
        reply = self.invoke(messages, **kwargs)
        text = reply.content if isinstance(reply.content, str) else ""
        for start in range(0, len(text), 7):
            yield Message(role="assistant", content=text[start : start + 7])

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=True,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=frozenset({"max_tokens", "stop", "response_schema"}),
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def response_schema_refusal(self, schema: Mapping[str, Any]) -> Optional[str]:
        return self.refusal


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


class GatedScriptModel(ReplyModel):
    """Returns its completions in order through the capability gate, like an adapter.

    Every entry consults the bound capability bag first, so a denied call
    raises CapabilityDeniedError before any reply; texts are returned in
    order, the last one repeating. The model id is model_name.
    """

    def __init__(self, *texts: str, model_name: str = "gated-model") -> None:
        super().__init__("")
        self._texts = list(texts)
        self.model_name = model_name
        self.calls = 0

    def invoke(self, messages: List[Message], **kwargs: Any) -> Message:
        self._enforce_model_capability()
        text = self._texts[min(self.calls, len(self._texts) - 1)] if self._texts else ""
        self.calls += 1
        return Message(role="assistant", content=text)

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="gated",
            model_name=self.model_name,
            provider="fake",
            adapter_kwargs={},
        )
