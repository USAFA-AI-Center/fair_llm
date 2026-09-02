"""Null chat model for tests and model-free SimpleAgent wiring."""

from __future__ import annotations

from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message


class NullChatModel(AbstractChatModel):
    """Returns empty assistant messages; optional wrap of a real model."""

    def __init__(self, inner: AbstractChatModel | None = None) -> None:
        self._inner = inner

    def invoke(self, messages, **kwargs):
        if self._inner is None:
            return Message(role="assistant", content="")
        return self._inner.invoke(messages, **kwargs)

    async def ainvoke(self, messages, **kwargs):
        if self._inner is None:
            return Message(role="assistant", content="")
        return await self._inner.ainvoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        if self._inner is None:
            yield Message(role="assistant", content="")
            return
        yield from self._inner.stream(messages, **kwargs)

    async def astream(self, messages, **kwargs):
        if self._inner is None:
            yield Message(role="assistant", content="")
            return
        async for chunk in self._inner.astream(messages, **kwargs):
            yield chunk

    def get_model_capabilities(self):
        if self._inner is None:
            return {}
        return self._inner.get_model_capabilities()

    def describe_config(self) -> ModelDescription:
        if self._inner is None:
            return ModelDescription(
                adapter="NullChatModel",
                model_name="null",
                provider="null",
                adapter_kwargs={},
            )
        return self._inner.describe_config()
