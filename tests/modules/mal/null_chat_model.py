"""Null chat model for tests and model-free SimpleAgent wiring."""

from __future__ import annotations

from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.message import Message
from fairlib.modules.mal.usage_mapping import usage_from_local_counts


class NullChatModel(AbstractChatModel):
    """Returns empty assistant messages; optional wrap of a real model."""

    def __init__(self, inner: AbstractChatModel | None = None) -> None:
        self._inner = inner

    def _empty_reply(self, messages) -> Message:
        prompt = sum(self.estimate_token_count(m.content or "") for m in messages)
        return Message(
            role="assistant",
            content="",
            usage=usage_from_local_counts(
                prompt_tokens=prompt,
                completion_tokens=0,
                max_new_tokens=None,
                model="null",
            ),
        )

    def invoke(self, messages, **kwargs):
        self._enforce_model_capability()
        if self._inner is None:
            with self._invocation(messages) as call:
                return call.completed(self._empty_reply(messages))
        return self._inner.invoke(messages, **kwargs)

    async def ainvoke(self, messages, **kwargs):
        self._enforce_model_capability()
        if self._inner is None:
            with self._invocation(messages) as call:
                return call.completed(self._empty_reply(messages))
        return await self._inner.ainvoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        self._enforce_model_capability()
        if self._inner is None:
            yield Message(role="assistant", content="")
            return
        yield from self._inner.stream(messages, **kwargs)

    async def astream(self, messages, **kwargs):
        self._enforce_model_capability()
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

    def estimate_token_count(self, text: str) -> int:
        if self._inner is not None:
            return self._inner.estimate_token_count(text)
        return super().estimate_token_count(text)

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        super().bind_event_bus(bus)
        if self._inner is not None:
            self._inner.bind_event_bus(bus)
