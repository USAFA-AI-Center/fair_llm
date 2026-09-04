"""Shared settings -> chat-model helper for research demos."""

from __future__ import annotations

from fairlib import (
    AnthropicAdapter,
    HuggingFaceAdapter,
    OllamaAdapter,
    OpenAIAdapter,
    settings,
)
from fairlib.core.interfaces.llm import AbstractChatModel


class _DefaultsChatModel(AbstractChatModel):
    """Merge settings temperature/max_tokens into invoke kwargs."""

    def __init__(
        self,
        inner: AbstractChatModel,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._inner = inner
        self._defaults: dict = {}
        if temperature is not None:
            self._defaults["temperature"] = temperature
        if max_tokens is not None:
            self._defaults["max_tokens"] = max_tokens

    def _merge(self, kwargs: dict) -> dict:
        return {**self._defaults, **kwargs}

    def invoke(self, messages, **kwargs):
        return self._inner.invoke(messages, **self._merge(kwargs))

    async def ainvoke(self, messages, **kwargs):
        return await self._inner.ainvoke(messages, **self._merge(kwargs))

    def stream(self, messages, **kwargs):
        yield from self._inner.stream(messages, **self._merge(kwargs))

    async def astream(self, messages, **kwargs):
        async for chunk in self._inner.astream(messages, **self._merge(kwargs)):
            yield chunk

    def get_model_capabilities(self):
        return self._inner.get_model_capabilities()

    def describe_config(self):
        return self._inner.describe_config()

    def estimate_token_count(self, text: str) -> int:
        return self._inner.estimate_token_count(text)

    def bind_event_bus(self, bus) -> None:
        self._inner.bind_event_bus(bus)


def chat_model_from_settings():
    """Build the configured default chat model for demos.

    Returns None when the provider is unsupported (caller should exit non-zero).
    """
    key = settings.default_model
    cfg = settings.models[key]
    provider = str(cfg.provider).lower()
    temperature = getattr(cfg, "temperature", None)
    max_tokens = getattr(cfg, "max_tokens", None)
    if provider == "openai":
        inner = OpenAIAdapter(model_name=cfg.model_name)
    elif provider == "anthropic":
        inner = AnthropicAdapter(model_name=cfg.model_name)
    elif provider == "ollama":
        inner = OllamaAdapter(model_name=cfg.model_name)
    elif provider in {"huggingface", "hf", "local"}:
        # HuggingFaceAdapter accepts temperature / max_new_tokens on the ctor.
        # Demos need 4-bit load on shared GPUs; schema has no quantized field.
        hf_kwargs = {"quantized": True}
        if temperature is not None:
            hf_kwargs["temperature"] = temperature
        if max_tokens is not None:
            hf_kwargs["max_new_tokens"] = max_tokens
        return HuggingFaceAdapter(cfg.model_name, **hf_kwargs)
    else:
        print(
            f"Unsupported settings.models[{key!r}].provider={cfg.provider!r} for demo"
        )
        return None
    return _DefaultsChatModel(inner, temperature=temperature, max_tokens=max_tokens)
