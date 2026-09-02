"""Shared settings -> chat-model helper for research demos."""

from __future__ import annotations

from fairlib import (
    AnthropicAdapter,
    HuggingFaceAdapter,
    OllamaAdapter,
    OpenAIAdapter,
    settings,
)


def chat_model_from_settings():
    """Build the configured default chat model for demos.

    Returns None when the provider is unsupported (caller should exit non-zero).
    """
    key = settings.default_model
    cfg = settings.models[key]
    provider = str(cfg.provider).lower()
    if provider == "openai":
        return OpenAIAdapter(model_name=cfg.model_name)
    if provider == "anthropic":
        return AnthropicAdapter(model_name=cfg.model_name)
    if provider == "ollama":
        return OllamaAdapter(model_name=cfg.model_name)
    if provider in {"huggingface", "hf", "local"}:
        return HuggingFaceAdapter(cfg.model_name)
    print(f"Unsupported settings.models[{key!r}].provider={cfg.provider!r} for demo")
    return None
