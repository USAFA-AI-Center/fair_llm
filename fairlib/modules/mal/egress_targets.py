# <NOT_REVIEWED>
"""Derive static network egress declarations from MAL adapter endpoints."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
from urllib.parse import urlparse

from fairlib.core.chat_model import ChatModel
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import exact_isinstance


def _host_port_from_url(
    url: str, default_port: Optional[int] = None
) -> Optional[Tuple[str, int]]:
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = parsed.hostname
    if not host:
        return None
    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    elif default_port is not None:
        port = default_port
    else:
        port = 80
    return (host.lower(), port)


def declared_egress_for_llm(
    llm: AbstractChatModel,
) -> Optional[Sequence[Tuple[str, int]]]:
    """Return (host, port) tuples the injected LLM adapter may contact.

    Keeps provider-specific hostnames inside modules/mal/ so action and agent
    tools do not hardcode OpenAI/Anthropic endpoints. A ChatModel answers from
    its adapter's declaration, and None when that declaration is empty.
    """
    if exact_isinstance(llm, ChatModel):
        return llm.network_egress() or None
    # Local imports avoid import cycles and keep adapter types in MAL.
    from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter
    from fairlib.modules.mal.gemini_adapter import DEFAULT_GEMINI_HOST, GeminiAdapter
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter

    if isinstance(llm, OpenAIAdapter):
        return (("api.openai.com", 443),)
    if isinstance(llm, AnthropicAdapter):
        return (("api.anthropic.com", 443),)
    if isinstance(llm, GeminiAdapter):
        return (DEFAULT_GEMINI_HOST,)
    if isinstance(llm, OllamaAdapter):
        api_url = getattr(llm, "api_url", None)
        if isinstance(api_url, str):
            target = _host_port_from_url(api_url, 11434)
            return (target,) if target is not None else None
    if isinstance(llm, LoadBalancerAdapter):
        base_url = getattr(llm, "base_url", None)
        if isinstance(base_url, str):
            target = _host_port_from_url(base_url)
            return (target,) if target is not None else None
    return None


def is_local_llm_adapter(llm: AbstractChatModel) -> bool:
    """True when the adapter performs inference locally without remote API egress."""
    if exact_isinstance(llm, ChatModel):
        return not llm.network_egress()
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    return isinstance(llm, HuggingFaceAdapter)
