"""Derive static network egress declarations from MAL adapter endpoints."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
from urllib.parse import urlparse

from fairlib.core.errors import ConfigurationError, EgressPolicyDeniedError
from fairlib.core.interfaces.llm import AbstractChatModel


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


def assert_adapter_egress_allowed(
    host: str,
    port: int,
    *,
    allow_loopback: bool = False,
    what: str = "adapter endpoint",
) -> None:
    """Refuse denylisted MAL endpoints (metadata / private / multicast).

    Uses the same BasicSecurityManager denylist as tool egress so the LLM
    plane cannot reach cloud metadata via manager_ip / Ollama host. When
    allow_loopback is True (Ollama), an explicit allowlist entry for the
    loopback host is required for the grant to stick through peer checks.
    """
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    allowed = [(host, int(port))] if allow_loopback else None
    manager = BasicSecurityManager(
        allowed_egress=allowed,
        allow_loopback_egress=allow_loopback,
    )
    try:
        manager.validate_network_egress(host, int(port))
    except EgressPolicyDeniedError as exc:
        raise ConfigurationError(
            f"{what} {host}:{port} is blocked by the default egress denylist "
            "(loopback/private/link-local/multicast/metadata)."
        ) from exc


def declared_egress_for_llm(
    llm: AbstractChatModel,
) -> Optional[Sequence[Tuple[str, int]]]:
    """Return (host, port) tuples the injected LLM adapter may contact.

    Keeps provider-specific hostnames inside modules/mal/ so action and agent
    tools do not hardcode OpenAI/Anthropic endpoints.
    """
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
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

    return isinstance(llm, HuggingFaceAdapter)
