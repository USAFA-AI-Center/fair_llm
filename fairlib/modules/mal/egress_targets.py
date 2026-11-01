# <NOT_REVIEWED>
"""Derive static network egress declarations from MAL adapter endpoints."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from fairlib.core.chat_model import ChatModel
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.limits import exact_isinstance


def declared_egress_for_llm(
    llm: AbstractChatModel,
) -> Optional[Sequence[Tuple[str, int]]]:
    """Return (host, port) tuples the injected LLM adapter may contact.

    Keeps provider-specific hostnames inside modules/mal/ so action and agent
    tools do not hardcode provider endpoints. A ChatModel answers from
    its adapter's declaration, and None when that declaration is empty.
    """
    if exact_isinstance(llm, ChatModel):
        return llm.network_egress() or None
    return None


def is_local_llm_adapter(llm: AbstractChatModel) -> bool:
    """True when the adapter performs inference locally without remote API egress."""
    return exact_isinstance(llm, ChatModel) and not llm.network_egress()
