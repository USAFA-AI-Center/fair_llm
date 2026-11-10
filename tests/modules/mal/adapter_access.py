# <NOT_REVIEWED>
# tests/modules/mal/adapter_access.py
"""The one place a test reaches into a ChatModel or an adapter's private state."""

from typing import Any

from fairlib.core.chat_model import ChatModel
from fairlib.modules.mal.client_per_loop import ClientPerLoop


def use_client(adapter: Any, client: Any) -> None:
    """Make adapter call through client on every event loop."""
    adapter._clients = ClientPerLoop(lambda: client)


def adapter_of(model: ChatModel) -> Any:
    """The adapter model drives, for a test that did not build it."""
    return model._adapter


def breaker_registry_of(model: ChatModel) -> Any:
    """The registry of model's breakers, for a test that trips one."""
    return model._guard._breaker_registry
