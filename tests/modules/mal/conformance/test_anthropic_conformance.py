# test_anthropic_conformance.py

"""The AnthropicAdapter through the shared chat-model conformance suite.

The transport is faked at the SDK-client boundary: the constructed adapter
keeps its real code paths and the case records what reaches the client.
"""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock

import pytest

anthropic = pytest.importorskip("anthropic", reason="anthropic SDK not installed")
import httpx

from fairlib.conformance import (
    ChatModelConformanceCase,
    CheckStatus,
    acheck_chat_model_conformance,
)
from fairlib.core.message import Message
from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

_REPLY = "ready."


class _FakeMessageStream:
    """The async context manager anthropic's messages.stream returns."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    @property
    def text_stream(self):
        async def chunks():
            yield _REPLY[:3]
            yield _REPLY[3:]

        return chunks()


def _conforming_case() -> ChatModelConformanceCase:
    adapter = AnthropicAdapter(api_key="conformance-key", model_name="claude-3-opus")
    response = MagicMock()
    # Real Claude replies often lead with thinking; pin that shape here.
    text_block = MagicMock(type="text", text=_REPLY)
    response.content = [MagicMock(type="thinking", thinking=""), text_block]
    response.usage = MagicMock(input_tokens=9, output_tokens=1)
    response.stop_reason = "end_turn"
    response.model = "claude-3-opus"
    adapter.async_client = MagicMock()
    adapter.async_client.messages.create = AsyncMock(return_value=response)
    adapter.async_client.messages.stream = MagicMock(
        side_effect=lambda **kwargs: _FakeMessageStream()
    )

    def recorded_request() -> object:
        call = adapter.async_client.messages.create.call_args
        return call.kwargs if call else None

    @contextlib.contextmanager
    def failure_mode():
        healthy = adapter.async_client.messages.create
        adapter.async_client.messages.create = AsyncMock(
            side_effect=anthropic.APIConnectionError(
                request=httpx.Request("POST", "http://conformance.invalid")
            )
        )
        try:
            yield
        finally:
            adapter.async_client.messages.create = healthy

    return ChatModelConformanceCase(
        model=adapter,
        recorded_request=recorded_request,
        failure_mode=failure_mode,
        vision_sample=Message(
            role="user",
            content="what is in this image?",
            images=(b"\xff\xd8\xffconformance-frame",),
        ),
        timeout_seconds=10,
    )


def _report(case: ChatModelConformanceCase):
    return asyncio.run(asyncio.wait_for(acheck_chat_model_conformance(case), 60))


def test_anthropic_adapter_conforms():
    report = _report(_conforming_case())
    assert report.ok, report.render()


def test_anthropic_system_message_reaches_the_payload():
    report = _report(_conforming_case())
    delivery = next(f for f in report.findings if f.check == "system_message_delivery")
    assert delivery.status is CheckStatus.PASSED, report.render()
