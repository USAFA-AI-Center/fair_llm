# <NOT_REVIEWED>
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
from fairlib.core.message import (
    MediaBlock,
    Message,
    TextBlock,
    Usage,
)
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

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    @property
    def _sync_text(self):
        return iter([_REPLY[:3], _REPLY[3:]])

    async def get_final_message(self):
        final = MagicMock()
        final.usage = MagicMock(input_tokens=9, output_tokens=1)
        final.stop_reason = "end_turn"
        final.model = "claude-3-opus"
        return final


def _conforming_case(options=None) -> ChatModelConformanceCase:
    """The case over a fresh adapter; options are its construction options.

    The case built without options supplies construction_stop_case, which
    builds this case again with one construction stop.
    """
    adapter = AnthropicAdapter(
        api_key="conformance-key", model_name="claude-3-opus", options=options
    )
    response = MagicMock()
    # Real Claude replies often lead with thinking; pin that shape here.
    text_block = MagicMock(type="text", text=_REPLY)
    response.content = [MagicMock(type="thinking", thinking=""), text_block]
    response.usage = MagicMock(input_tokens=9, output_tokens=1)
    response.stop_reason = "end_turn"
    response.model = "claude-3-opus"
    # Both clients record into one list, so the recorded request is the most
    # recent call whichever entry made it.
    # A reply with no text block (a thinking model that spent its budget
    # thinking): the provider counted the call.
    textless = MagicMock()
    textless.content = [MagicMock(type="thinking", thinking="...")]
    textless.usage = MagicMock(input_tokens=1000, output_tokens=50)
    textless.stop_reason = "end_turn"
    textless.model = "claude-3-opus"
    sent: list = []
    failing = {"on": False, "billed": False}

    held: dict = {"gate": None}

    @contextlib.contextmanager
    def install_gate(gate):
        # Every reply the fake serves waits in the gate while it is installed.
        held["gate"] = gate
        try:
            yield
        finally:
            held["gate"] = None

    def _reply(**kwargs):
        sent.append(kwargs)
        if failing["on"]:
            raise anthropic.APIConnectionError(
                request=httpx.Request("POST", "http://conformance.invalid")
            )
        return textless if failing["billed"] else response

    def _send(**kwargs):
        gate = held["gate"]
        if gate is None:
            return _reply(**kwargs)
        with gate.hold():
            return _reply(**kwargs)

    async def _asend(**kwargs):
        gate = held["gate"]
        if gate is None:
            return _reply(**kwargs)
        async with gate.ahold():
            return _reply(**kwargs)

    class _SyncStream(_FakeMessageStream):
        @property
        def text_stream(self):
            return self._sync_text

        def get_final_message(self):
            return asyncio.run(_FakeMessageStream.get_final_message(self))

    adapter.async_client = MagicMock()
    adapter.async_client.messages.create = AsyncMock(side_effect=_asend)
    adapter.async_client.messages.stream = MagicMock(
        side_effect=lambda **kwargs: _FakeMessageStream()
    )
    adapter.sync_client = MagicMock()
    adapter.sync_client.messages.create = MagicMock(side_effect=_send)
    adapter.sync_client.messages.stream = MagicMock(
        side_effect=lambda **kwargs: _SyncStream()
    )

    def recorded_request() -> object:
        return sent[-1] if sent else None

    @contextlib.contextmanager
    def failure_mode():
        failing["on"] = True
        try:
            yield
        finally:
            failing["on"] = False

    @contextlib.contextmanager
    def billed_failure_mode():
        failing["billed"] = True
        try:
            yield Usage(prompt_tokens=1000, completion_tokens=50)
        finally:
            failing["billed"] = False

    return ChatModelConformanceCase(
        model=adapter,
        recorded_request=recorded_request,
        failure_mode=failure_mode,
        billed_failure_mode=billed_failure_mode,
        vision_sample=Message(
            role="user",
            content=(
                TextBlock("what is in this image?"),
                MediaBlock("image/png", b"\xff\xd8\xffconformance-frame"),
            ),
        ),
        timeout_seconds=10,
        construction_stop_case=(
            None if options else lambda stop: _conforming_case({"stop": [stop]})
        ),
        concurrency_gate=install_gate,
    )


def _report(case: ChatModelConformanceCase):
    return asyncio.run(asyncio.wait_for(acheck_chat_model_conformance(case), 60))


def test_anthropic_adapter_conforms():
    report = _report(_conforming_case())
    assert report.ok, report.render()
    off_loop = next(
        f for f in report.findings if f.check == "ainvoke_budget_steps_off_loop"
    )
    assert off_loop.status is CheckStatus.PASSED, report.render()
    merge = next(f for f in report.findings if f.check == "construction_stop_merge")
    assert merge.status is CheckStatus.PASSED, report.render()
    billed = next(f for f in report.findings if f.check == "billed_failure_accounting")
    assert billed.status is CheckStatus.PASSED, report.render()
    concurrent = next(f for f in report.findings if f.check == "concurrent_calls")
    assert concurrent.status is CheckStatus.PASSED, report.render()
    assert "64 in flight together" in concurrent.detail, report.render()


def test_anthropic_system_message_reaches_the_payload():
    report = _report(_conforming_case())
    delivery = next(f for f in report.findings if f.check == "system_message_delivery")
    assert delivery.status is CheckStatus.PASSED, report.render()
