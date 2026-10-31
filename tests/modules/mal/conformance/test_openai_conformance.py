# <NOT_REVIEWED>
# test_openai_conformance.py

"""The OpenAIAdapter through the shared chat-model conformance suite."""

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

openai = pytest.importorskip("openai", reason="openai SDK not installed")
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
from fairlib.modules.mal.openai_adapter import OpenAIAdapter

_REPLY = "ready."
_CHUNK_TEXTS = (_REPLY[:3], _REPLY[3:])


def _completion_response() -> MagicMock:
    message = MagicMock()
    message.content = _REPLY
    message.tool_calls = None
    response = MagicMock()
    choice = MagicMock(message=message)
    choice.finish_reason = "stop"
    response.choices = [choice]
    response.usage = MagicMock(prompt_tokens=9, completion_tokens=1)
    response.model = "gpt-conformance"
    return response


def _chunks() -> list:
    """The text chunks, the finish reason, then the usage chunk include_usage asks for."""
    chunks = []
    for text in _CHUNK_TEXTS:
        delta = MagicMock()
        delta.content = text
        choice = MagicMock(delta=delta)
        choice.finish_reason = None
        chunks.append(MagicMock(choices=[choice], usage=None, model="gpt-conformance"))
    chunks[-1].choices[0].finish_reason = "stop"
    chunks.append(
        MagicMock(
            choices=[],
            usage=MagicMock(prompt_tokens=9, completion_tokens=1),
            model="gpt-conformance",
        )
    )
    return chunks


class _AsyncChunks:
    def __aiter__(self):
        self._iter = iter(_chunks())
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def _conforming_case(options=None) -> ChatModelConformanceCase:
    """The case over a fresh adapter; options are its construction options.

    The case built without options supplies construction_stop_case, which
    builds this case again with one construction stop.
    """
    adapter = OpenAIAdapter(
        api_key="conformance-key", model_name="gpt-4o", options=options
    )

    held: dict = {"gate": None}

    @contextlib.contextmanager
    def install_gate(gate):
        # Every reply the fake serves waits in the gate while it is installed.
        held["gate"] = gate
        try:
            yield
        finally:
            held["gate"] = None

    def sync_reply(**kwargs):
        if kwargs.get("stream"):
            return iter(_chunks())
        return _completion_response()

    def sync_create(**kwargs):
        gate = held["gate"]
        if gate is None:
            return sync_reply(**kwargs)
        with gate.hold():
            return sync_reply(**kwargs)

    async def async_reply(**kwargs):
        adapter.async_client.last_kwargs = kwargs
        if kwargs.get("stream"):
            return _AsyncChunks()
        return _completion_response()

    async def async_create(**kwargs):
        gate = held["gate"]
        if gate is None:
            return await async_reply(**kwargs)
        async with gate.ahold():
            return await async_reply(**kwargs)

    adapter.sync_client = MagicMock()
    adapter.sync_client.chat.completions.create = MagicMock(side_effect=sync_create)
    adapter.async_client = MagicMock()
    adapter.async_client.chat.completions.create = MagicMock(side_effect=async_create)
    adapter.async_client.last_kwargs = None

    def recorded_request() -> object:
        return adapter.async_client.last_kwargs

    @contextlib.contextmanager
    def failure_mode():
        error = openai.APIConnectionError(
            request=httpx.Request("POST", "http://conformance.invalid")
        )
        adapter.async_client.chat.completions.create = MagicMock(side_effect=error)
        try:
            yield
        finally:
            adapter.async_client.chat.completions.create = MagicMock(
                side_effect=async_create
            )

    @contextlib.contextmanager
    def billed_failure_mode():
        # A strict-mode refusal: the provider counted the call.
        refusal = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, refusal="No."),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=1000,
                completion_tokens=50,
                total_tokens=1050,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
            model="gpt-conformance",
        )

        async def refused(**kwargs):
            return refusal

        adapter.async_client.chat.completions.create = MagicMock(side_effect=refused)
        try:
            yield Usage(prompt_tokens=1000, completion_tokens=50)
        finally:
            adapter.async_client.chat.completions.create = MagicMock(
                side_effect=async_create
            )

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


def test_openai_adapter_conforms():
    report = asyncio.run(
        asyncio.wait_for(acheck_chat_model_conformance(_conforming_case()), 60)
    )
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
