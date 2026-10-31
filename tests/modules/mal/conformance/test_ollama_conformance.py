# <NOT_REVIEWED>
# test_ollama_conformance.py

"""The OllamaAdapter through the shared chat-model conformance suite."""

import asyncio
import contextlib
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

httpx = pytest.importorskip("httpx", reason="httpx not installed")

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
from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

_REPLY = "ready."
_CHUNK_TEXTS = (_REPLY[:3], _REPLY[3:])


class _FakeStreamResponse:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def raise_for_status(self) -> None:
        return None

    async def aiter_lines(self):
        for text in _CHUNK_TEXTS:
            yield json.dumps({"message": {"content": text}})
        yield json.dumps(
            {
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 9,
                "eval_count": 1,
                "total_duration": 3_000_000,
            }
        )


def _conforming_case(options=None) -> ChatModelConformanceCase:
    """The case over a fresh adapter; options are its construction options.

    The case built without options supplies construction_stop_case, which
    builds this case again with one construction stop.
    """
    adapter = OllamaAdapter(
        model_name="conformance-llama", vision=True, options=options
    )

    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = {
        "model": "conformance-llama",
        "message": {"role": "assistant", "content": _REPLY},
        "prompt_eval_count": 9,
        "eval_count": 1,
        "total_duration": 3_000_000,
        "done_reason": "stop",
    }
    # A request carrying a tool turn reads /api/show; this reply states no
    # native tool-result support, so the case exercises the declared-False
    # path on purpose.
    show = MagicMock()
    show.raise_for_status = MagicMock()
    show.json.return_value = {
        "capabilities": ["completion"],
        "template": "",
        "model_info": {
            "tokenizer.ggml.tokens": ["hi", "<|im_start|>", "<|im_end|>"],
            "tokenizer.ggml.token_type": [1, 3, 3],
        },
    }

    held: dict = {"gate": None}

    @contextlib.contextmanager
    def install_gate(gate):
        # Every reply the fake serves waits in the gate while it is installed.
        held["gate"] = gate
        try:
            yield
        finally:
            held["gate"] = None

    async def post(url: str, **kwargs: object) -> MagicMock:
        gate = held["gate"]
        if url.endswith("/api/show"):
            return show
        if gate is None:
            return response
        # The sync invoke runs this on a loop of its own per call.
        async with gate.ahold():
            return response

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    client.stream = MagicMock(side_effect=lambda *args, **kwargs: _FakeStreamResponse())
    adapter.client = client

    def recorded_request() -> object:
        chats = [
            call
            for call in client.post.call_args_list
            if not call.args[0].endswith("/api/show")
        ]
        return chats[-1].kwargs.get("json") if chats else None

    @contextlib.contextmanager
    def failure_mode():
        healthy = client.post
        client.post = AsyncMock(side_effect=httpx.ConnectError("transport down"))
        try:
            yield
        finally:
            client.post = healthy

    @contextlib.contextmanager
    def billed_failure_mode():
        # A counted reply whose content the adapter cannot read.
        unreadable = MagicMock()
        unreadable.raise_for_status = MagicMock()
        unreadable.json.return_value = {
            "model": "conformance-llama",
            "message": {"role": "assistant", "content": ["not", "text"]},
            "prompt_eval_count": 1000,
            "eval_count": 50,
            "done": True,
            "done_reason": "stop",
        }

        async def counted(url: str, **kwargs: object) -> MagicMock:
            return show if url.endswith("/api/show") else unreadable

        healthy = client.post
        client.post = AsyncMock(side_effect=counted)
        try:
            yield Usage(prompt_tokens=1000, completion_tokens=50)
        finally:
            client.post = healthy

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
        expected_control_texts=frozenset({"<|im_start|>", "<|im_end|>"}),
        construction_stop_case=(
            None if options else lambda stop: _conforming_case({"stop": [stop]})
        ),
        concurrency_gate=install_gate,
    )


def test_ollama_adapter_conforms():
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
    for check in ("control_token_texts_declared", "control_token_text_inert"):
        finding = next(f for f in report.findings if f.check == check)
        assert finding.status is CheckStatus.PASSED, report.render()
