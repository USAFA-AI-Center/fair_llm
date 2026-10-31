# <NOT_REVIEWED>
# test_gemini_conformance.py

"""The GeminiAdapter through the shared chat-model conformance suite.

The transport is faked at the SDK-client boundary: the constructed adapter
keeps its real code paths and the case records what reaches the client.
"""

import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("google.genai", reason="google-genai SDK not installed")
from google.genai import errors as genai_errors
from google.genai import types as genai_types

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
from fairlib.modules.mal.gemini_adapter import GeminiAdapter

_REPLY = "ready."
_CHUNK_TEXTS = (_REPLY[:3], _REPLY[3:])


def _response(text, finish, with_usage):
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model", parts=[genai_types.Part.from_text(text=text)]
                ),
                finish_reason=finish,
            )
        ],
        usage_metadata=(
            genai_types.GenerateContentResponseUsageMetadata(
                prompt_token_count=9, candidates_token_count=1
            )
            if with_usage
            else None
        ),
        model_version="gemini-conformance",
    )


def _chunks():
    yield _response(_CHUNK_TEXTS[0], None, False)
    yield _response(_CHUNK_TEXTS[1], genai_types.FinishReason.STOP, True)


async def _achunks():
    for chunk in _chunks():
        yield chunk


def _conforming_case(options=None) -> ChatModelConformanceCase:
    """The case over a fresh adapter; options are its construction options.

    The case built without options supplies construction_stop_case, which
    builds this case again with one construction stop.
    """
    with contextlib.ExitStack() as stack:
        from unittest.mock import patch

        mock_genai = stack.enter_context(
            patch("fairlib.modules.mal.gemini_adapter.genai")
        )
        mock_genai.Client.return_value = MagicMock()
        adapter = GeminiAdapter(
            api_key="conformance-key",
            model_name="gemini-conformance",
            options=options,
        )
    response = _response(_REPLY, genai_types.FinishReason.STOP, True)
    client = adapter.client

    held: dict = {"gate": None}

    @contextlib.contextmanager
    def install_gate(gate):
        # Every reply the fake serves waits in the gate while it is installed.
        held["gate"] = gate
        try:
            yield
        finally:
            held["gate"] = None

    def generate(**kwargs):
        gate = held["gate"]
        if gate is None:
            return response
        with gate.hold():
            return response

    async def agenerate(**kwargs):
        gate = held["gate"]
        if gate is None:
            return response
        async with gate.ahold():
            return response

    client.models.generate_content = MagicMock(side_effect=generate)
    client.aio.models.generate_content = AsyncMock(side_effect=agenerate)
    client.models.generate_content_stream = MagicMock(
        side_effect=lambda **kwargs: _chunks()
    )
    client.aio.models.generate_content_stream = AsyncMock(
        side_effect=lambda **kwargs: _achunks()
    )

    def recorded_request() -> object:
        call = client.aio.models.generate_content.call_args
        return call.kwargs if call else None

    @contextlib.contextmanager
    def failure_mode():
        healthy = client.aio.models.generate_content
        client.aio.models.generate_content = AsyncMock(
            side_effect=genai_errors.APIError(
                503, {"error": {"message": "transport down", "status": "UNAVAILABLE"}}
            )
        )
        try:
            yield
        finally:
            client.aio.models.generate_content = healthy

    @contextlib.contextmanager
    def billed_failure_mode():
        # A blocked prompt: no candidate, and the prompt counted.
        blocked = genai_types.GenerateContentResponse(
            candidates=[],
            usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1000, candidates_token_count=50
            ),
        )
        healthy = client.aio.models.generate_content
        client.aio.models.generate_content = AsyncMock(return_value=blocked)
        try:
            yield Usage(prompt_tokens=1000, completion_tokens=50)
        finally:
            client.aio.models.generate_content = healthy

    return ChatModelConformanceCase(
        model=adapter,
        recorded_request=recorded_request,
        failure_mode=failure_mode,
        billed_failure_mode=billed_failure_mode,
        vision_sample=Message(
            role="user",
            content=(
                TextBlock("what is in this image?"),
                MediaBlock("image/png", b"\xff\xd8\xff\xe0conformance-frame"),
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


def test_gemini_adapter_conforms():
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


def test_gemini_system_message_reaches_the_payload():
    report = _report(_conforming_case())
    delivery = next(f for f in report.findings if f.check == "system_message_delivery")
    assert delivery.status is CheckStatus.PASSED, report.render()


def test_gemini_images_reach_the_payload():
    report = _report(_conforming_case())
    vision = next(f for f in report.findings if f.check == "vision_image_handling")
    assert vision.status is CheckStatus.PASSED, report.render()
