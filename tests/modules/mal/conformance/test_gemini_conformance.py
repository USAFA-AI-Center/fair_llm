# <NOT_REVIEWED>
# tests/modules/mal/conformance/test_gemini_conformance.py

"""The GeminiAdapter through the model adapter suite, on a fake SDK client."""

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncIterator, List, Optional

import pytest

pytest.importorskip("google.genai", reason="google-genai SDK not installed")
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from fairlib.conformance import check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.core.errors import DegradedResponse
from fairlib.modules.mal.gemini_adapter import GeminiAdapter
from tests.modules.mal.adapter_access import use_client

_KEY = "conformance-key"
_MEDIA_SAMPLES = {
    "image/gif": b"GIF89a-conformance",
    "image/heic": b"\x00\x00\x00\x18ftypheic-conformance",
    "image/heif": b"\x00\x00\x00\x18ftypmif1-conformance",
    "image/jpeg": b"\xff\xd8\xff-conformance",
    "image/webp": b"RIFF\x00\x00\x00\x00WEBP-conformance",
}


def _api_error(kind: Any, code: int, status: str, text: str) -> Exception:
    return kind(code, {"error": {"code": code, "status": status, "message": text}})


def _bad_key() -> Exception:
    """The API answers a key it does not know with a plain 400, not a 401."""
    return _api_error(
        genai_errors.ClientError,
        400,
        "INVALID_ARGUMENT",
        "API key not valid. Please pass a valid API key.",
    )


def _overflow() -> Exception:
    return _api_error(
        genai_errors.ClientError,
        400,
        "INVALID_ARGUMENT",
        "The input token count (1048577) exceeds the maximum number of tokens "
        "allowed (1048576).",
    )


def _unavailable() -> Exception:
    return _api_error(
        genai_errors.ServerError, 503, "UNAVAILABLE", "The model is overloaded."
    )


def _response(
    text: Optional[str],
    finish: Optional[genai_types.FinishReason],
    prompt: Optional[int] = 9,
    candidates: Optional[int] = 2,
) -> genai_types.GenerateContentResponse:
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=text)]
                    if text is not None
                    else None,
                ),
                finish_reason=finish,
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=candidates
        ),
        model_version="gemini-conformance",
    )


def _reply_text(arguments: dict) -> str:
    """A reply that names the last turn, so a reply crossing to another call shows."""
    return f"ready: {arguments['contents'][-1]['parts'][0]['text']}"


def _client(scenario: ModelScenario) -> SimpleNamespace:
    hung: List[bool] = []

    async def generate_content(**arguments: Any) -> Any:
        await asyncio.sleep(0)
        if scenario is ModelScenario.HANGS and not hung:
            hung.append(True)
            await asyncio.Event().wait()
        if scenario is ModelScenario.TRANSIENT_FAILURE:
            raise _unavailable()
        if scenario is ModelScenario.AUTH_FAILURE:
            raise _bad_key()
        if scenario is ModelScenario.CONTEXT_OVERFLOW:
            raise _overflow()
        if scenario is ModelScenario.BILLED_REFUSAL:
            # A blocked prompt: no candidate, and the prompt is counted.
            return genai_types.GenerateContentResponse(
                usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=9
                )
            )
        if scenario is ModelScenario.CUT_OFF:
            return _response("cut", genai_types.FinishReason.MAX_TOKENS)
        return _response(_reply_text(arguments), genai_types.FinishReason.STOP)

    async def generate_content_stream(**arguments: Any) -> AsyncIterator[Any]:
        text = _reply_text(arguments)

        async def chunks() -> AsyncIterator[Any]:
            await asyncio.sleep(0)
            yield _response(text[:3], None, candidates=1)
            if scenario is ModelScenario.BILLED_STREAM_FAILURE:
                raise _unavailable()
            await asyncio.sleep(0)
            yield _response(text[3:], genai_types.FinishReason.STOP)

        return chunks()

    return SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=generate_content,
                generate_content_stream=generate_content_stream,
            )
        )
    )


def _make(scenario: ModelScenario) -> GeminiAdapter:
    adapter = GeminiAdapter(api_key=_KEY, model_name="gemini-conformance")
    client = _client(scenario)
    use_client(adapter, client)
    return adapter


def test_gemini_adapter_conforms() -> None:
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(
                ModelAdapterCase(
                    make=_make, credential=_KEY, media_samples=_MEDIA_SAMPLES
                )
            ),
            60,
        )
    )
    assert report.ok, report.render()
    assert report.subject == "GeminiAdapter", report.render()


@pytest.mark.parametrize(
    "scenario, kind",
    [
        (ModelScenario.AUTH_FAILURE, DegradedResponse.Kind.AUTH),
        (ModelScenario.CONTEXT_OVERFLOW, DegradedResponse.Kind.CONTEXT_LENGTH),
    ],
)
def test_a_failure_worded_on_a_plain_400_takes_its_kind(
    scenario: ModelScenario, kind: DegradedResponse.Kind
) -> None:
    adapter = _make(scenario)
    request = {"contents": [{"parts": [{"text": "hi"}]}]}

    async def run() -> DegradedResponse:
        with pytest.raises(DegradedResponse) as caught:
            async for _ in adapter.generate({"request": request, "stream": False}):
                pass
        return caught.value

    failure = asyncio.run(asyncio.wait_for(run(), 5))
    assert failure.kind is kind
    assert failure.status_code == 400
    assert failure.provider == "gemini"
