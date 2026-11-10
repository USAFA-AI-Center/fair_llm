# <NOT_REVIEWED>
# tests/modules/mal/conformance/test_anthropic_conformance.py

"""The AnthropicAdapter through the model adapter suite, on a fake SDK client."""

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncIterator, List, Optional

import pytest

anthropic = pytest.importorskip("anthropic", reason="anthropic SDK not installed")
import httpx

from fairlib.conformance import check_conformance
from fairlib.conformance.model_adapters import ModelAdapterCase, ModelScenario
from fairlib.core.errors import DegradedResponse
from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter
from tests.modules.mal.adapter_access import use_client

_KEY = "conformance-key"
_REQUEST = httpx.Request("POST", "https://api.anthropic.invalid/v1/messages")


def _status_error(kind: Any, status: int, text: str) -> Exception:
    return kind(text, response=httpx.Response(status, request=_REQUEST), body=None)


def _message(
    blocks: List[Any], stop: Optional[str], output_tokens: int = 2
) -> SimpleNamespace:
    return SimpleNamespace(
        content=blocks,
        usage=SimpleNamespace(input_tokens=9, output_tokens=output_tokens),
        stop_reason=stop,
        model="claude-conformance",
    )


def _text_message(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return _message([SimpleNamespace(type="text", text=text)], stop)


class _FakeStream:
    """The async context manager messages.stream returns, on a script of texts."""

    def __init__(self, texts: List[Any], final: SimpleNamespace) -> None:
        self._texts = texts
        self._final = final
        self.current_message_snapshot = _message([], None, 0)

    async def __aenter__(self) -> "_FakeStream":
        return self

    async def __aexit__(self, *exc_info: Any) -> bool:
        return False

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def texts() -> AsyncIterator[str]:
            for count, text in enumerate(self._texts, start=1):
                await asyncio.sleep(0)
                if isinstance(text, Exception):
                    raise text
                self.current_message_snapshot = _message([], None, count)
                yield text

        return texts()

    async def get_final_message(self) -> SimpleNamespace:
        return self._final


def _reply_text(arguments: dict) -> str:
    """A reply that names the last turn, so a reply crossing to another call shows."""
    return f"ready: {arguments['messages'][-1]['content']}"


def _client(scenario: ModelScenario) -> SimpleNamespace:
    hung: List[bool] = []

    async def create(**arguments: Any) -> Any:
        await asyncio.sleep(0)
        if scenario is ModelScenario.HANGS and not hung:
            hung.append(True)
            await asyncio.Event().wait()
        if scenario is ModelScenario.TRANSIENT_FAILURE:
            raise anthropic.APIConnectionError(request=_REQUEST)
        if scenario is ModelScenario.AUTH_FAILURE:
            raise _status_error(anthropic.AuthenticationError, 401, "invalid x-api-key")
        if scenario is ModelScenario.CONTEXT_OVERFLOW:
            raise _status_error(
                anthropic.BadRequestError,
                400,
                "prompt is too long: 200100 tokens > 200000 maximum",
            )
        if scenario is ModelScenario.BILLED_REFUSAL:
            return _message([], "refusal")
        if scenario is ModelScenario.CUT_OFF:
            return _text_message("cut", stop="max_tokens")
        return _text_message(_reply_text(arguments))

    def stream(**arguments: Any) -> _FakeStream:
        text = _reply_text(arguments)
        if scenario is ModelScenario.BILLED_STREAM_FAILURE:
            return _FakeStream(
                [text, anthropic.APIConnectionError(request=_REQUEST)],
                _text_message(text),
            )
        return _FakeStream([text[:3], text[3:]], _text_message(text))

    return SimpleNamespace(messages=SimpleNamespace(create=create, stream=stream))


def _make(scenario: ModelScenario) -> AnthropicAdapter:
    adapter = AnthropicAdapter(api_key=_KEY, model_name="claude-conformance")
    client = _client(scenario)
    use_client(adapter, client)
    return adapter


def test_anthropic_adapter_conforms() -> None:
    report = asyncio.run(
        asyncio.wait_for(
            check_conformance(ModelAdapterCase(make=_make, credential=_KEY)), 60
        )
    )
    assert report.ok, report.render()
    assert report.subject == "AnthropicAdapter", report.render()


def test_an_overflow_worded_on_a_plain_400_says_to_compress() -> None:
    adapter = _make(ModelScenario.CONTEXT_OVERFLOW)

    async def call() -> None:
        async for _ in adapter.generate({"request": {}, "stream": False}):
            pass

    async def run() -> None:
        with pytest.raises(DegradedResponse) as caught:
            await call()
        assert caught.value.kind is DegradedResponse.Kind.CONTEXT_LENGTH
        assert caught.value.should_compress is True
        assert caught.value.status_code == 400
        assert caught.value.provider == "anthropic"

    asyncio.run(asyncio.wait_for(run(), 5))
