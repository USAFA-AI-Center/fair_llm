# <NOT_REVIEWED>
# tests/modules/mal/test_adapter_timeouts.py

"""What each adapter leaves to the ChatModel that drives it.

An adapter's client sets a call no deadline and never resends it, since a client
default of its own would bound or resend a call unseen. ChatModel(adapter, timeout=x)
holds the deadline, so a stalled transport surfaces as the typed
DegradedResponse(TIMEOUT) near it, asserted on elapsed time.
"""

import asyncio
import time
from typing import Any, Iterator, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message
from tests.modules.mal.adapter_access import adapter_of, use_client
from tests.modules.mal.http_stub import Stub, running_stub
from tests.modules.mal.lb_transport import json_response, patched_transport
from tests.modules.mal.test_adapter_event_loops import (
    _anthropic,
    _gemini,
    _load_balancer,
    _ollama,
    _openai,
    _streamed,
    _whole,
)
from tests.modules.mal.test_ollama_adapter import _ShowAnswered


@pytest.fixture(
    params=[_openai, _anthropic, _gemini, _ollama, _load_balancer],
    ids=["openai", "anthropic", "gemini", "ollama", "load-balancer"],
)
def on_a_real_client(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Tuple[ChatModel, Stub]]:
    """A ChatModel over a real client aimed at a local server, and that server."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with running_stub() as stub:
        yield ChatModel(request.param(stub, monkeypatch)), stub


@pytest.mark.parametrize("read", [_whole, _streamed], ids=["whole", "streamed"])
def test_a_refused_call_is_one_request(
    on_a_real_client: Tuple[ChatModel, Stub], read: Any
) -> None:
    """A client's own resend would go unseen, so its 429 comes straight back."""
    model, stub = on_a_real_client
    stub.refuse_with = 429
    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(read(model))
    assert caught.value.kind is DegradedResponse.Kind.RATE_LIMIT
    assert len(stub.bodies()) == 1


@pytest.mark.parametrize("read", [_whole, _streamed], ids=["whole", "streamed"])
def test_a_dropped_call_is_one_request(
    on_a_real_client: Tuple[ChatModel, Stub], read: Any
) -> None:
    """The same for a connection closed with nothing answered, which a client resends too."""
    model, stub = on_a_real_client
    stub.drop_calls = True
    with pytest.raises(DegradedResponse):
        asyncio.run(read(model))
    assert len(stub.bodies()) == 1


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def _openai_adapter(**init_kwargs):
    with (
        patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
        patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI") as mock_async_cls,
    ):
        from fairlib.modules.mal.openai_adapter import OpenAIAdapter

        adapter = OpenAIAdapter(api_key="test-key", **init_kwargs)
        return adapter, mock_async_cls


class TestOpenAIClient:
    def test_the_client_sets_no_deadline_and_does_not_resend(self):
        _, async_cls = _openai_adapter()
        assert async_cls.call_args.kwargs["timeout"] is None
        assert async_cls.call_args.kwargs["max_retries"] == 0

    def test_hung_ainvoke_unblocks_at_deadline(self):
        adapter, async_cls = _openai_adapter()

        async def hang(**kwargs):
            await asyncio.sleep(5)

        async_cls.return_value.chat.completions.create = hang

        start = time.monotonic()
        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(
                asyncio.wait_for(
                    ChatModel(adapter, timeout=0.2).ainvoke([Message.user("hi")]), 5
                )
            )
        elapsed = time.monotonic() - start

        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.0, f"caller blocked {elapsed:.2f}s for a 0.2s deadline"


# ---------------------------------------------------------------------------
# Anthropic (skipped when the optional SDK is absent)
# ---------------------------------------------------------------------------


class TestAnthropicClient:
    @pytest.fixture(autouse=True)
    def _require_sdk(self):
        pytest.importorskip("anthropic", reason="anthropic SDK not installed")

    def _adapter(self, **init_kwargs):
        with (
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch(
                "fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"
            ) as mock_async_cls,
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            adapter = AnthropicAdapter(api_key="test-key", **init_kwargs)
            return adapter, mock_async_cls

    def test_the_client_sets_no_deadline_and_does_not_resend(self):
        _, async_cls = self._adapter()
        assert async_cls.call_args.kwargs["timeout"] is None
        assert async_cls.call_args.kwargs["max_retries"] == 0


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


class TestGeminiClient:
    @pytest.fixture(autouse=True)
    def _require_sdk(self):
        pytest.importorskip("google.genai", reason="google-genai SDK not installed")

    def _adapter(self, **init_kwargs):
        with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            from fairlib.modules.mal.gemini_adapter import GeminiAdapter

            adapter = GeminiAdapter(api_key="test-key", **init_kwargs)
            return adapter, mock_genai

    def test_the_client_sets_no_deadline_and_does_not_resend(self):
        _, mock_genai = self._adapter()
        options = mock_genai.Client.call_args.kwargs["http_options"]
        assert options.timeout is None
        assert options.retry_options is None
        # An httpx client of its own keeps the SDK off its aiohttp path, which resends
        # once after a connection failure whatever the options say.
        assert options.httpx_async_client is not None

    def test_stalled_async_call_surfaces_typed_timeout_near_deadline(self):
        adapter, genai_mock = self._adapter()

        async def _hang(**kwargs):
            await asyncio.sleep(5)

        genai_mock.Client.return_value.aio.models.generate_content = _hang
        start = time.monotonic()
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(
                asyncio.wait_for(
                    ChatModel(adapter, timeout=0.2).ainvoke([Message.user("hi")]), 5
                )
            )
        elapsed = time.monotonic() - start
        assert info.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 2.0


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def _ollama_adapter(*, timeout=None):
    """A ChatModel over Ollama whose chat calls reach a double, after a /api/show."""
    with patch("fairlib.modules.mal.client_per_loop.httpx") as mock_httpx:
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter()
    mock_client = MagicMock()
    use_client(adapter, _ShowAnswered(mock_client))
    return ChatModel(adapter, timeout=timeout), mock_httpx, mock_client


class _HungTransport:
    async def post(self, *args, **kwargs):
        await asyncio.sleep(5)


class _StallingStreamResponse:
    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        yield '{"message": {"content": "first"}}'
        await asyncio.sleep(5)
        yield '{"message": {"content": "never"}}'


class _StallingStreamCM:
    async def __aenter__(self):
        return _StallingStreamResponse()

    async def __aexit__(self, *args):
        return False


class _TimeoutStreamCM:
    async def __aenter__(self):
        import httpx

        raise httpx.ReadTimeout("read timed out")

    async def __aexit__(self, *args):
        return False


class TestOllamaClient:
    def test_the_client_sets_no_deadline(self):
        _, mock_httpx, _ = _ollama_adapter()
        assert mock_httpx.AsyncClient.call_args.kwargs["timeout"] is None

    def test_transport_read_timeout_maps_to_typed_timeout(self):
        # A raw ReadTimeout does not escape the MAL's typed contract.
        import httpx

        adapter, _, mock_client = _ollama_adapter()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("read timed out"))

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.retryable is True

    def test_astream_transport_read_timeout_maps_to_typed_timeout(self):
        # Mirror test_transport_read_timeout_maps_to_typed_timeout for astream().
        adapter, _, mock_client = _ollama_adapter()
        mock_client.stream = MagicMock(return_value=_TimeoutStreamCM())

        with pytest.raises(DegradedResponse) as ei:

            async def run():
                async for _ in adapter.astream([Message.user("hi")]):
                    pass

            asyncio.run(run())

        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.retryable is True

    def test_hung_ainvoke_unblocks_at_deadline(self):
        adapter, _, _ = _ollama_adapter(timeout=0.2)
        use_client(adapter_of(adapter), _ShowAnswered(_HungTransport()))

        start = time.monotonic()
        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        elapsed = time.monotonic() - start

        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.0, f"caller blocked {elapsed:.2f}s for a 0.2s deadline"

    def test_stalled_astream_trips_per_chunk_deadline_after_partial_output(self):
        adapter, _, mock_client = _ollama_adapter(timeout=0.2)
        mock_client.stream = MagicMock(return_value=_StallingStreamCM())

        received = []
        start = time.monotonic()
        with pytest.raises(DegradedResponse) as ei:

            async def run():
                async for chunk in adapter.astream([Message.user("hi")]):
                    received.append(chunk.text)

            asyncio.run(run())
        elapsed = time.monotonic() - start

        assert received == ["first"], "chunks before the stall must be delivered"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.5, f"stall took {elapsed:.2f}s to surface"


# ---------------------------------------------------------------------------
# Load balancer
# ---------------------------------------------------------------------------


class TestLoadBalancerClient:
    def test_the_client_and_its_request_set_no_deadline(self):
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with patched_transport() as transport:
            transport.get.return_value = json_response({"supported_models": ["m"]})
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            transport.post.return_value = resp

            asyncio.run(
                ChatModel(LoadBalancerAdapter("10.0.0.1", "m")).ainvoke(
                    [Message.user("hi")]
                )
            )
            assert "timeout" not in transport.post.call_args.kwargs
