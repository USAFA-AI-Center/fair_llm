# <NOT_REVIEWED>
# test_adapter_timeouts.py

"""
Adapter-level wall-clock timeout tests.

Timeouts are off by default (None). When opted in, each adapter must
(a) forward the configured timeout to its native transport/SDK
mechanism - the layer that can actually cancel a hung call - and
(b) surface a stall as the typed DegradedResponse(TIMEOUT) near the
configured deadline, asserted on elapsed time.
"""

import asyncio
import contextlib
import queue
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.message import Message
from tests.modules.mal.lb_transport import patched_transport

# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def _openai_adapter(**init_kwargs):
    with (
        patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
        patch("fairlib.modules.mal.openai_adapter.OpenAI") as mock_sync_cls,
        patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI") as mock_async_cls,
    ):
        from fairlib.modules.mal.openai_adapter import OpenAIAdapter

        adapter = OpenAIAdapter(api_key="test-key", **init_kwargs)
        return adapter, mock_sync_cls, mock_async_cls


class TestOpenAITimeout:
    def test_timeout_forwarded_to_both_sdk_clients(self):
        adapter, sync_cls, async_cls = _openai_adapter(timeout=7)
        assert sync_cls.call_args.kwargs["timeout"] == 7.0
        assert async_cls.call_args.kwargs["timeout"] == 7.0
        assert adapter.timeout == 7.0

    def test_timeout_off_by_default(self):
        adapter, sync_cls, _ = _openai_adapter()
        assert adapter.timeout is None
        assert sync_cls.call_args.kwargs["timeout"] is None

    def test_explicit_timeout_is_forwarded(self):
        adapter, sync_cls, _ = _openai_adapter(timeout=120.0)
        assert adapter.timeout == 120.0
        assert sync_cls.call_args.kwargs["timeout"] == 120.0

    @pytest.mark.parametrize("bad", [0, -5, float("nan")])
    def test_invalid_timeout_rejected_at_construction(self, bad):
        with pytest.raises(ConfigurationError):
            _openai_adapter(timeout=bad)

    def test_hung_ainvoke_unblocks_at_deadline(self):
        adapter, _, _ = _openai_adapter(timeout=0.2)

        async def hang(**kwargs):
            await asyncio.sleep(5)

        adapter.async_client.chat.completions.create = hang

        start = time.monotonic()
        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        elapsed = time.monotonic() - start

        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.0, f"caller blocked {elapsed:.2f}s for a 0.2s deadline"


# ---------------------------------------------------------------------------
# Anthropic (skipped when the optional SDK is absent)
# ---------------------------------------------------------------------------


class TestAnthropicTimeout:
    @pytest.fixture(autouse=True)
    def _require_sdk(self):
        pytest.importorskip("anthropic", reason="anthropic SDK not installed")

    def _adapter(self, **init_kwargs):
        with (
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch("fairlib.modules.mal.anthropic_adapter.Anthropic") as mock_sync_cls,
            patch(
                "fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"
            ) as mock_async_cls,
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            adapter = AnthropicAdapter(api_key="test-key", **init_kwargs)
            return adapter, mock_sync_cls, mock_async_cls

    def test_timeout_forwarded_to_both_sdk_clients(self):
        adapter, sync_cls, async_cls = self._adapter(timeout=7)
        assert sync_cls.call_args.kwargs["timeout"] == 7.0
        assert async_cls.call_args.kwargs["timeout"] == 7.0
        assert adapter.timeout == 7.0

    def test_timeout_off_by_default(self):
        adapter, sync_cls, _ = self._adapter()
        assert adapter.timeout is None
        assert sync_cls.call_args.kwargs["timeout"] is None

    @pytest.mark.parametrize("bad", [0, -5])
    def test_invalid_timeout_rejected_at_construction(self, bad):
        with pytest.raises(ConfigurationError):
            self._adapter(timeout=bad)


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


class TestGeminiTimeout:
    @pytest.fixture(autouse=True)
    def _require_sdk(self):
        pytest.importorskip("google.genai", reason="google-genai SDK not installed")

    def _adapter(self, **init_kwargs):
        with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
            mock_genai.Client.return_value = MagicMock()
            from fairlib.modules.mal.gemini_adapter import GeminiAdapter

            adapter = GeminiAdapter(api_key="test-key", **init_kwargs)
            return adapter, mock_genai

    def test_timeout_forwarded_to_the_sdk_client_in_milliseconds(self):
        adapter, mock_genai = self._adapter(timeout=7)
        assert adapter.timeout == 7.0
        options = mock_genai.Client.call_args.kwargs["http_options"]
        assert options.timeout == 7000

    def test_timeout_off_by_default(self):
        adapter, mock_genai = self._adapter()
        assert adapter.timeout is None
        assert mock_genai.Client.call_args.kwargs["http_options"].timeout is None

    @pytest.mark.parametrize("bad", [0, -5])
    def test_invalid_timeout_rejected_at_construction(self, bad):
        with pytest.raises(ConfigurationError):
            self._adapter(timeout=bad)

    def test_stalled_async_call_surfaces_typed_timeout_near_deadline(self):
        adapter, _ = self._adapter(timeout=0.2)

        async def _hang(**kwargs):
            await asyncio.sleep(5)

        adapter.client.aio.models.generate_content = _hang
        start = time.monotonic()
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        elapsed = time.monotonic() - start
        assert info.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 2.0


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def _ollama_adapter(**init_kwargs):
    with (
        patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", True),
        patch("fairlib.modules.mal.local_llama_adapter.httpx") as mock_httpx,
    ):
        mock_client = MagicMock()
        # A request carrying a tool turn reads /api/show; the double answers
        # it with a reply that states no native tool-result support.
        show = MagicMock()
        show.raise_for_status = MagicMock()
        show.json.return_value = {"capabilities": ["completion"], "template": ""}
        mock_client.post = AsyncMock(return_value=show)
        mock_httpx.AsyncClient.return_value = mock_client
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(**init_kwargs)
        return adapter, mock_httpx, mock_client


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


class TestOllamaTimeout:
    def test_timeout_forwarded_to_httpx_client(self):
        adapter, mock_httpx, _ = _ollama_adapter(timeout=9)
        assert mock_httpx.AsyncClient.call_args.kwargs["timeout"] == 9.0
        assert adapter.timeout == 9.0

    def test_timeout_off_by_default(self):
        adapter, mock_httpx, _ = _ollama_adapter()
        assert adapter.timeout is None
        assert mock_httpx.AsyncClient.call_args.kwargs["timeout"] is None

    @pytest.mark.parametrize("bad", [0, -1])
    def test_invalid_timeout_rejected_at_construction(self, bad):
        with pytest.raises(ConfigurationError):
            _ollama_adapter(timeout=bad)

    def test_transport_read_timeout_maps_to_typed_timeout(self):
        # Regression for the two-timer race: when httpx's own timer wins,
        # the raw ReadTimeout must not escape the MAL typed contract.
        import httpx

        adapter, _, mock_client = _ollama_adapter()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("read timed out"))

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.retryable is True

    def test_astream_transport_read_timeout_maps_to_typed_timeout(self):
        # Mirror test_transport_read_timeout_maps_to_typed_timeout for astream().
        adapter, _, mock_client = _ollama_adapter()
        mock_client.stream = MagicMock(return_value=_TimeoutStreamCM())

        with pytest.raises(DegradedResponse) as ei:

            async def run():
                async for _ in adapter.astream([Message(role="user", content="hi")]):
                    pass

            asyncio.run(run())

        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.retryable is True

    def test_hung_ainvoke_unblocks_at_deadline(self):
        adapter, _, _ = _ollama_adapter(timeout=0.2)
        adapter.client = _HungTransport()

        start = time.monotonic()
        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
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
                async for chunk in adapter.astream(
                    [Message(role="user", content="hi")]
                ):
                    received.append(chunk.content)

            asyncio.run(run())
        elapsed = time.monotonic() - start

        assert received == ["first"], "chunks before the stall must be delivered"
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert elapsed < 1.5, f"stall took {elapsed:.2f}s to surface"


# ---------------------------------------------------------------------------
# Load balancer
# ---------------------------------------------------------------------------

LB_MODULE = "fairlib.modules.mal.load_balancer_adapter"


@contextlib.contextmanager
def _lb_adapter(**init_kwargs):
    with patched_transport() as transport:
        mock_validate = MagicMock()
        mock_validate.json.return_value = {"supported_models": ["m"]}
        transport.get.return_value = mock_validate

        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="m",
            preload_model=False,
            verbose=False,
            **init_kwargs,
        )
        yield adapter, transport


class TestLoadBalancerTimeout:
    def test_timeout_reaches_the_transport_as_the_remaining_budget(self):
        with _lb_adapter(timeout=11) as (adapter, transport):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            transport.post.return_value = resp

            adapter.invoke([Message(role="user", content="hi")])
            # The attempt gets what remains of the whole call's budget, and
            # the call itself runs under the same 11 s deadline.
            assert 0 < transport.post.call_args.kwargs["timeout"] <= 11.0
            assert adapter.timeout == 11.0

    def test_timeout_off_by_default(self):
        with _lb_adapter() as (adapter, _):
            assert adapter.timeout is None

    def test_invalid_timeout_rejected_at_construction(self):
        with pytest.raises(ConfigurationError):
            with _lb_adapter(timeout=0):
                pass


# ---------------------------------------------------------------------------
# HuggingFace
# ---------------------------------------------------------------------------


def _hf_adapter(**init_kwargs):
    with (
        patch("fairlib.modules.mal.huggingface_adapter.AutoTokenizer") as mock_tok_cls,
        patch(
            "fairlib.modules.mal.huggingface_adapter.AutoModelForCausalLM"
        ) as mock_model_cls,
        patch("fairlib.modules.mal.huggingface_adapter.pipeline") as mock_pipeline,
        patch("fairlib.modules.mal.huggingface_adapter.torch") as mock_torch,
        patch("fairlib.modules.mal.huggingface_adapter.TORCH_INSTALLED", True),
        patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_INSTALLED", True),
        patch("fairlib.modules.mal.huggingface_adapter.BitsAndBytesConfig"),
    ):
        mock_torch.float16 = "float16"

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted_prompt>"
        mock_tok_cls.from_pretrained.return_value = mock_tokenizer

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model_cls.from_pretrained.return_value = mock_model

        mock_gen = MagicMock()
        mock_gen.return_value = [{"generated_text": "Hello from the model"}]
        mock_pipeline.return_value = mock_gen

        defaults = {"verbose": False}
        defaults.update(init_kwargs)

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

        adapter = HuggingFaceAdapter(**defaults)

        return adapter, {
            "generator": mock_gen,
            "tokenizer": mock_tokenizer,
            "model": mock_model,
        }


class TestHuggingFaceTimeout:
    def test_invoke_v4_generation_args_include_max_time(self):
        adapter, mocks = _hf_adapter(timeout=3)
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", False):
            adapter.invoke([Message(role="user", content="hi")])
        assert mocks["generator"].call_args.kwargs["max_time"] == 3.0

    def test_invoke_v5_generation_config_includes_max_time(self):
        adapter, mocks = _hf_adapter(timeout=3)
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", True):
            adapter.invoke([Message(role="user", content="hi")])
        gen_config = mocks["generator"].call_args.kwargs["generation_config"]
        assert gen_config.max_time == 3.0

    def test_stream_streamer_and_generate_get_deadlines(self):
        adapter, mocks = _hf_adapter(timeout=3, stream=True)
        mock_streamer = MagicMock()
        mock_streamer.__iter__ = MagicMock(return_value=iter(["chunk"]))

        with (
            patch(
                "fairlib.modules.mal.huggingface_adapter.TextIteratorStreamer",
                return_value=mock_streamer,
            ) as mock_streamer_cls,
            patch("fairlib.modules.mal.huggingface_adapter.Thread") as mock_thread,
        ):
            chunks = list(adapter.stream([Message(role="user", content="hi")]))

        # The text chunks, then one closing chunk carrying the usage.
        assert [c.content for c in chunks] == ["chunk", ""]
        assert mock_streamer_cls.call_args.kwargs["timeout"] == 3.0
        assert mock_thread.call_args.kwargs["kwargs"]["max_time"] == 3.0

    def test_stream_stall_raises_typed_timeout(self):
        adapter, _ = _hf_adapter(timeout=0.2, stream=True)
        mock_streamer = MagicMock()
        mock_streamer.__iter__ = MagicMock(side_effect=queue.Empty)

        with (
            patch(
                "fairlib.modules.mal.huggingface_adapter.TextIteratorStreamer",
                return_value=mock_streamer,
            ),
            patch("fairlib.modules.mal.huggingface_adapter.Thread"),
        ):
            with pytest.raises(DegradedResponse) as ei:
                list(adapter.stream([Message(role="user", content="hi")]))

        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.provider == "huggingface"

    def test_astream_stall_raises_typed_timeout(self):
        # Mirror test_stream_stall_raises_typed_timeout for the v5 astream path.
        adapter, _ = _hf_adapter(timeout=0.2, stream=True)

        class _StallingAsyncStreamer:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise queue.Empty

        with (
            patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", True),
            patch(
                "transformers.AsyncTextIteratorStreamer",
                return_value=_StallingAsyncStreamer(),
            ),
            patch("fairlib.modules.mal.huggingface_adapter.Thread"),
        ):
            with pytest.raises(DegradedResponse) as ei:

                async def run():
                    async for chunk in adapter.astream(
                        [Message(role="user", content="hi")]
                    ):
                        return chunk

                asyncio.run(run())

        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert ei.value.provider == "huggingface"

    def test_astream_v5_streamer_and_generate_get_deadlines(self):
        # The v5 async-streaming path must honor the same wall-clock
        # contract as the sync path.
        adapter, _ = _hf_adapter(timeout=3, stream=True)
        captured = {}

        class _FakeAsyncStreamer:
            def __init__(self, tokenizer, skip_prompt=False, timeout=None, **kwargs):
                captured["timeout"] = timeout

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        with (
            patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", True),
            patch("transformers.AsyncTextIteratorStreamer", _FakeAsyncStreamer),
            patch("fairlib.modules.mal.huggingface_adapter.Thread") as mock_thread,
        ):

            async def run():
                return [
                    c
                    async for c in adapter.astream([Message(role="user", content="hi")])
                ]

            chunks = asyncio.run(run())

        # No text arrived; the one chunk is the closing usage record.
        assert [c.content for c in chunks] == [""]
        assert chunks[0].usage is not None
        assert captured["timeout"] == 3.0
        assert mock_thread.call_args.kwargs["kwargs"]["max_time"] == 3.0

    def test_timeout_off_by_default_and_no_max_time_injected(self):
        adapter, mocks = _hf_adapter()
        assert adapter.timeout is None
        with patch("fairlib.modules.mal.huggingface_adapter.TRANSFORMERS_V5", False):
            adapter.invoke([Message(role="user", content="hi")])
        assert "max_time" not in mocks["generator"].call_args.kwargs

    def test_invalid_timeout_rejected_at_construction(self):
        with pytest.raises(ConfigurationError):
            _hf_adapter(timeout=-1)
