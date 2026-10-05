"""Every adapter emits exactly one ModelInvocationEvent per one-shot call and surfaces usage.

The delegating entry points (a sync wrapper around ainvoke, an async wrapper
around invoke, a stream that replays invoke) still count as one provider
call, so they emit one event, not two.
"""

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
from fairlib.core.message import DoneReason, Message

_MESSAGES = [Message(role="user", content="hello")]


def _bus():
    bus = AgentEventBus()
    seen = []
    bus.subscribe(ModelInvocationEvent, seen.append)
    return bus, seen


# OpenAI


def _openai_adapter():
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter

    with (
        patch("fairlib.modules.mal.openai_adapter.OpenAI"),
        patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI"),
    ):
        adapter = OpenAIAdapter(api_key="k", model_name="gpt-test")
    message = MagicMock()
    message.content = "ready."
    message.tool_calls = None
    choice = MagicMock(message=message)
    choice.finish_reason = "length"
    response = MagicMock()
    response.choices = [choice]
    response.usage = MagicMock(prompt_tokens=5, completion_tokens=2)
    response.model = "gpt-test"
    adapter.sync_client = MagicMock()
    adapter.sync_client.chat.completions.create = MagicMock(return_value=response)
    adapter.async_client = MagicMock()
    adapter.async_client.chat.completions.create = AsyncMock(return_value=response)
    return adapter


class TestOpenAI:
    def test_invoke_surfaces_usage_and_emits_one_event(self):
        adapter = _openai_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = adapter.invoke(_MESSAGES)
        assert reply.usage.prompt_tokens == 5
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert len(seen) == 1
        assert seen[0].usage == reply.usage
        assert seen[0].provider == "openai"
        assert seen[0].model_name == "gpt-test"

    def test_ainvoke_emits_one_event(self):
        adapter = _openai_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = asyncio.run(adapter.ainvoke(_MESSAGES))
        assert reply.usage.completion_tokens == 2
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.COMPLETED

    def test_a_transport_failure_emits_one_failed_event(self):
        adapter = _openai_adapter()
        adapter.sync_client.chat.completions.create = MagicMock(
            side_effect=ConnectionError("down")
        )
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        with pytest.raises(DegradedResponse):
            adapter.invoke(_MESSAGES)
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].error_type == "DegradedResponse"


# Anthropic


def _anthropic_adapter():
    from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

    adapter = AnthropicAdapter(api_key="k", model_name="claude-test")
    response = MagicMock()
    block = MagicMock(type="text", text="ready.")
    response.content = [block]
    response.usage = MagicMock(input_tokens=7, output_tokens=3)
    response.stop_reason = "max_tokens"
    response.model = "claude-test"
    adapter.async_client = MagicMock()
    adapter.async_client.messages.create = AsyncMock(return_value=response)
    adapter.sync_client = MagicMock()
    adapter.sync_client.messages.create = MagicMock(return_value=response)
    return adapter


class TestAnthropic:
    def test_ainvoke_surfaces_usage_and_emits_one_event(self):
        adapter = _anthropic_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = asyncio.run(adapter.ainvoke(_MESSAGES))
        assert reply.usage.prompt_tokens == 7
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.raw_done_reason == "max_tokens"
        assert len(seen) == 1
        assert seen[0].provider == "anthropic"

    def test_invoke_on_the_sync_client_emits_one_event(self):
        adapter = _anthropic_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = adapter.invoke(_MESSAGES)
        assert reply.usage.completion_tokens == 3
        assert len(seen) == 1


# Gemini


def _gemini_adapter():
    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    from google.genai import types as genai_types

    from fairlib.modules.mal.gemini_adapter import GeminiAdapter

    with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        adapter = GeminiAdapter(api_key="k", model_name="gemini-test")
    response = genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model", parts=[genai_types.Part.from_text(text="ready.")]
                ),
                finish_reason=genai_types.FinishReason.MAX_TOKENS,
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=7, candidates_token_count=3
        ),
        model_version="gemini-test",
    )
    adapter.client.models.generate_content = MagicMock(return_value=response)
    adapter.client.aio.models.generate_content = AsyncMock(return_value=response)
    return adapter


class TestGemini:
    def test_ainvoke_surfaces_usage_and_emits_one_event(self):
        adapter = _gemini_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = asyncio.run(adapter.ainvoke(_MESSAGES))
        assert reply.usage.prompt_tokens == 7
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.raw_done_reason == "MAX_TOKENS"
        assert len(seen) == 1
        assert seen[0].provider == "gemini"
        assert seen[0].usage == reply.usage

    def test_invoke_is_its_own_provider_call_and_emits_one_event(self):
        adapter = _gemini_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = adapter.invoke(_MESSAGES)
        assert reply.usage.completion_tokens == 3
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.COMPLETED

    def test_a_failed_call_emits_one_failed_event(self):
        from google.genai import errors as genai_errors

        adapter = _gemini_adapter()
        adapter.client.models.generate_content = MagicMock(
            side_effect=genai_errors.APIError(
                503, {"error": {"message": "down", "status": "UNAVAILABLE"}}
            )
        )
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        with pytest.raises(DegradedResponse):
            adapter.invoke(_MESSAGES)
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].error_type == "DegradedResponse"


# HuggingFace

_HF = "fairlib.modules.mal.huggingface_adapter"


@contextlib.contextmanager
def _hf_adapter(max_new_tokens=None):
    with contextlib.ExitStack() as stack:
        mock_tok_cls = stack.enter_context(patch(f"{_HF}.AutoTokenizer"))
        stack.enter_context(patch(f"{_HF}.AutoModelForCausalLM"))
        mock_pipeline = stack.enter_context(patch(f"{_HF}.pipeline"))
        mock_torch = stack.enter_context(patch(f"{_HF}.torch"))
        stack.enter_context(patch(f"{_HF}.TORCH_INSTALLED", True))
        stack.enter_context(patch(f"{_HF}.TRANSFORMERS_INSTALLED", True))
        stack.enter_context(patch(f"{_HF}.BitsAndBytesConfig"))
        stack.enter_context(patch(f"{_HF}.TRANSFORMERS_V5", False))
        mock_torch.float16 = "float16"
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "one two three"
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.split())
        mock_tok_cls.from_pretrained.return_value = tokenizer
        generator = MagicMock()

        def generate(prompt, **kwargs):
            # The prompt is three ids; two are generated, one criteria
            # call after each, as transformers' generate makes them.
            for length in (4, 5):
                for criterion in kwargs.get("stopping_criteria") or ():
                    criterion(SimpleNamespace(shape=(1, length)), None)
            return [{"generated_text": "four five"}]

        generator.side_effect = generate
        mock_pipeline.return_value = generator

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

        kwargs = {"model_name": "local-test"}
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        yield HuggingFaceAdapter(**kwargs)


class TestHuggingFace:
    def test_invoke_measures_usage_with_the_tokenizer(self):
        with _hf_adapter() as adapter:
            bus, seen = _bus()
            adapter.bind_event_bus(bus)
            reply = adapter.invoke(_MESSAGES)
        assert reply.usage.prompt_tokens == 3
        assert reply.usage.completion_tokens == 2
        assert reply.usage.done_reason is DoneReason.STOP
        assert reply.usage.model == "local-test"
        assert len(seen) == 1
        assert seen[0].provider == "huggingface"

    def test_a_completion_that_fills_the_budget_is_length(self):
        with _hf_adapter(max_new_tokens=2) as adapter:
            reply = adapter.invoke(_MESSAGES)
        assert reply.usage.done_reason is DoneReason.LENGTH

    def test_the_async_wrapper_emits_one_event_not_two(self):
        with _hf_adapter() as adapter:
            bus, seen = _bus()
            adapter.bind_event_bus(bus)
            reply = asyncio.run(adapter.ainvoke(_MESSAGES))
        assert reply.usage.prompt_tokens == 3
        assert len(seen) == 1


# Load balancer

_LB = "fairlib.modules.mal.load_balancer_adapter"


def _json_response(payload):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = payload
    response.raise_for_status = MagicMock()
    return response


@contextlib.contextmanager
def _lb_adapter():
    import requests as _real_requests

    with patch(f"{_LB}.requests") as mock_requests:
        mock_requests.exceptions = _real_requests.exceptions
        mock_requests.get.return_value = _json_response(
            {"supported_models": ["lb-model"]}
        )
        mock_requests.post.return_value = _json_response(
            {
                "model": "lb-model",
                "choices": [
                    {"message": {"content": "ready."}, "finish_reason": "length"}
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            }
        )
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        yield LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="lb-model",
            preload_model=False,
            verbose=False,
            timeout=5,
        )


class TestLoadBalancer:
    def test_invoke_surfaces_usage_and_emits_one_event(self):
        with _lb_adapter() as adapter:
            bus, seen = _bus()
            adapter.bind_event_bus(bus)
            reply = adapter.invoke(_MESSAGES)
        assert reply.usage.prompt_tokens == 4
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert len(seen) == 1
        assert seen[0].provider == "load_balancer"

    def test_the_async_wrapper_and_the_streams_emit_one_event_each(self):
        with _lb_adapter() as adapter:
            bus, seen = _bus()
            adapter.bind_event_bus(bus)
            asyncio.run(adapter.ainvoke(_MESSAGES))
            assert len(seen) == 1
            chunks = list(adapter.stream(_MESSAGES))
            assert len(seen) == 2
            assert chunks[-1].usage.completion_tokens == 1


# Ollama


def _ollama_adapter(lines=None, body=None):
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with (
        patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", True),
        patch("fairlib.modules.mal.local_llama_adapter.httpx") as mock_httpx,
    ):
        client = MagicMock()
        mock_httpx.AsyncClient.return_value = client
        adapter = OllamaAdapter(model_name="llama-test")
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = body or {
        "model": "llama-test",
        "message": {"role": "assistant", "content": "ready."},
        "prompt_eval_count": 9,
        "eval_count": 1,
        "total_duration": 2_000_000,
        "done_reason": "stop",
    }
    client.post = AsyncMock(return_value=response)

    class _Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for line in lines or []:
                yield json.dumps(line)

    client.stream = MagicMock(side_effect=lambda *a, **k: _Stream())
    return adapter


class TestOllama:
    def test_ainvoke_emits_one_event_with_the_usage(self):
        adapter = _ollama_adapter()
        bus, seen = _bus()
        adapter.bind_event_bus(bus)
        reply = asyncio.run(adapter.ainvoke(_MESSAGES))
        assert reply.usage.prompt_tokens == 9
        assert len(seen) == 1
        assert seen[0].usage == reply.usage
        assert seen[0].provider == "ollama"

    def test_the_final_stream_chunk_carries_the_usage(self):
        adapter = _ollama_adapter(
            lines=[
                {"message": {"content": "rea"}},
                {"message": {"content": "dy."}},
                {
                    "message": {"content": ""},
                    "done": True,
                    "done_reason": "length",
                    "prompt_eval_count": 9,
                    "eval_count": 4,
                    "total_duration": 5_000_000,
                },
            ]
        )

        async def _collect():
            return [chunk async for chunk in adapter.astream(_MESSAGES)]

        chunks = asyncio.run(_collect())
        assert [c.content for c in chunks] == ["rea", "dy.", ""]
        assert chunks[0].usage is None
        assert chunks[-1].usage.done_reason is DoneReason.LENGTH
        assert chunks[-1].usage.total_duration_ms == 5.0

    def test_a_stream_without_a_terminal_frame_carries_no_usage(self):
        adapter = _ollama_adapter(lines=[{"message": {"content": "ready."}}])

        async def _collect():
            return [chunk async for chunk in adapter.astream(_MESSAGES)]

        chunks = asyncio.run(_collect())
        assert len(chunks) == 1
        assert chunks[0].usage is None

    def test_streams_emit_no_invocation_event(self):
        adapter = _ollama_adapter(lines=[{"message": {"content": "ready."}}])
        bus, seen = _bus()
        adapter.bind_event_bus(bus)

        async def _collect():
            return [chunk async for chunk in adapter.astream(_MESSAGES)]

        asyncio.run(_collect())
        assert seen == []


# The day ledger on the async paths


def _ledger_budget(ledger):
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        day_usd_ceiling=1000.0,
        rates=CostRates(usd_per_prompt_token=0.001),
        day_ledger_path=ledger,
    )


@pytest.mark.parametrize(
    "factory",
    [_openai_adapter, _anthropic_adapter, _gemini_adapter, _ollama_adapter],
    ids=["openai", "anthropic", "gemini", "ollama"],
)
def test_ainvoke_charges_the_day_ledger_off_the_event_loop(
    factory, tmp_path, monkeypatch
):
    import fairlib.core.budget as budget_module

    on_loop = []
    real = budget_module.write_text_atomic

    def recording(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(*args, **kwargs)

    monkeypatch.setattr(budget_module, "write_text_atomic", recording)
    adapter = factory()
    budget = _ledger_budget(tmp_path / "day.json")
    adapter.bind_cost_budget(budget)

    asyncio.run(adapter.ainvoke(_MESSAGES))

    assert len(on_loop) >= 2
    assert on_loop == [False] * len(on_loop)
    assert budget.reserved_usd == 0.0
    assert budget.day_spent_usd > 0.0
