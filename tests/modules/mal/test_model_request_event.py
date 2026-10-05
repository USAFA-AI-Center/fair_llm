"""Every shipped adapter publishes one ModelRequestEvent per call it sends.

The event carries the role sequence as the provider receives it, in
fairlib's Role vocabulary, and joins the call's ModelInvocationEvent by
request_digest. Every adapter sends the portable shape fairlib composes, a
leading system message and then the conversation with the observation as a
user turn, in place, so one sequence is pinned for all six; a message that
breaks the role contract is refused before any request is published.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
from typing import Iterator, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelRequestEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message

CONVERSATION = [
    Message(role="system", content="You are a test agent."),
    Message(role="user", content="What is 2 + 3?"),
    Message(role="assistant", content="I will use the calculator."),
    Message(role="user", content="Observation: 5"),
]

ROLES = ("system", "user", "assistant", "user")


def _bound(adapter: AbstractChatModel) -> Tuple[List[ModelRequestEvent], list]:
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    invocations: list = []
    bus.subscribe(ModelRequestEvent, requests.append)
    bus.subscribe(ModelInvocationEvent, invocations.append)
    adapter.bind_event_bus(bus)
    return requests, invocations


def _assert_one_joined(requests, invocations, roles) -> ModelRequestEvent:
    assert len(requests) == 1
    assert len(invocations) == 1
    event = requests[0]
    assert event.roles == roles
    assert event.request_digest == invocations[0].request_digest
    assert event.model_name == invocations[0].model_name
    assert event.provider == invocations[0].provider
    return event


def _openai():
    pytest.importorskip("openai")
    from tests.modules.mal.conformance.test_openai_conformance import (
        _conforming_case,
    )

    return _conforming_case().model


def _anthropic():
    pytest.importorskip("anthropic")
    from tests.modules.mal.conformance.test_anthropic_conformance import (
        _conforming_case,
    )

    return _conforming_case().model


def _gemini():
    pytest.importorskip("google.genai")
    from tests.modules.mal.conformance.test_gemini_conformance import (
        _conforming_case,
    )

    return _conforming_case().model


def _ollama(**kwargs):
    pytest.importorskip("httpx")
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    adapter = OllamaAdapter(model_name="request-llama", **kwargs)
    reply = MagicMock()
    reply.raise_for_status = MagicMock()
    reply.json.return_value = {
        "message": {"role": "assistant", "content": "5"},
        "prompt_eval_count": 9,
        "eval_count": 1,
        "done_reason": "stop",
    }
    render = MagicMock()
    render.raise_for_status = MagicMock()
    render.json.return_value = {
        "_debug_info": {"rendered_template": "<|system|>S<|user|>U<|assistant|>"}
    }

    show = MagicMock()
    show.raise_for_status = MagicMock()
    show.json.return_value = {"capabilities": ["completion"], "template": ""}

    async def post(url, json):
        if url.endswith("/api/show"):
            return show
        return render if json.get("_debug_render_only") else reply

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    adapter.client = client
    return adapter, client


def _chat_posts(client) -> list:
    """The client's awaited posts other than the one-time /api/show read."""
    return [
        call
        for call in client.post.await_args_list
        if not call.args[0].endswith("/api/show")
    ]


@contextlib.contextmanager
def _huggingface(**kwargs) -> Iterator[Tuple[AbstractChatModel, MagicMock]]:
    pytest.importorskip("transformers")
    module = "fairlib.modules.mal.huggingface_adapter"
    with contextlib.ExitStack() as stack:
        tok_cls = stack.enter_context(patch(f"{module}.AutoTokenizer"))
        stack.enter_context(patch(f"{module}.AutoModelForCausalLM"))
        pipeline = stack.enter_context(patch(f"{module}.pipeline"))
        torch = stack.enter_context(patch(f"{module}.torch"))
        stack.enter_context(patch(f"{module}.TORCH_INSTALLED", True))
        stack.enter_context(patch(f"{module}.TRANSFORMERS_INSTALLED", True))
        stack.enter_context(patch(f"{module}.BitsAndBytesConfig"))
        stack.enter_context(patch(f"{module}.TRANSFORMERS_V5", False))
        torch.float16 = "float16"
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<rendered prompt text>"
        tokenizer.encode.side_effect = lambda text, **kw: list(text.split())
        tok_cls.from_pretrained.return_value = tokenizer
        generator = MagicMock()
        generator.return_value = [{"generated_text": "5"}]
        pipeline.return_value = generator

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

        yield HuggingFaceAdapter(verbose=False, **kwargs), tokenizer


def _load_balancer():
    import requests as real_requests

    module = "fairlib.modules.mal.load_balancer_adapter"
    stack = contextlib.ExitStack()
    mock_requests = stack.enter_context(patch(f"{module}.requests"))
    mock_requests.exceptions = real_requests.exceptions
    listing = MagicMock()
    listing.json.return_value = {"supported_models": ["lb-model"]}
    mock_requests.get.return_value = listing
    reply = MagicMock()
    reply.status_code = 200
    reply.json.return_value = {
        "choices": [{"message": {"content": "5"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 1},
    }
    mock_requests.post.return_value = reply

    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    adapter = LoadBalancerAdapter(
        manager_ip="10.0.0.1",
        model="lb-model",
        port=8123,
        preload_model=False,
        verbose=False,
    )
    return adapter, stack


def _call_openai():
    adapter = _openai()
    return adapter, lambda messages: asyncio.run(adapter.ainvoke(messages)), None


def _call_anthropic():
    adapter = _anthropic()
    return adapter, lambda messages: asyncio.run(adapter.ainvoke(messages)), None


def _call_gemini():
    adapter = _gemini()
    return adapter, lambda messages: asyncio.run(adapter.ainvoke(messages)), None


def _call_ollama():
    adapter, _ = _ollama()
    return adapter, lambda messages: asyncio.run(adapter.ainvoke(messages)), None


def _call_huggingface():
    stack = contextlib.ExitStack()
    adapter, _ = stack.enter_context(_huggingface())
    return adapter, adapter.invoke, stack


def _call_load_balancer():
    adapter, stack = _load_balancer()
    return adapter, adapter.invoke, stack


_ADAPTERS = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "gemini": _call_gemini,
    "ollama": _call_ollama,
    "huggingface": _call_huggingface,
    "load_balancer": _call_load_balancer,
}


class TestRoleSequences:
    @pytest.mark.parametrize("name", sorted(_ADAPTERS))
    def test_every_adapter_reports_the_portable_sequence(self, name):
        adapter, call, stack = _ADAPTERS[name]()
        with stack or contextlib.nullcontext():
            requests, invocations = _bound(adapter)
            call(CONVERSATION)
        event = _assert_one_joined(requests, invocations, ROLES)
        assert event.rendered is None

    @pytest.mark.parametrize("name", sorted(_ADAPTERS))
    def test_every_adapter_refuses_a_late_system_message_and_publishes_nothing(
        self, name
    ):
        from fairlib.core.errors import ConfigurationError

        adapter, call, stack = _ADAPTERS[name]()
        late = CONVERSATION[:3] + [Message(role="system", content="Observation: 5")]
        with stack or contextlib.nullcontext():
            requests, _ = _bound(adapter)
            with pytest.raises(ConfigurationError, match="refused message 3"):
                call(late)
        assert requests == []

    @pytest.mark.parametrize("name", ["anthropic", "huggingface"])
    def test_a_keyed_tool_message_is_refused_on_a_model_without_tool_results(
        self, name
    ):
        from fairlib.core.errors import ConfigurationError

        adapter, call, stack = _ADAPTERS[name]()
        messages = CONVERSATION[:3] + [
            Message(role="tool", content="5", tool_call_id="call_1")
        ]
        with stack or contextlib.nullcontext():
            requests, _ = _bound(adapter)
            with pytest.raises(ConfigurationError, match="tool_results"):
                call(messages)
        assert requests == []

    def test_gemini_reports_an_empty_system_instruction_it_sends(self):
        adapter = _gemini()
        requests, _ = _bound(adapter)
        messages = [Message(role="system", content="")] + CONVERSATION[1:]
        asyncio.run(adapter.ainvoke(messages))
        assert requests[0].roles == ROLES

    def test_ollama_renders_nothing_by_default(self):
        adapter, client = _ollama()
        requests, _ = _bound(adapter)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert requests[0].rendered is None
        assert len(_chat_posts(client)) == 1

    def test_huggingface_reports_the_roles_its_chat_template_receives(self):
        with _huggingface() as (adapter, tokenizer):
            requests, _ = _bound(adapter)
            adapter.invoke(CONVERSATION)
        templated = tokenizer.apply_chat_template.call_args.args[0]
        assert requests[0].roles == tuple(d["role"] for d in templated)
        assert requests[0].roles == ROLES

    def test_an_unbound_adapter_publishes_nothing_and_still_answers(self):
        adapter, _ = _ollama()
        reply = asyncio.run(adapter.ainvoke(CONVERSATION))
        assert reply.content == "5"


class TestStreams:
    def test_a_stream_publishes_one_request_event(self):
        adapter = _openai()
        requests, _ = _bound(adapter)

        async def drain():
            return [chunk async for chunk in adapter.astream(CONVERSATION)]

        asyncio.run(drain())
        assert len(requests) == 1
        assert requests[0].roles == ROLES


class TestRenderedPrompt:
    def test_huggingface_capture_publishes_the_text_it_tokenizes(self):
        with _huggingface(capture_rendered_prompt=True) as (adapter, _):
            requests, _ = _bound(adapter)
            adapter.invoke(CONVERSATION)
        assert requests[0].rendered == "<rendered prompt text>"

    def test_huggingface_capture_is_off_by_default(self):
        with _huggingface() as (adapter, _):
            assert (
                adapter.describe_config().adapter_kwargs.get(
                    "capture_rendered_prompt", False
                )
                is False
            )

    def test_ollama_capture_asks_the_server_for_its_render_first(self):
        adapter, client = _ollama(capture_rendered_prompt=True)
        requests, _ = _bound(adapter)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert requests[0].rendered == "<|system|>S<|user|>U<|assistant|>"
        first, second = _chat_posts(client)
        assert first.kwargs["json"]["_debug_render_only"] is True
        assert first.kwargs["json"]["messages"] == second.kwargs["json"]["messages"]
        assert "_debug_render_only" not in second.kwargs["json"]

    def test_ollama_render_request_is_bounded_to_one_token(self):
        adapter, client = _ollama(capture_rendered_prompt=True, options={"seed": 7})
        _bound(adapter)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        first, second = _chat_posts(client)
        assert first.kwargs["json"]["options"] == {"seed": 7, "num_predict": 1}
        assert second.kwargs["json"]["options"] == {"seed": 7}

    def test_ollama_render_request_is_under_the_call_deadline(self, caplog):
        adapter, client = _ollama(capture_rendered_prompt=True, timeout=0.05)
        requests, _ = _bound(adapter)
        answer = client.post.side_effect

        async def slow_render(url, json):
            if json.get("_debug_render_only"):
                await asyncio.sleep(5)
            return await answer(url, json)

        client.post.side_effect = slow_render
        reply = asyncio.run(adapter.ainvoke(CONVERSATION))
        assert reply.content == "5"
        assert requests[0].rendered is None
        assert "did not render the prompt" in caplog.text

    def test_ollama_without_render_support_is_asked_once(self, caplog):
        adapter, client = _ollama(capture_rendered_prompt=True)
        requests, _ = _bound(adapter)
        plain = client.post.side_effect

        async def no_render(url, json):
            return await plain(
                url, {k: v for k, v in json.items() if k != "_debug_render_only"}
            )

        client.post.side_effect = no_render
        asyncio.run(adapter.ainvoke(CONVERSATION))
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert len(_chat_posts(client)) == 3
        assert [event.rendered for event in requests] == [None, None]
        assert caplog.text.count("without the rendered prompt text") == 1

    def test_ollama_capture_without_a_bus_sends_no_render_request(self):
        adapter, client = _ollama(capture_rendered_prompt=True)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert len(_chat_posts(client)) == 1

    def test_the_rendered_text_is_bounded_by_the_settings_cap(
        self, restore_settings_singleton
    ):
        import fairlib.core.config as config_mod

        config_mod.settings.limits.mal.max_rendered_prompt_chars = 10
        with _huggingface(capture_rendered_prompt=True) as (adapter, _):
            requests, _ = _bound(adapter)
            adapter.invoke(CONVERSATION)
        assert requests[0].rendered == "<render..."

    def test_capture_rendered_prompt_is_a_constructor_flag_and_must_be_a_bool(self):
        from fairlib.core.errors import ConfigurationError

        pytest.importorskip("httpx")
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        with pytest.raises(ConfigurationError, match="capture_rendered_prompt"):
            OllamaAdapter(model_name="m", capture_rendered_prompt="yes")


class TestEmitRequestSafety:
    def _scripted(self):
        from tests.conformance.test_chat_model_conformance import ConformingFakeModel

        return ConformingFakeModel()

    def test_a_role_outside_the_vocabulary_is_not_published(self, caplog):
        model = self._scripted()
        requests, _ = _bound(model)
        with caplog.at_level("WARNING"):
            model._emit_request(CONVERSATION, ("system", "model"))
        assert requests == []
        assert "Role vocabulary" in caplog.text

    def test_a_bus_that_raises_never_fails_the_call(self, caplog):
        model = self._scripted()

        class _Exploding(AgentEventBus):
            def emit(self, event):
                if isinstance(event, ModelRequestEvent):
                    raise RuntimeError("subscriber crashed")
                super().emit(event)

        model.bind_event_bus(_Exploding())
        with caplog.at_level("WARNING"):
            reply = asyncio.run(model.ainvoke(CONVERSATION))
        assert reply.content
        assert "ModelRequestEvent was not delivered" in caplog.text


def _drain_async(adapter):
    async def drain():
        return [chunk async for chunk in adapter.astream(CONVERSATION)]

    return asyncio.run(drain())


_PATHS = {
    "invoke": lambda adapter: adapter.invoke(CONVERSATION),
    "ainvoke": lambda adapter: asyncio.run(adapter.ainvoke(CONVERSATION)),
    "stream": lambda adapter: list(adapter.stream(CONVERSATION)),
    "astream": _drain_async,
}


@pytest.mark.parametrize("path", sorted(_PATHS))
@pytest.mark.parametrize(
    ("factory", "roles"),
    [(_openai, ROLES), (_anthropic, ROLES), (_gemini, ROLES)],
    ids=["openai", "anthropic", "gemini"],
)
def test_every_call_path_publishes_exactly_one_request_event(factory, roles, path):
    adapter = factory()
    requests, _ = _bound(adapter)
    _PATHS[path](adapter)
    assert len(requests) == 1
    assert requests[0].roles == roles


@pytest.mark.parametrize("path", sorted(_PATHS))
def test_every_ollama_call_path_publishes_exactly_one_request_event(path):
    adapter, _ = _ollama()
    requests, _ = _bound(adapter)
    stream_reply = MagicMock()
    stream_reply.raise_for_status = MagicMock()

    async def lines():
        yield '{"message": {"role": "assistant", "content": "5"}, "done": false}'
        yield '{"message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop"}'

    stream_reply.aiter_lines = lines

    @contextlib.asynccontextmanager
    async def stream(method, url, json):
        yield stream_reply

    adapter.client.stream = stream
    _PATHS[path](adapter)
    assert len(requests) == 1
    assert requests[0].roles == ROLES


class TestCaptureOnTheInterface:
    def _scripted(self):
        from tests.conformance.test_chat_model_conformance import ConformingFakeModel

        return ConformingFakeModel()

    def test_capture_is_off_on_the_interface_by_default(self):
        assert AbstractChatModel.capture_rendered_prompt is False
        assert self._scripted().capture_rendered_prompt is False

    def test_rendered_text_passed_without_the_flag_publishes_none(self):
        model = self._scripted()
        requests, _ = _bound(model)
        model._emit_request(CONVERSATION, ROLES, "tool output and user data")
        assert len(requests) == 1
        assert requests[0].rendered is None

    def test_rendered_text_is_published_once_the_flag_is_set(self):
        model = self._scripted()
        model._init_capture_rendered_prompt(True)
        requests, _ = _bound(model)
        model._emit_request(CONVERSATION, ROLES, "the prompt")
        assert requests[0].rendered == "the prompt"

    @pytest.mark.parametrize("value", ["yes", 1, None, 0.0])
    def test_the_capture_helper_refuses_a_non_bool(self, value):
        from fairlib.core.errors import ConfigurationError

        model = self._scripted()
        with pytest.raises(ConfigurationError, match="ConformingFakeModel"):
            model._init_capture_rendered_prompt(value)
        assert model.capture_rendered_prompt is False

    def test_the_describe_config_export_names_the_flag_only_when_on(self):
        model = self._scripted()
        assert model._capture_rendered_prompt_kwargs() == {}
        model._init_capture_rendered_prompt(True)
        assert model._capture_rendered_prompt_kwargs() == {
            "capture_rendered_prompt": True
        }

    def test_huggingface_refuses_a_non_bool_flag(self):
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="HuggingFaceAdapter"):
            with _huggingface(capture_rendered_prompt="yes"):
                pass

    def test_both_local_adapters_export_the_flag_when_on(self):
        adapter, _ = _ollama(capture_rendered_prompt=True)
        assert adapter.describe_config().adapter_kwargs["capture_rendered_prompt"]
        with _huggingface(capture_rendered_prompt=True) as (hf, _):
            assert hf.describe_config().adapter_kwargs["capture_rendered_prompt"]


class TestHuggingFacePublishing:
    def test_an_unbound_adapter_prepares_nothing_for_the_event(self):
        with _huggingface() as (adapter, _):
            with patch.object(adapter, "_prepare_messages") as prepare:
                adapter._publish_request(CONVERSATION, "prompt")
        prepare.assert_not_called()

    def test_a_bound_adapter_reports_the_message_roles(self):
        with _huggingface() as (adapter, _):
            requests, _ = _bound(adapter)
            adapter._publish_request(CONVERSATION, "prompt")
        assert requests[0].roles == ROLES


@contextlib.contextmanager
def _huggingface_streaming(v5: bool):
    module = "fairlib.modules.mal.huggingface_adapter"
    thread = MagicMock()
    thread.is_alive.return_value = False

    def start(model, inputs, generation_args, streamer):
        import threading

        return thread, threading.Event(), concurrent.futures.Future()

    class _AsyncStreamer:
        def __init__(self, *args, **kwargs):
            pass

        def __aiter__(self):
            return self._chunks()

        async def _chunks(self):
            yield "5"

    with contextlib.ExitStack() as stack:
        adapter, tokenizer = stack.enter_context(_huggingface(stream=True))
        stack.enter_context(patch(f"{module}._start_stream_worker", start))
        stack.enter_context(
            patch(f"{module}.TextIteratorStreamer", lambda *a, **k: iter(["5"]))
        )
        if v5:
            stack.enter_context(patch(f"{module}.TRANSFORMERS_V5", True))
            stack.enter_context(
                patch("transformers.AsyncTextIteratorStreamer", _AsyncStreamer)
            )
        yield adapter


@pytest.mark.parametrize("v5", [False, True], ids=["v4", "v5"])
@pytest.mark.parametrize("path", sorted(_PATHS))
def test_every_huggingface_call_path_publishes_exactly_one_request_event(path, v5):
    with _huggingface_streaming(v5) as adapter:
        requests, _ = _bound(adapter)
        _PATHS[path](adapter)
    assert len(requests) == 1
    assert requests[0].roles == ROLES


def _ollama_with_open_breaker(cooldown_seconds: float = 30.0):
    from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
    from fairlib.modules.mal.resilience import Resilience

    adapter, client = _ollama(capture_rendered_prompt=True)
    registry = CircuitBreakerRegistry(
        enabled=True, failure_threshold=1, cooldown_seconds=cooldown_seconds
    )
    adapter._resilience = Resilience(
        provider="ollama", breaker=registry, emit=adapter._emit_event
    )
    registry.get("ollama").record_failure("ollama")
    # The /api/show read settled on an earlier tool-turn request, so the
    # render is the only request the open breaker could have skipped.
    adapter._tool_results = False
    return adapter, client, registry


class TestOllamaRenderUnderTheBreaker:
    def test_an_open_breaker_skips_the_render_request(self):
        from fairlib.core.errors import DegradedResponse

        adapter, client, _ = _ollama_with_open_breaker()
        requests, _ = _bound(adapter)
        with pytest.raises(DegradedResponse):
            asyncio.run(adapter.ainvoke(CONVERSATION))
        assert client.post.await_count == 0
        assert len(requests) == 1
        assert requests[0].rendered is None

    def test_an_open_breaker_before_the_first_read_sends_nothing(self):
        """A tool-turn request on a cold adapter needs the read, and the breaker refuses it."""
        from fairlib.core.errors import DegradedResponse

        adapter, client, _ = _ollama_with_open_breaker()
        adapter._tool_results = None
        requests, _ = _bound(adapter)
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": "calc", "arguments": {"expression": "2+3"}},
        }
        tool_turn = [
            Message(role="system", content="S"),
            Message(role="user", content="What is 2 + 3?"),
            Message(role="assistant", content="", tool_calls=[call]),
            Message(role="tool", content="5", tool_call_id="c1"),
            Message(role="user", content="Continue."),
        ]
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(adapter.ainvoke(tool_turn))
        assert caught.value.kind is DegradedResponse.Kind.CIRCUIT_OPEN
        assert client.post.await_count == 0
        assert requests == []
        assert adapter._tool_results is None

    def test_a_closed_breaker_still_renders(self):
        from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry
        from fairlib.modules.mal.resilience import Resilience

        adapter, client = _ollama(capture_rendered_prompt=True)
        adapter._resilience = Resilience(
            provider="ollama",
            breaker=CircuitBreakerRegistry(enabled=True),
            emit=adapter._emit_event,
        )
        requests, _ = _bound(adapter)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert len(_chat_posts(client)) == 2
        assert requests[0].rendered == "<|system|>S<|user|>U<|assistant|>"
