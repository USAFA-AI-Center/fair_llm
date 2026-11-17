# tests/modules/mal/test_model_request_event.py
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
import contextlib
import importlib
import threading
from typing import Any, Generator, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.conformance.model_adapters import ModelScenario
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelRequestEvent
from fairlib.core.message import Message
from fairlib.core.model_events import ModelFinished, RenderedPrompt
from tests.fake_adapter import FakeAdapter
from tests.modules.mal.adapter_access import (
    breaker_registry_of,
    use_client,
)
from tests.modules.mal.http_stub import running_stub

CONVERSATION = [
    Message.system("You are a test agent."),
    Message.user("What is 2 + 3?"),
    Message.assistant("I will use the calculator."),
    Message.user("Observation: 5"),
]

ROLES = ("system", "user", "assistant", "user")

# What a captured payload holds of CONVERSATION when the server renders nothing.
_WHAT_IS_ASKED = '"content": "What is 2 + 3?"'


def _bounded(coroutine: Any) -> Any:
    """Run coroutine to its end, or fail the test when it does not end in time."""
    return asyncio.run(asyncio.wait_for(coroutine, 30))


def _bound(adapter: ChatModel) -> Tuple[List[ModelRequestEvent], list]:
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
    from tests.modules.mal.conformance.test_openai_conformance import _make

    return ChatModel(_make(ModelScenario.REPLY))


def _anthropic():
    pytest.importorskip("anthropic")
    from tests.modules.mal.conformance.test_anthropic_conformance import _make

    return ChatModel(_make(ModelScenario.REPLY))


def _gemini():
    pytest.importorskip("google.genai")
    from tests.modules.mal.conformance.test_gemini_conformance import _make

    return ChatModel(_make(ModelScenario.REPLY))


def _ollama(capture_rendered_prompt=False, options=None, timeout=None, **kwargs):
    pytest.importorskip("httpx")
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
    from tests.modules.mal.test_ollama_adapter import _PLAIN_SHOW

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
    show.json.return_value = _PLAIN_SHOW

    async def post(url, json):
        if url.endswith("/api/show"):
            return show
        return render if json.get("_debug_render_only") else reply

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    use_client(adapter, client)
    model = ChatModel(
        adapter,
        options=options,
        capture_rendered_prompt=capture_rendered_prompt,
        timeout=timeout,
    )
    return model, client


def _chat_posts(client) -> list:
    """The client's awaited posts other than the one-time /api/show read."""
    return [
        call
        for call in client.post.await_args_list
        if not call.args[0].endswith("/api/show")
    ]


@contextlib.contextmanager
def _huggingface(
    capture_rendered_prompt: bool = False,
) -> Generator[Tuple[ChatModel, MagicMock], None, None]:
    pytest.importorskip("transformers")
    module = "fairlib.modules.mal.huggingface_adapter"
    with contextlib.ExitStack() as stack:
        tok_cls = stack.enter_context(patch(f"{module}.AutoTokenizer"))
        stack.enter_context(patch(f"{module}.AutoModelForCausalLM"))
        torch = stack.enter_context(patch(f"{module}.torch"))
        stack.enter_context(patch(f"{module}.TORCH_INSTALLED", True))
        stack.enter_context(patch(f"{module}.TRANSFORMERS_INSTALLED", True))
        stack.enter_context(patch(f"{module}.BitsAndBytesConfig"))
        torch.float16 = "float16"
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<rendered prompt text>"
        tokenizer.encode.side_effect = lambda text, **kw: list(text.split())
        tokenizer.decode.return_value = "5"
        tok_cls.from_pretrained.return_value = tokenizer

        from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

        yield (
            ChatModel(
                HuggingFaceAdapter(verbose=False),
                capture_rendered_prompt=capture_rendered_prompt,
            ),
            tokenizer,
        )


def _load_balancer():
    from tests.modules.mal.lb_transport import json_response, patched_transport

    stack = contextlib.ExitStack()
    transport = stack.enter_context(patched_transport())
    transport.get.return_value = json_response({"supported_models": ["lb-model"]})
    transport.post.return_value = json_response(
        {
            "choices": [{"message": {"content": "5"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1},
        }
    )

    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    return ChatModel(LoadBalancerAdapter("10.0.0.1", "lb-model", port=8123)), stack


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
    model, _ = stack.enter_context(_huggingface())
    return model, lambda messages: _bounded(model.ainvoke(messages)), stack


def _call_load_balancer():
    adapter, stack = _load_balancer()
    return adapter, lambda messages: asyncio.run(adapter.ainvoke(messages)), stack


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
        late = CONVERSATION[:3] + [Message.system("Observation: 5")]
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
        messages = CONVERSATION[:3] + [Message.tool_result("call_1", "5")]
        with stack or contextlib.nullcontext():
            requests, _ = _bound(adapter)
            with pytest.raises(ConfigurationError, match="tool_results"):
                call(messages)
        assert requests == []

    def test_gemini_reports_an_empty_system_instruction_it_sends(self):
        adapter = _gemini()
        requests, _ = _bound(adapter)
        messages = [Message.system("")] + CONVERSATION[1:]
        asyncio.run(adapter.ainvoke(messages))
        assert requests[0].roles == ROLES

    def test_ollama_renders_nothing_by_default(self):
        adapter, client = _ollama()
        requests, _ = _bound(adapter)
        asyncio.run(adapter.ainvoke(CONVERSATION))
        assert requests[0].rendered is None
        assert len(_chat_posts(client)) == 1

    def test_huggingface_reports_the_roles_its_chat_template_receives(self):
        with _huggingface() as (model, tokenizer):
            requests, _ = _bound(model)
            _bounded(model.ainvoke(CONVERSATION))
        templated = tokenizer.apply_chat_template.call_args.args[0]
        assert requests[0].roles == tuple(d["role"] for d in templated)
        assert requests[0].roles == ROLES

    def test_an_unbound_adapter_publishes_nothing_and_still_answers(self):
        adapter, _ = _ollama()
        reply = asyncio.run(adapter.ainvoke(CONVERSATION))
        assert reply.text == "5"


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
        with _huggingface(capture_rendered_prompt=True) as (model, _):
            requests, _ = _bound(model)
            _bounded(model.ainvoke(CONVERSATION))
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

    def test_ollama_render_request_is_under_the_call_deadline(self):
        adapter, client = _ollama(capture_rendered_prompt=True, timeout=0.5)
        requests, _ = _bound(adapter)
        answer = client.post.side_effect

        async def slow_render(url, json):
            if json.get("_debug_render_only"):
                await asyncio.sleep(5)
            return await answer(url, json)

        client.post.side_effect = slow_render
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(asyncio.wait_for(adapter.ainvoke(CONVERSATION), 5))
        assert caught.value.kind is DegradedResponse.Kind.TIMEOUT
        assert requests[0].rendered is not None
        assert _WHAT_IS_ASKED in requests[0].rendered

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
        for event in requests:
            assert event.rendered is not None
            assert _WHAT_IS_ASKED in event.rendered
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
        with _huggingface(capture_rendered_prompt=True) as (model, _):
            requests, _ = _bound(model)
            _bounded(model.ainvoke(CONVERSATION))
        assert requests[0].rendered == "<render..."

    def test_capture_rendered_prompt_is_a_constructor_flag_and_must_be_a_bool(self):
        from fairlib.core.errors import ConfigurationError

        pytest.importorskip("httpx")
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        with pytest.raises(ConfigurationError, match="capture_rendered_prompt"):
            ChatModel(
                OllamaAdapter(model_name="m"),
                capture_rendered_prompt="yes",  # pyright: ignore[reportArgumentType]
            )


class TestEmitRequestSafety:
    def test_a_bus_that_raises_never_fails_the_call(self, caplog):
        model = ChatModel(FakeAdapter("ok"))

        class _Exploding(AgentEventBus):
            def emit(self, event):
                if isinstance(event, ModelRequestEvent):
                    raise RuntimeError("subscriber crashed")
                super().emit(event)

        model.bind_event_bus(_Exploding())
        with caplog.at_level("WARNING"):
            reply = asyncio.run(model.ainvoke(CONVERSATION))
        assert reply.text
        assert "ModelRequestEvent was not delivered" in caplog.text


def _drain_async(adapter):
    async def drain():
        return [chunk async for chunk in adapter.astream(CONVERSATION)]

    return asyncio.run(drain())


_PATHS = {
    "ainvoke": lambda adapter: asyncio.run(adapter.ainvoke(CONVERSATION)),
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
    adapter, client = _ollama()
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

    client.stream = stream
    _PATHS[path](adapter)
    assert len(requests) == 1
    assert requests[0].roles == ROLES


class TestCaptureOnTheModel:
    def test_capture_is_off_by_default(self):
        assert ChatModel(FakeAdapter("ok")).capture_rendered_prompt is False

    def test_a_rendered_prompt_is_published_once_the_flag_is_set(self):
        rendered = (
            RenderedPrompt("the prompt"),
            ModelFinished(Message.assistant("ok")),
        )
        model = ChatModel(FakeAdapter(rendered), capture_rendered_prompt=True)
        requests, _ = _bound(model)
        asyncio.run(asyncio.wait_for(model.ainvoke(CONVERSATION), 5))
        assert requests[0].rendered == "the prompt"

    def test_without_the_flag_a_call_publishes_none(self):
        model = ChatModel(FakeAdapter("ok"))
        requests, _ = _bound(model)
        asyncio.run(asyncio.wait_for(model.ainvoke(CONVERSATION), 5))
        assert len(requests) == 1
        assert requests[0].rendered is None

    def test_the_describe_config_export_names_the_flag_only_when_on(self):
        kwargs = ChatModel(FakeAdapter("ok")).describe_config().adapter_kwargs
        assert "capture_rendered_prompt" not in kwargs
        model = ChatModel(FakeAdapter("ok"), capture_rendered_prompt=True)
        assert model.describe_config().adapter_kwargs["capture_rendered_prompt"] is True

    def test_both_local_adapters_export_the_flag_when_on(self):
        adapter, _ = _ollama(capture_rendered_prompt=True)
        assert adapter.describe_config().adapter_kwargs["capture_rendered_prompt"]
        with _huggingface(capture_rendered_prompt=True) as (hf, _):
            assert hf.describe_config().adapter_kwargs["capture_rendered_prompt"]


@contextlib.contextmanager
def _huggingface_streaming():
    class _AsyncStreamer:
        def __init__(self, *args, **kwargs):
            pass

        def __aiter__(self):
            return self._chunks()

        async def _chunks(self):
            yield "5"

    with contextlib.ExitStack() as stack:
        model, _ = stack.enter_context(_huggingface())
        stack.enter_context(
            patch("transformers.AsyncTextIteratorStreamer", _AsyncStreamer)
        )
        yield model


@pytest.mark.parametrize("path", sorted(_PATHS))
def test_every_huggingface_call_path_publishes_exactly_one_request_event(path):
    with _huggingface_streaming() as model:
        requests, _ = _bound(model)
        worker = threading.Thread(target=_PATHS[path], args=(model,), daemon=True)
        worker.start()
        worker.join(30)
        assert not worker.is_alive()
    assert len(requests) == 1
    assert requests[0].roles == ROLES


def _ollama_with_open_breaker(breaker_settings, settled=True):
    breaker_settings(enabled=True, failure_threshold=1, cooldown_seconds=30.0)
    model, client = _ollama(capture_rendered_prompt=True)
    if settled:
        # A call has made the /api/show read, so the render is the only request the
        # open breaker could have skipped.
        _bounded(model.ainvoke(CONVERSATION))
        client.post.reset_mock()
    breaker_registry_of(model).get("ollama").record_failure("ollama")
    return model, client


class TestOllamaRenderUnderTheBreaker:
    def test_an_open_breaker_skips_the_render_request(self, breaker_settings):
        from fairlib.core.errors import DegradedResponse

        model, client = _ollama_with_open_breaker(breaker_settings)
        requests, _ = _bound(model)
        with pytest.raises(DegradedResponse):
            asyncio.run(model.ainvoke(CONVERSATION))
        assert client.post.await_count == 0
        assert len(requests) == 1
        assert requests[0].rendered is not None
        assert _WHAT_IS_ASKED in requests[0].rendered

    def test_an_open_breaker_before_the_first_read_sends_nothing(
        self, breaker_settings
    ):
        """A first call needs the read, and the breaker refuses it before any event."""
        from fairlib.core.errors import DegradedResponse

        model, client = _ollama_with_open_breaker(breaker_settings, settled=False)
        requests, _ = _bound(model)
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(model.ainvoke(CONVERSATION))
        assert caught.value.kind is DegradedResponse.Kind.CIRCUIT_OPEN
        assert client.post.await_count == 0
        assert requests == []
        assert model.get_model_capabilities().tool_results is None

    def test_a_closed_breaker_still_renders(self, breaker_settings):
        breaker_settings(enabled=True)
        model, client = _ollama(capture_rendered_prompt=True)
        requests, _ = _bound(model)
        asyncio.run(model.ainvoke(CONVERSATION))
        assert len(_chat_posts(client)) == 2
        assert requests[0].rendered == "<|system|>S<|user|>U<|assistant|>"


_STUB_KEY = "stub-secret-key-that-never-travels"


@pytest.mark.parametrize(
    ("sdk", "module", "adapter", "base_url_variable"),
    [
        ("openai", "openai_adapter", "OpenAIAdapter", "OPENAI_BASE_URL"),
        ("anthropic", "anthropic_adapter", "AnthropicAdapter", "ANTHROPIC_BASE_URL"),
        ("google.genai", "gemini_adapter", "GeminiAdapter", "GOOGLE_GEMINI_BASE_URL"),
    ],
    ids=["openai", "anthropic", "gemini"],
)
def test_capture_publishes_the_request_text_and_no_key_on_a_remote_adapter(
    monkeypatch, sdk: str, module: str, adapter: str, base_url_variable: str
) -> None:
    pytest.importorskip(sdk, reason=f"{sdk} SDK not installed")
    built = getattr(importlib.import_module(f"fairlib.modules.mal.{module}"), adapter)
    with running_stub() as stub:
        monkeypatch.setenv(base_url_variable, stub.url)
        model = ChatModel(
            built(api_key=_STUB_KEY, model_name="stub"), capture_rendered_prompt=True
        )
        requests, _ = _bound(model)
        _bounded(model.ainvoke(CONVERSATION))
    assert len(requests) == 1
    rendered = requests[0].rendered
    assert rendered is not None
    assert "What is 2 + 3?" in rendered
    assert _STUB_KEY not in rendered
