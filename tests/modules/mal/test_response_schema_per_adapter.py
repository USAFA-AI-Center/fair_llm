# <NOT_REVIEWED>
"""response_schema on every shipped adapter: its wire field, its dialect and its refusals.

Each adapter that declares response_schema sends a call's schema in its
provider's own field (Ollama's top-level format, OpenAI's strict json_schema
response_format, Anthropic's output_config.format, Gemini's
response_json_schema with the JSON mime type, the load balancer's strict
response_format when declared, HuggingFace's grammar logits processor), and
refuses a schema its dialect cannot express before any transport call. Every
adapter refuses a schema among its construction options.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message
from fairlib.core.model_events import ModelRequest
from tests.modules.mal.adapter_access import adapter_of
from tests.modules.mal.test_stop_option_per_adapter import _ADAPTERS

_MESSAGES = [Message.user("hi")]

_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "title": "Answer"},
        "count": {"type": "integer", "minimum": 0},
    },
    "required": ["answer", "count"],
    "additionalProperties": False,
}

# What each dialect sends for _SCHEMA: the annotation and the bound are left
# out, every keyword the provider enforces is kept.
_SENT: Dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["answer", "count"],
    "additionalProperties": False,
}

# A schema no dialect takes: an unknown keyword.
_INEXPRESSIBLE: Dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string", "x-note": "kept out"}},
    "additionalProperties": False,
}


def _openai_reply():
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=None,
    )


def _openai(reply=None):
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    create = mocks["async_client"].chat.completions.create
    create.side_effect = AsyncMock(return_value=reply or _openai_reply())
    return (
        adapter,
        lambda: bool(create.called),
        lambda: create.call_args.kwargs["response_format"],
    )


def _anthropic():
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="{}")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        model="m",
    )
    create = mocks["async_client"].messages.create
    create.side_effect = AsyncMock(return_value=response)
    return (
        adapter,
        lambda: bool(create.called),
        lambda: create.call_args.kwargs["output_config"],
    )


def _gemini():
    from tests.modules.mal.test_gemini_adapter import _make_adapter, _response

    adapter, client, _ = _make_adapter()
    generate = client.aio.models.generate_content
    generate.side_effect = AsyncMock(return_value=_response())

    def wire():
        config = generate.call_args.kwargs["config"]
        return {
            "response_json_schema": config["response_json_schema"],
            "response_mime_type": config["response_mime_type"],
        }

    return adapter, lambda: bool(generate.called), wire


def _ollama():
    adapter, sent = _ADAPTERS["ollama"]()
    client = adapter.client

    def wire():
        chat = [body for url, body in client.posts if url.endswith("/api/chat")]
        return chat[-1]

    return adapter, sent, wire


def _load_balancer(declared=True):
    from tests.modules.mal.lb_transport import Transport, standin_httpx

    module = "fairlib.modules.mal.load_balancer_adapter"
    transport = Transport()
    validate = MagicMock()
    validate.json.return_value = {"supported_models": ["m"]}
    transport.get.return_value = validate
    reply = MagicMock(status_code=200)
    reply.json.return_value = {
        "choices": [{"message": {"content": '{"answer": "a", "count": 1}'}}]
    }
    transport.post.return_value = reply
    patcher = patch(f"{module}.httpx", standin_httpx(transport))
    patcher.start()
    from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

    names = {"max_tokens", "stop", *(("response_schema",) if declared else ())}
    adapter = LoadBalancerAdapter(
        manager_ip="10.0.0.1",
        model="m",
        port=8123,
        preload_model=False,
        verbose=False,
        generation_options=names,
    )
    adapter._patcher = patcher
    adapter._transport = transport
    return (
        adapter,
        lambda: bool(transport.post.called),
        lambda: transport.post.call_args.kwargs["json"]["response_format"],
    )


def _huggingface():
    from fairlib.modules.mal import huggingface_adapter

    model, sent = _ADAPTERS["huggingface"]()
    adapter = adapter_of(model)
    compiled = []

    class _Compiler:
        def compile_json_schema(self, text, any_whitespace=True):
            compiled.append((json.loads(text), any_whitespace))
            return "compiled-grammar"

    adapter._grammar_compiler = lambda: _Compiler()
    patcher = patch.object(
        huggingface_adapter,
        "transformers",
        SimpleNamespace(
            LogitsProcessorList=list,
            StoppingCriteriaList=list,
        ),
    )
    processor = patch(
        "xgrammar.contrib.hf.LogitsProcessor", side_effect=lambda grammar: grammar
    )
    patcher.start()
    processor.start()
    model._patcher = SimpleNamespace(stop=lambda: (patcher.stop(), processor.stop()))

    def wire():
        call = adapter.generator.call_args
        return {"compiled": compiled[-1], "processors": call.kwargs["logits_processor"]}

    return model, sent, wire


_WITH_SCHEMA = {
    "openai": _openai,
    "anthropic": _anthropic,
    "gemini": _gemini,
    "ollama": _ollama,
    "load_balancer": _load_balancer,
    "huggingface": _huggingface,
}

_EXPECTED_WIRE = {
    "openai": {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": _SENT},
    },
    "anthropic": {"format": {"type": "json_schema", "schema": _SENT}},
    "gemini": {"response_json_schema": _SENT, "response_mime_type": "application/json"},
    "load_balancer": {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": _SENT},
    },
    "huggingface": {"compiled": (_SENT, False), "processors": ["compiled-grammar"]},
}


def _bounded(coroutine):
    """Run coroutine to its end, or fail the test when it does not end in time."""
    return asyncio.run(asyncio.wait_for(coroutine, 30))


@pytest.fixture
def built(request):
    made = _WITH_SCHEMA[request.param]()
    yield made
    patcher = getattr(made[0], "_patcher", None)
    if patcher is not None:
        patcher.stop()


@pytest.mark.parametrize("built", sorted(_WITH_SCHEMA), indirect=True)
def test_each_adapter_declares_response_schema(built):
    adapter, _, _ = built
    assert "response_schema" in adapter.get_model_capabilities().generation_options


@pytest.mark.parametrize("built", sorted(_WITH_SCHEMA), indirect=True)
def test_the_schema_reaches_the_provider_field_in_the_dialect(built, request):
    adapter, sent, wire = built
    name = request.node.callspec.params["built"]
    _bounded(adapter.ainvoke(_MESSAGES, response_schema=_SCHEMA))
    assert sent()
    if name == "ollama":
        body = wire()
        assert body["format"] == _SENT
        assert "response_schema" not in body["options"]
    else:
        assert wire() == _EXPECTED_WIRE[name]
    # The caller's schema is never changed by its dialect.
    assert _SCHEMA["properties"]["answer"]["title"] == "Answer"


@pytest.mark.parametrize("built", sorted(_WITH_SCHEMA), indirect=True)
def test_a_schema_the_dialect_cannot_express_is_refused_before_the_transport(built):
    adapter, sent, _ = built
    with pytest.raises(ConfigurationError, match="cannot express the keyword 'x-note'"):
        _bounded(adapter.ainvoke(_MESSAGES, response_schema=_INEXPRESSIBLE))
    assert not sent()
    assert adapter.response_schema_refusal(_INEXPRESSIBLE) is not None
    assert adapter.response_schema_refusal(_SCHEMA) is None


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
def test_construction_options_refuse_the_schema(name):
    factories = {
        "openai": lambda options: __import__(
            "tests.modules.mal.test_openai_adapter", fromlist=["_make_adapter"]
        )._make_adapter(options=options),
        "anthropic": lambda options: __import__(
            "tests.modules.mal.test_anthropic_adapter", fromlist=["_make_adapter"]
        )._make_adapter(options=options),
        "gemini": lambda options: __import__(
            "tests.modules.mal.test_gemini_adapter", fromlist=["_make_adapter"]
        )._make_adapter(options=options),
        "huggingface": lambda options: ChatModel(
            adapter_of(_ADAPTERS["huggingface"]()[0]), options=options
        ),
        "ollama": lambda options: __import__(
            "tests.modules.mal.test_ollama_adapter", fromlist=["_make_adapter"]
        )._make_adapter(options=options),
        "load_balancer": _load_balancer_with_options,
    }
    with pytest.raises(ConfigurationError, match="per-call option"):
        factories[name]({"response_schema": _SCHEMA})


def _load_balancer_with_options(options):
    from tests.modules.mal.lb_transport import patched_transport

    with patched_transport() as transport:
        validate = MagicMock()
        validate.json.return_value = {"supported_models": ["m"]}
        transport.get.return_value = validate
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        return LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="m",
            preload_model=False,
            verbose=False,
            generation_options={"max_tokens", "response_schema"},
            options=options,
        )


def test_a_load_balancer_that_does_not_declare_it_refuses_the_call():
    adapter, sent, _ = _load_balancer(declared=False)
    try:
        assert adapter.response_schema_refusal(_SCHEMA) == (
            "LoadBalancerAdapter does not declare response_schema"
        )
        with pytest.raises(ConfigurationError, match="does not carry"):
            _bounded(adapter.ainvoke(_MESSAGES, response_schema=_SCHEMA))
        assert not sent()
    finally:
        adapter._patcher.stop()


def test_openai_removes_the_null_it_added_from_the_reply():
    reply = _openai_reply()
    reply.choices[0].message.content = '{"answer": "a", "count": null}'
    adapter, _, _ = _openai(reply)
    schema = {**_SCHEMA, "required": ["answer"]}
    message = _bounded(adapter.ainvoke(_MESSAGES, response_schema=schema))
    assert json.loads(message.text) == {"answer": "a"}


def test_gemini_refuses_a_schema_beside_another_mime_type():
    adapter, sent, _ = _gemini()
    with pytest.raises(ConfigurationError, match="application/json"):
        _bounded(
            adapter.ainvoke(
                _MESSAGES, response_schema=_SCHEMA, response_mime_type="text/plain"
            )
        )
    assert not sent()


def test_gemini_carries_the_synonym_like_the_neutral_name():
    adapter, _, wire = _gemini()
    _bounded(adapter.ainvoke(_MESSAGES, response_json_schema=_SCHEMA))
    assert wire() == _EXPECTED_WIRE["gemini"]


def test_the_huggingface_adapter_without_the_grammar_backend_refuses_the_call():
    from fairlib.modules.mal import huggingface_adapter

    with patch.object(huggingface_adapter, "GRAMMAR_INSTALLED", False):
        model, sent = _ADAPTERS["huggingface"]()
        capabilities = adapter_of(model).get_model_capabilities()
        assert "response_schema" not in capabilities.generation_options
        with pytest.raises(ConfigurationError, match="does not carry"):
            asyncio.run(
                asyncio.wait_for(model.ainvoke(_MESSAGES, response_schema=_SCHEMA), 30)
            )
    assert not sent()


def test_the_huggingface_adapter_names_a_compile_failure_typed():
    model, sent, _ = _huggingface()
    try:

        class _Failing:
            def compile_json_schema(self, text, any_whitespace=True):
                raise RuntimeError("bad grammar")

        adapter_of(model)._grammar_compiler = lambda: _Failing()
        with pytest.raises(ConfigurationError, match="could not compile"):
            asyncio.run(
                asyncio.wait_for(model.ainvoke(_MESSAGES, response_schema=_SCHEMA), 30)
            )
        assert not sent()
    finally:
        model._patcher.stop()


def _real_compiler():
    xgrammar = pytest.importorskip("xgrammar")
    vocab = [chr(code) for code in range(32, 127)] + ["<eos>"]
    info = xgrammar.TokenizerInfo(vocab, stop_token_ids=[len(vocab) - 1])
    return xgrammar, xgrammar.GrammarCompiler(info)


def test_the_huggingface_processor_is_fresh_per_call_over_one_compiled_grammar():
    xgrammar, compiler = _real_compiler()
    from xgrammar.contrib.hf import LogitsProcessor

    adapter = adapter_of(_ADAPTERS["huggingface"]()[0])
    adapter._grammar_compiler = lambda: compiler
    first = adapter._schema_processors(_SCHEMA)
    second = adapter._schema_processors(_SCHEMA)
    assert [type(p) for p in first] == [LogitsProcessor]
    assert first[0] is not second[0]
    assert adapter._schema_processors(None) is None


def test_the_huggingface_grammar_takes_only_replies_the_schema_takes():
    xgrammar, compiler = _real_compiler()
    seen = {}

    class _Spy:
        def compile_json_schema(self, text, **kwargs):
            seen["kwargs"] = kwargs
            seen["grammar"] = compiler.compile_json_schema(text, **kwargs)
            return seen["grammar"]

    adapter = adapter_of(_ADAPTERS["huggingface"]()[0])
    adapter._grammar_compiler = lambda: _Spy()
    adapter._schema_processors(_SCHEMA)
    assert seen["kwargs"] == {"any_whitespace": False}

    def accepts(text):
        matcher = xgrammar.GrammarMatcher(
            seen["grammar"], terminate_without_stop_token=True
        )
        return matcher.accept_string(text) and matcher.is_terminated()

    assert accepts('{"answer": "a", "count": 3}')
    assert not accepts('{"answer": "a", "count": 3, "extra": 1}')
    assert not accepts('{"answer": "a"}')


def test_two_prepares_of_a_schema_that_adds_nulls_give_equal_payloads():
    from tests.modules.mal.test_openai_adapter import _make_adapter

    _, mocks = _make_adapter()
    request = ModelRequest(
        tuple(_MESSAGES), response_schema={**_SCHEMA, "required": ["answer"]}
    )
    first = mocks["adapter"].prepare(request, stream=False).payload
    second = mocks["adapter"].prepare(request, stream=False).payload
    assert first["strict_schema"].adds_nulls
    assert first == second
