# <NOT_REVIEWED>
"""Provider option synonyms on every shipped adapter.

Each adapter declares, in provider_option_aliases, the provider names it
accepts for a neutral generation option. A call that names a neutral option
and its synonym together is refused with ConfigurationError before any
transport call, whatever the key order; a synonym alone gets the neutral
option's value checks and reaches the provider under its own name.
"""

import asyncio
import json
from unittest.mock import patch

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message
from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter
from fairlib.modules.mal.gemini_adapter import GeminiAdapter
from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from fairlib.modules.mal.local_llama_adapter import OllamaAdapter
from fairlib.modules.mal.openai_adapter import OpenAIAdapter
from tests.modules.mal.test_stop_option_per_adapter import _ADAPTERS

_EXPECTED_ALIASES = {
    "openai": {"max_completion_tokens": "max_tokens"},
    "anthropic": {"stop_sequences": "stop"},
    "gemini": {
        "stop_sequences": "stop",
        "max_output_tokens": "max_tokens",
        "response_json_schema": "response_schema",
    },
    "huggingface": {"max_new_tokens": "max_tokens"},
    "ollama": {"num_predict": "max_tokens"},
    "load_balancer": {},
}

_ADAPTER_CLASSES = {
    "anthropic": AnthropicAdapter,
    "gemini": GeminiAdapter,
    "huggingface": HuggingFaceAdapter,
    "load_balancer": LoadBalancerAdapter,
    "ollama": OllamaAdapter,
    "openai": OpenAIAdapter,
}

_VALUES = {
    "stop": ["END"],
    "max_tokens": 64,
    "response_schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
}

_PAIRS = [
    (name, synonym, target)
    for name, aliases in sorted(_EXPECTED_ALIASES.items())
    for synonym, target in sorted(aliases.items())
]


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
def test_each_adapter_declares_its_provider_synonyms(name):
    aliases = _ADAPTER_CLASSES[name].provider_option_aliases
    assert dict(aliases) == _EXPECTED_ALIASES[name]
    for synonym in aliases:
        assert synonym in _ADAPTER_CLASSES[name].provider_option_names


@pytest.mark.parametrize("order", ["neutral-first", "synonym-first"])
@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
@pytest.mark.parametrize("name, synonym, target", _PAIRS)
def test_a_neutral_option_and_its_synonym_together_are_refused(
    name, synonym, target, entry, order
):
    adapter, sent = _ADAPTERS[name]()
    value = _VALUES[target]
    pairs = [(target, value), (synonym, value)]
    if order == "synonym-first":
        pairs.reverse()
    options = dict(pairs)
    messages = [Message.user("hi")]
    with pytest.raises(ConfigurationError) as info:
        if entry == "invoke":
            adapter.invoke(messages, **options)
        else:
            asyncio.run(adapter.ainvoke(messages, **options))
    text = str(info.value)
    assert f"'{target}'" in text and f"'{synonym}'" in text
    assert not sent()


def test_gemini_stop_sequences_past_the_limit_is_refused():
    adapter, sent = _ADAPTERS["gemini"]()
    with pytest.raises(ConfigurationError, match="at most 5 stop sequences"):
        asyncio.run(
            adapter.ainvoke([Message.user("hi")], stop_sequences=list("abcdef"))
        )
    assert not sent()


@pytest.mark.parametrize("name", ["anthropic", "gemini"])
@pytest.mark.parametrize("value", ["", [], ["A", ""], 5])
def test_a_malformed_stop_sequences_is_refused_like_stop(name, value):
    adapter, sent = _ADAPTERS[name]()
    with pytest.raises(ConfigurationError, match="stop_sequences"):
        asyncio.run(adapter.ainvoke([Message.user("hi")], stop_sequences=value))
    assert not sent()


def test_gemini_carries_a_synonym_alone_under_the_sdk_name():
    from tests.modules.mal.test_gemini_adapter import _make_adapter, _response

    adapter, client, _ = _make_adapter()
    client.aio.models.generate_content.return_value = _response()
    adapter.invoke([Message.user("u")], stop_sequences="END", max_output_tokens=9)
    config = client.aio.models.generate_content.call_args.kwargs["config"]
    assert config["stop_sequences"] == ["END"]
    assert config["max_output_tokens"] == 9


def test_huggingface_carries_max_new_tokens_alone():
    adapter, _ = _ADAPTERS["huggingface"]()
    generation = adapter._generation_kwargs({"max_new_tokens": 9})
    assert generation["max_new_tokens"] == 9
    assert adapter._generation_kwargs({"max_tokens": 7})["max_new_tokens"] == 7


def _anthropic_body(options, **kwargs):
    import httpx2
    from anthropic import AsyncAnthropic

    from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

    seen: dict = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content.decode())
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-opus-20240229",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    transport = httpx2.MockTransport(handler)
    async_client = AsyncAnthropic(
        api_key="sk-test", http_client=httpx2.AsyncClient(transport=transport)
    )
    with (
        patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
        patch(
            "fairlib.modules.mal.anthropic_adapter.AsyncAnthropic",
            return_value=async_client,
        ),
    ):
        adapter = AnthropicAdapter(api_key="sk-test")
        model = ChatModel(adapter, options=options)
        asyncio.run(asyncio.wait_for(model.ainvoke([Message.user("hi")], **kwargs), 5))
    return seen["body"]


def test_anthropic_carries_stop_sequences_alone():
    body = _anthropic_body(None, stop_sequences="END")
    assert body["stop_sequences"] == ["END"]


def test_anthropic_a_calls_stop_adds_to_a_construction_stop_sequences():
    # Each layer is carried under the API's name before the merge, so a
    # call's stop adds to a construction stop under either spelling: the
    # planner's boundary stop never erases a configured one.
    body = _anthropic_body({"stop_sequences": ["DEFAULT"]}, stop=["CALL"])
    assert body["stop_sequences"] == ["DEFAULT", "CALL"]
    body = _anthropic_body({"stop": ["DEFAULT"]}, stop_sequences=["CALL"])
    assert body["stop_sequences"] == ["DEFAULT", "CALL"]


def test_anthropic_construction_options_naming_both_are_refused():
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    with pytest.raises(ConfigurationError, match="stop_sequences"):
        _make_adapter(options={"stop": ["A"], "stop_sequences": ["B"]})


def test_ollama_construction_options_naming_both_are_refused():
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="num_predict"):
        OllamaAdapter(model_name="m", options={"max_tokens": 4, "num_predict": 8})


def _declaring(names, aliases):
    from tests.modules.planning.scripted_model import ReplyModel

    class _Declaring(ReplyModel):
        provider_option_names = names
        provider_option_aliases = aliases

    return _Declaring("ok")


def test_a_proxy_whose_wrapped_mapping_raises_is_refused_typed():
    from types import MappingProxyType

    class _Hostile(dict):
        def keys(self):
            raise RuntimeError("hostile keys")

        def items(self):
            raise RuntimeError("hostile items")

        def __iter__(self):
            raise RuntimeError("hostile iter")

    model = _declaring(
        frozenset({"stop_sequences"}),
        MappingProxyType(_Hostile({"stop_sequences": "stop"})),
    )
    with pytest.raises(ConfigurationError, match="provider_option_aliases"):
        model._checked_option_names({})


@pytest.mark.parametrize("value", ["", ["a"] * 3])
def test_a_huge_declared_stop_synonym_is_named_bounded(value):
    import dataclasses
    from types import MappingProxyType

    huge = "s" * 1_000_000
    model = _declaring(frozenset({huge}), MappingProxyType({huge: "stop"}))
    real = model.get_model_capabilities()
    type(model).get_model_capabilities = lambda self: dataclasses.replace(
        real, max_stop_sequences=2
    )
    with pytest.raises(ConfigurationError) as info:
        model._checked_option_names({huge: value})
    assert len(str(info.value)) < 1000
