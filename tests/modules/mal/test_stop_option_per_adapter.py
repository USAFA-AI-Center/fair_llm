"""The stop option on every shipped adapter: its shape, its count and its wire form.

A malformed stop value and a stop list longer than the model's declared
max_stop_sequences are refused with ConfigurationError before any transport
call; a single stop string reaches the provider as a one-entry list.
"""

import asyncio
from typing import Any, Callable, Tuple
from unittest.mock import MagicMock, patch

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.message import Message

_Factory = Callable[[], Tuple[Any, Callable[[], bool]]]


def _openai():
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    return adapter, lambda: bool(
        mocks["async_client"].chat.completions.create.called
        or mocks["sync_client"].chat.completions.create.called
    )


def _anthropic():
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    return adapter, lambda: bool(
        mocks["async_client"].messages.create.called
        or mocks["sync_client"].messages.create.called
    )


def _gemini():
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, client, _ = _make_adapter()
    return adapter, lambda: bool(
        client.models.generate_content.called
        or client.aio.models.generate_content.called
    )


def _huggingface():
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    return adapter, lambda: bool(mocks["generator"].called)


def _ollama():
    from tests.modules.mal.test_ollama_adapter import _ALL_SIGNALS, _show_adapter

    adapter, client = _show_adapter(_ALL_SIGNALS)
    return adapter, lambda: bool(client.posts)


def _load_balancer():
    import requests as real_requests

    module = "fairlib.modules.mal.load_balancer_adapter"
    with patch(f"{module}.requests") as mock_requests:
        mock_requests.exceptions = real_requests.exceptions
        validate = MagicMock()
        validate.json.return_value = {"supported_models": ["m"]}
        mock_requests.get.return_value = validate
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="m",
            port=8123,
            preload_model=False,
            verbose=False,
            generation_options={"max_tokens", "stop"},
        )
    return adapter, lambda: bool(mock_requests.post.called)


_ADAPTERS = {
    "openai": _openai,
    "anthropic": _anthropic,
    "gemini": _gemini,
    "huggingface": _huggingface,
    "ollama": _ollama,
    "load_balancer": _load_balancer,
}


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
@pytest.mark.parametrize(
    "stop",
    ["", [], [""], ["A", ""], 5, ["A", 5], {"A"}],
    ids=[
        "empty-str",
        "empty-list",
        "empty-entry",
        "one-empty",
        "int",
        "int-entry",
        "set",
    ],
)
def test_a_malformed_stop_is_refused_before_the_transport(name, stop):
    adapter, sent = _ADAPTERS[name]()
    assert "stop" in adapter.get_model_capabilities().generation_options
    with pytest.raises(ConfigurationError, match="refuses the stop option"):
        asyncio.run(adapter.ainvoke([Message(role="user", content="hi")], stop=stop))
    assert not sent()


_DECLARED_LIMITS = {
    "openai": 4,
    "gemini": 5,
    "anthropic": None,
    "huggingface": None,
    "ollama": None,
    "load_balancer": None,
}


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
def test_each_adapter_declares_its_provider_s_stop_limit(name):
    adapter, _ = _ADAPTERS[name]()
    assert adapter.get_model_capabilities().max_stop_sequences == _DECLARED_LIMITS[name]


@pytest.mark.parametrize("name", ["openai", "gemini"])
@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_a_stop_list_past_the_declared_limit_is_refused_before_the_transport(
    name, entry
):
    adapter, sent = _ADAPTERS[name]()
    limit = _DECLARED_LIMITS[name]
    stops = [f"S{index}" for index in range(limit + 1)]
    messages = [Message(role="user", content="hi")]
    with pytest.raises(ConfigurationError, match=f"at most {limit} stop sequences"):
        if entry == "invoke":
            adapter.invoke(messages, stop=stops)
        else:
            asyncio.run(adapter.ainvoke(messages, stop=stops))
    assert not sent()


def test_a_single_stop_string_reaches_anthropic_as_a_one_entry_list():
    import json

    import httpx2
    from anthropic import Anthropic, AsyncAnthropic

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
    sync_client = Anthropic(
        api_key="sk-test", http_client=httpx2.Client(transport=transport)
    )
    async_client = AsyncAnthropic(
        api_key="sk-test", http_client=httpx2.AsyncClient(transport=transport)
    )
    with (
        patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
        patch(
            "fairlib.modules.mal.anthropic_adapter.Anthropic", return_value=sync_client
        ),
        patch(
            "fairlib.modules.mal.anthropic_adapter.AsyncAnthropic",
            return_value=async_client,
        ),
    ):
        adapter = AnthropicAdapter(api_key="sk-test")
        adapter.sync_client = sync_client
        adapter.async_client = async_client
        asyncio.run(adapter.ainvoke([Message(role="user", content="hi")], stop="END"))
    assert seen["body"]["stop_sequences"] == ["END"]


def test_a_single_stop_string_reaches_gemini_as_a_one_entry_list():
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, _, _ = _make_adapter()
    request = adapter._request([Message(role="user", content="u")], {"stop": "END"})
    assert request["config"].stop_sequences == ["END"]


# A call's stop sequences add to the model's configured ones: the layers
# combine in order (construction, then the run's, then the call's), each
# sequence kept once at its first position, and the merged list is what
# counts against max_stop_sequences.

_BOUNDARY = "\nObservation:"


def _sent_openai(construction, call):
    from fairlib.core.errors import DegradedResponse
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter(options={"stop": construction})
    create = mocks["sync_client"].chat.completions.create
    create.side_effect = RuntimeError("recorded")
    with pytest.raises(DegradedResponse):
        adapter.invoke([Message(role="user", content="hi")], **call)
    return create.call_args.kwargs.get("stop")


def _sent_anthropic(construction, call):
    from tests.modules.mal.test_provider_option_aliases import _anthropic_body

    return _anthropic_body({"stop_sequences": construction}, **call).get(
        "stop_sequences"
    )


def _sent_gemini(construction, call):
    from fairlib.core.errors import DegradedResponse
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, client, _ = _make_adapter(options={"stop": construction})
    client.models.generate_content.side_effect = RuntimeError("recorded")
    with pytest.raises(DegradedResponse):
        adapter.invoke([Message(role="user", content="hi")], **call)
    return client.models.generate_content.call_args.kwargs["config"].stop_sequences


def _sent_huggingface(construction, call):
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    adapter, _ = _make_adapter(stop=construction)
    seen = {}

    def recording(tokenizer, stops):
        seen["stops"] = list(stops)
        return lambda **kwargs: False

    with patch("fairlib.modules.mal.huggingface_adapter._StopStrings", recording):
        adapter.invoke([Message(role="user", content="hi")], **call)
    return seen.get("stops")


def _sent_ollama(construction, call):
    from tests.modules.mal.test_ollama_adapter import _ALL_SIGNALS, _show_adapter

    adapter, client = _show_adapter(_ALL_SIGNALS, options={"stop": construction})
    asyncio.run(adapter.ainvoke([Message(role="user", content="hi")], **call))
    (chat,) = [body for url, body in client.posts if url.endswith("/api/chat")]
    return chat["options"].get("stop")


def _sent_load_balancer(construction, call):
    import requests as real_requests

    module = "fairlib.modules.mal.load_balancer_adapter"
    with patch(f"{module}.requests") as mock_requests:
        mock_requests.exceptions = real_requests.exceptions
        validate = MagicMock()
        validate.json.return_value = {"supported_models": ["m"]}
        mock_requests.get.return_value = validate
        reply = MagicMock()
        reply.status_code = 200
        reply.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        mock_requests.post.return_value = reply
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="m",
            port=8123,
            preload_model=False,
            verbose=False,
            generation_options={"max_tokens", "stop"},
            options={"stop": construction},
        )
        adapter.invoke([Message(role="user", content="hi")], **call)
        return mock_requests.post.call_args.kwargs["json"].get("stop")


_SENT = {
    "openai": _sent_openai,
    "anthropic": _sent_anthropic,
    "gemini": _sent_gemini,
    "huggingface": _sent_huggingface,
    "ollama": _sent_ollama,
    "load_balancer": _sent_load_balancer,
}


@pytest.mark.parametrize("name", sorted(_SENT))
def test_a_calls_stop_adds_to_the_construction_stop(name):
    sent = _SENT[name](["END"], {"stop": [_BOUNDARY]})
    assert sent == ["END", _BOUNDARY]


@pytest.mark.parametrize("name", sorted(_SENT))
def test_single_stop_strings_on_both_layers_add_up(name):
    sent = _SENT[name]("END", {"stop": _BOUNDARY})
    assert sent == ["END", _BOUNDARY]


@pytest.mark.parametrize("name", sorted(_SENT))
def test_stops_on_both_layers_are_kept_once_at_their_first_position(name):
    sent = _SENT[name](["A", "B"], {"stop": ["B", "C", "A"]})
    assert sent == ["A", "B", "C"]


@pytest.mark.parametrize("name", sorted(_SENT))
def test_the_construction_stop_rides_a_call_without_one(name):
    assert _SENT[name](["END"], {}) == ["END"]


@pytest.mark.parametrize("name", sorted(_SENT))
def test_construction_run_and_call_stops_combine_in_that_order(name):
    from fairlib.core.generation_options import generation_options_scope

    with generation_options_scope({"stop": ["RUN", "END"]}):
        sent = _SENT[name](["END"], {"stop": ["CALL", "RUN"]})
    assert sent == ["END", "RUN", "CALL"]


@pytest.mark.parametrize("name", ["openai", "gemini"])
@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_construction_stops_count_against_the_limit_with_the_calls(name, entry):
    limit = _DECLARED_LIMITS[name]
    construction = [f"S{index}" for index in range(limit)]
    if name == "openai":
        from tests.modules.mal.test_openai_adapter import _make_adapter

        adapter, mocks = _make_adapter(options={"stop": construction})
        create = mocks["sync_client"].chat.completions.create
        acreate = mocks["async_client"].chat.completions.create
        sent = lambda: create.called or acreate.called  # noqa: E731
    else:
        from tests.modules.mal.test_gemini_adapter import _make_adapter

        adapter, client, _ = _make_adapter(options={"stop": construction})
        sent = lambda: bool(  # noqa: E731
            client.models.generate_content.called
            or client.aio.models.generate_content.called
        )
    messages = [Message(role="user", content="hi")]
    with pytest.raises(ConfigurationError, match=f"at most {limit} stop sequences"):
        if entry == "invoke":
            adapter.invoke(messages, stop=[_BOUNDARY])
        else:
            asyncio.run(adapter.ainvoke(messages, stop=[_BOUNDARY]))
    assert not sent()


def test_a_repeated_stop_does_not_count_twice_against_the_limit():
    sent = _sent_openai(["A", "B", "C", "D"], {"stop": ["D", "A"]})
    assert sent == ["A", "B", "C", "D"]


def test_a_planner_run_on_openai_with_four_construction_stops_is_refused_typed():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_openai_adapter import _make_adapter
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    adapter, mocks = _make_adapter(options={"stop": ["A", "B", "C", "D"]})
    planner = SimpleReActPlanner(adapter, _registry(1), constrained_decoding=False)
    with pytest.raises(ConfigurationError, match="at most 4 stop sequences"):
        asyncio.run(planner.aplan(HISTORY, "q"))
    assert not mocks["async_client"].chat.completions.create.called
    assert not mocks["sync_client"].chat.completions.create.called


def test_a_planner_run_on_a_model_with_a_construction_stop_keeps_it():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_ollama_adapter import (
        _ALL_SIGNALS,
        _RoutingClient,
        _show_adapter,
        _ShowReply,
    )
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    class _FinalAnswer(_RoutingClient):
        async def post(self, url, json=None):
            if url.endswith("/api/chat"):
                self.posts.append((url, json))
                content = 'Thought: t\nAction:\ntool_name: final_answer\ntool_input: {"text": "d"}'
                return _ShowReply(
                    {"message": {"role": "assistant", "content": content}}
                )
            return await super().post(url, json=json)

    adapter, _ = _show_adapter(_ALL_SIGNALS, options={"stop": ["END"]})
    client = _FinalAnswer(_ALL_SIGNALS)
    adapter.client = client
    planner = SimpleReActPlanner(adapter, _registry(1), constrained_decoding=False)
    asyncio.run(planner.aplan(HISTORY, "q"))
    (chat,) = [body for url, body in client.posts if url.endswith("/api/chat")]
    assert chat["options"]["stop"] == ["END", _BOUNDARY]


# A constructor keyword that becomes a generation default passes the same
# option rule as an options entry, at construction.


@pytest.mark.parametrize("stop", ["", 5, ["a", 3], [], ["a", ""]])
def test_a_malformed_huggingface_stop_keyword_is_refused_at_construction(stop):
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    with pytest.raises(ConfigurationError, match="refuses the stop option"):
        _make_adapter(stop=stop)


@pytest.mark.parametrize("stop", ["", 5, ["a", 3]])
def test_a_malformed_load_balancer_stop_keyword_is_refused_at_construction(stop):
    import requests as real_requests

    module = "fairlib.modules.mal.load_balancer_adapter"
    with patch(f"{module}.requests") as mock_requests:
        mock_requests.exceptions = real_requests.exceptions
        validate = MagicMock()
        validate.json.return_value = {"supported_models": ["m"]}
        mock_requests.get.return_value = validate
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with pytest.raises(ConfigurationError, match="refuses the stop option"):
            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                port=8123,
                preload_model=False,
                verbose=False,
                generation_options={"max_tokens", "stop"},
                stop=stop,
            )


def test_a_huggingface_stop_keyword_past_a_declared_limit_is_refused():
    from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    real = HuggingFaceAdapter.get_model_capabilities

    def limited(self):
        import dataclasses

        return dataclasses.replace(real(self), max_stop_sequences=1)

    with patch.object(HuggingFaceAdapter, "get_model_capabilities", limited):
        with pytest.raises(ConfigurationError, match="at most 1 stop sequence"):
            _make_adapter(stop=["a", "b"])


# A long stop list is refused in time linear in its length: the merge keeps
# each sequence once without rescanning the list it has built so far.

_LONG_RUN_STOPS = [f"s{index}" for index in range(100_000)]


def test_a_long_run_stop_list_and_a_call_stop_are_refused_quickly_on_openai():
    import time

    from fairlib.core.generation_options import generation_options_scope
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    started = time.monotonic()
    with generation_options_scope({"stop": _LONG_RUN_STOPS}):
        with pytest.raises(ConfigurationError, match="at most 4 stop sequences"):
            adapter.invoke([Message(role="user", content="hi")], stop=["z"])
    assert time.monotonic() - started < 1.0
    assert not mocks["sync_client"].chat.completions.create.called


def test_a_long_run_stop_list_is_refused_quickly_through_the_planner():
    import time

    from fairlib.core.generation_options import generation_options_scope
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_openai_adapter import _make_adapter
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    adapter, mocks = _make_adapter()
    planner = SimpleReActPlanner(adapter, _registry(1), constrained_decoding=False)
    started = time.monotonic()
    with generation_options_scope({"stop": _LONG_RUN_STOPS}):
        with pytest.raises(ConfigurationError, match="at most 4 stop sequences"):
            asyncio.run(planner.aplan(HISTORY, "q"))
    assert time.monotonic() - started < 1.0
    assert not mocks["async_client"].chat.completions.create.called


# The constrained counterparts: a planner call that carries the action schema
# adds no boundary stop, so only the stops the run and the model configure
# count against a limit.

_CONSTRAINED_FINAL = (
    '{"thought": "t", "action": {"tool_name": "final_answer", '
    '"tool_input": {"text": "d"}}}'
)


def _openai_reply(content: str) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


def test_a_constrained_planner_call_on_openai_keeps_four_construction_stops():
    from unittest.mock import AsyncMock

    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_openai_adapter import _make_adapter
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    adapter, mocks = _make_adapter(options={"stop": ["A", "B", "C", "D"]})
    create = AsyncMock(return_value=_openai_reply(_CONSTRAINED_FINAL))
    mocks["async_client"].chat.completions.create = create
    step = asyncio.run(SimpleReActPlanner(adapter, _registry(1)).aplan(HISTORY, "q"))
    assert step.text == "d"
    sent = create.await_args.kwargs
    assert sent["stop"] == ["A", "B", "C", "D"]
    assert sent["response_format"]["type"] == "json_schema"


def test_a_constrained_planner_call_on_ollama_sends_format_and_no_boundary():
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_ollama_adapter import (
        _ALL_SIGNALS,
        _RoutingClient,
        _show_adapter,
        _ShowReply,
    )
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    class _FinalAnswer(_RoutingClient):
        async def post(self, url, json=None):
            if url.endswith("/api/chat"):
                self.posts.append((url, json))
                return _ShowReply(
                    {"message": {"role": "assistant", "content": _CONSTRAINED_FINAL}}
                )
            return await super().post(url, json=json)

    adapter, _ = _show_adapter(_ALL_SIGNALS, options={"stop": ["END"]})
    client = _FinalAnswer(_ALL_SIGNALS)
    adapter.client = client
    step = asyncio.run(SimpleReActPlanner(adapter, _registry(1)).aplan(HISTORY, "q"))
    assert step.text == "d"
    (chat,) = [body for url, body in client.posts if url.endswith("/api/chat")]
    assert chat["options"]["stop"] == ["END"]
    assert chat["format"]["required"] == ["thought", "action"]


def test_a_long_run_stop_list_is_refused_quickly_on_a_constrained_planner_call():
    import time

    from fairlib.core.generation_options import generation_options_scope
    from fairlib.modules.planning.simple_react_planner import SimpleReActPlanner
    from tests.modules.mal.test_openai_adapter import _make_adapter
    from tests.modules.planning.test_base_text_planner import HISTORY, _registry

    adapter, mocks = _make_adapter()
    planner = SimpleReActPlanner(adapter, _registry(1))
    assert planner._call_path().constrained
    started = time.monotonic()
    with generation_options_scope({"stop": _LONG_RUN_STOPS}):
        with pytest.raises(ConfigurationError, match="at most 4 stop sequences"):
            asyncio.run(planner.aplan(HISTORY, "q"))
    assert time.monotonic() - started < 1.0
    assert not mocks["async_client"].chat.completions.create.called
