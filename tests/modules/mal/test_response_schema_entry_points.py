# <NOT_REVIEWED>
"""response_schema on every entry point of every shipped adapter: invoke, ainvoke, stream and astream.

Each entry point re-reads a call's options, so each is held to the same
contract: the schema reaches the provider field in the adapter's dialect,
the call's ModelRequestEvent states its digest, a schema the dialect cannot
express is refused before any transport call, and OpenAI's streamed reply
drops the nulls its dialect added.
"""

import asyncio
import json
import threading
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.budget import cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelRequestEvent
from fairlib.core.message import Message
from tests.modules.mal.test_response_schema_per_adapter import (
    _EXPECTED_WIRE,
    _INEXPRESSIBLE,
    _SCHEMA,
    _SENT,
)

_MESSAGES = [Message.user("hi")]
_ENTRIES = ["invoke", "ainvoke", "stream", "astream"]


class _Recorded(RuntimeError):
    """What a recording transport raises once it has seen the request."""


def _recording(seen: List[Dict[str, Any]]) -> Callable[..., Any]:
    def record(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        raise _Recorded("recorded")

    return record


def _openai() -> Tuple[Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]]:
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    seen: List[Dict[str, Any]] = []
    mocks["async_client"].chat.completions.create.side_effect = _recording(seen)
    return adapter, seen, lambda kwargs: kwargs["response_format"]


def _anthropic() -> Tuple[Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]]:
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    seen: List[Dict[str, Any]] = []
    mocks["async_client"].messages.create.side_effect = _recording(seen)
    mocks["async_client"].messages.stream.side_effect = _recording(seen)
    return adapter, seen, lambda kwargs: kwargs["output_config"]


def _gemini() -> Tuple[Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]]:
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, client, _ = _make_adapter()
    seen: List[Dict[str, Any]] = []
    client.aio.models.generate_content.side_effect = _recording(seen)
    client.aio.models.generate_content_stream.side_effect = _recording(seen)

    def wire(kwargs: Dict[str, Any]) -> Any:
        config = kwargs["config"]
        return {
            "response_json_schema": config["response_json_schema"],
            "response_mime_type": config["response_mime_type"],
        }

    return adapter, seen, wire


class _OllamaClient:
    """A client double whose chat post and chat stream record the body and raise."""

    def __init__(self, seen: List[Dict[str, Any]]) -> None:
        self.seen = seen

    async def post(self, url: str, json: Any = None) -> Any:
        self.seen.append({"url": url, "body": json})
        raise _Recorded("recorded")

    def stream(self, method: str, url: str, json: Any = None, **kwargs: Any) -> Any:
        self.seen.append({"url": url, "body": json})
        raise _Recorded("recorded")


def _ollama() -> Tuple[Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]]:
    from tests.modules.mal.test_ollama_adapter import _make_adapter

    adapter, _ = _make_adapter()
    seen: List[Dict[str, Any]] = []
    adapter.client = _OllamaClient(seen)
    return adapter, seen, lambda kwargs: kwargs["body"]["format"]


def _load_balancer() -> Tuple[
    Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]
]:
    from tests.modules.mal.test_response_schema_per_adapter import (
        _load_balancer as built,
    )

    adapter, _, _ = built()
    seen: List[Dict[str, Any]] = []
    adapter._transport.post.side_effect = _recording(seen)
    return adapter, seen, lambda kwargs: kwargs["json"]["response_format"]


def _huggingface() -> Tuple[Any, List[Dict[str, Any]], Callable[[Dict[str, Any]], Any]]:
    from fairlib.modules.mal import huggingface_adapter
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    adapter, _ = _make_adapter()
    model = ChatModel(adapter)
    compiled: List[Any] = []
    seen: List[Dict[str, Any]] = []

    class _Compiler:
        def compile_json_schema(self, text: str, any_whitespace: bool = True) -> Any:
            compiled.append((json.loads(text), any_whitespace))
            return "compiled-grammar"

    def generation(*args: Any, **kwargs: Any) -> Any:
        seen.append({"compiled": compiled[-1], **kwargs})
        raise _Recorded("recorded")

    adapter._grammar_compiler = lambda: _Compiler()
    adapter.generator.side_effect = generation
    patchers = [
        patch.object(
            huggingface_adapter,
            "transformers",
            SimpleNamespace(LogitsProcessorList=list, StoppingCriteriaList=list),
        ),
        patch(
            "xgrammar.contrib.hf.LogitsProcessor", side_effect=lambda grammar: grammar
        ),
        patch.object(
            huggingface_adapter,
            "_start_stream_worker",
            side_effect=lambda model, inputs, generation_args, streamer: generation(
                **generation_args
            ),
        ),
    ]
    for patcher in patchers:
        patcher.start()
    model._patcher = SimpleNamespace(
        stop=lambda: [patcher.stop() for patcher in patchers]
    )
    return (
        model,
        seen,
        lambda kwargs: {
            "compiled": kwargs["compiled"],
            "processors": kwargs["logits_processor"],
        },
    )


_BUILDERS = {
    "openai": _openai,
    "anthropic": _anthropic,
    "gemini": _gemini,
    "ollama": _ollama,
    "load_balancer": _load_balancer,
    "huggingface": _huggingface,
}

_WIRE = {**_EXPECTED_WIRE, "ollama": _SENT}


def _call(adapter: Any, entry: str, **options: Any) -> None:
    """Drive one entry point to its transport; a transport failure ends the call.

    It runs on a thread of its own, so a call that never ends fails the test.
    """

    async def drain_async() -> None:
        async for _ in adapter.astream(_MESSAGES, **options):
            pass

    refused: List[ConfigurationError] = []

    def enter() -> None:
        try:
            if entry == "invoke":
                adapter.invoke(_MESSAGES, **options)
            elif entry == "ainvoke":
                asyncio.run(adapter.ainvoke(_MESSAGES, **options))
            elif entry == "stream":
                for _ in adapter.stream(_MESSAGES, **options):
                    pass
            else:
                asyncio.run(drain_async())
        except (_Recorded, DegradedResponse):
            pass
        except ConfigurationError as exc:
            refused.append(exc)

    worker = threading.Thread(target=enter, daemon=True)
    worker.start()
    worker.join(30)
    assert not worker.is_alive()
    if refused:
        raise refused[0]


@pytest.fixture
def built(request: Any) -> Any:
    made = _BUILDERS[request.param]()
    yield made
    patcher = getattr(made[0], "_patcher", None)
    if patcher is not None:
        patcher.stop()


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize("built", sorted(_BUILDERS), indirect=True)
def test_every_entry_point_carries_the_schema_in_the_dialect(built, entry, request):
    adapter, seen, wire = built
    name = request.node.callspec.params["built"]
    bus = AgentEventBus()
    requests: List[ModelRequestEvent] = []
    bus.subscribe(ModelRequestEvent, requests.append)
    adapter.bind_event_bus(bus)
    _call(adapter, entry, response_schema=_SCHEMA)
    assert seen, f"{name} {entry} reached no transport"
    assert wire(seen[-1]) == _WIRE[name]
    assert [event.response_schema_digest is not None for event in requests] == [True]


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize("built", sorted(_BUILDERS), indirect=True)
def test_every_entry_point_refuses_an_inexpressible_schema_before_the_transport(
    built, entry
):
    adapter, seen, _ = built
    with pytest.raises(ConfigurationError, match="cannot express the keyword 'x-note'"):
        _call(adapter, entry, response_schema=_INEXPRESSIBLE)
    assert seen == []


def _openai_chunks(texts: List[str]) -> List[Any]:
    def chunk(text: Any, finish: Any = None) -> Any:
        delta = SimpleNamespace(content=text, refusal=None)
        return SimpleNamespace(
            model="gpt-4o",
            usage=None,
            choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        )

    return [chunk(text) for text in texts] + [chunk(None, "stop")]


class _AsyncChunks:
    def __init__(self, chunks: List[Any]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self) -> "_AsyncChunks":
        return self

    async def __anext__(self) -> Any:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def _openai_streaming(chunks: List[Any]) -> Any:
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()

    async def create(**kwargs: Any) -> Any:
        return _AsyncChunks(chunks)

    mocks["async_client"].chat.completions.create.side_effect = create
    return adapter


def _streamed(adapter: Any, entry: str, schema: Dict[str, Any]) -> List[str]:
    if entry == "stream":
        return [
            m.text for m in adapter.stream(_MESSAGES, response_schema=schema) if m.text
        ]

    async def drain() -> List[str]:
        return [
            m.text
            async for m in adapter.astream(_MESSAGES, response_schema=schema)
            if m.text
        ]

    return asyncio.run(drain())


@pytest.mark.parametrize("entry", ["stream", "astream"])
def test_an_openai_stream_drops_the_null_its_dialect_added_in_one_joined_message(entry):
    parts = ['{"answer": ', '"a", "count"', ": null}"]
    adapter = _openai_streaming(_openai_chunks(parts))
    schema = {**_SCHEMA, "required": ["answer"]}
    chunks = _streamed(adapter, entry, schema)
    assert len(chunks) == 1
    assert json.loads(chunks[0]) == {"answer": "a"}


@pytest.mark.parametrize("entry", ["stream", "astream"])
def test_an_openai_stream_whose_schema_adds_no_null_passes_its_chunks_live(entry):
    parts = ['{"answer": ', '"a", "count"', ": 1}"]
    adapter = _openai_streaming(_openai_chunks(parts))
    assert _streamed(adapter, entry, _SCHEMA) == parts


def _openai_refusing(entry: str, usage: Any = None) -> Any:
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None, refusal="I cannot help with that."
                ),
                finish_reason="stop",
            )
        ],
        usage=usage,
        model="gpt-4o",
    )
    delta = SimpleNamespace(content=None, refusal="I cannot help with that.")
    chunk = SimpleNamespace(
        model="gpt-4o",
        usage=usage,
        choices=[SimpleNamespace(delta=delta, finish_reason="stop")],
    )
    if entry in ("invoke", "ainvoke"):

        async def create(**kwargs: Any) -> Any:
            return reply

    else:

        async def create(**kwargs: Any) -> Any:
            return _AsyncChunks([chunk])

    mocks["async_client"].chat.completions.create.side_effect = create
    return adapter


@pytest.mark.parametrize("entry", _ENTRIES)
def test_an_openai_refusal_is_a_typed_failure_carrying_its_text(entry):
    adapter = _openai_refusing(entry)

    async def drain() -> None:
        async for _ in adapter.astream(_MESSAGES, response_schema=_SCHEMA):
            pass

    with pytest.raises(DegradedResponse) as caught:
        if entry == "invoke":
            adapter.invoke(_MESSAGES, response_schema=_SCHEMA)
        elif entry == "ainvoke":
            asyncio.run(adapter.ainvoke(_MESSAGES, response_schema=_SCHEMA))
        elif entry == "stream":
            list(adapter.stream(_MESSAGES, response_schema=_SCHEMA))
        else:
            asyncio.run(drain())
    assert caught.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
    assert caught.value.raw_output == "I cannot help with that."
    assert "I cannot help with that." in str(caught.value)


def test_a_load_balancer_refusal_is_a_typed_failure_carrying_its_text():
    from tests.modules.mal.test_response_schema_per_adapter import (
        _load_balancer as built,
    )

    adapter, _, _ = built()
    try:
        reply = MagicMock(status_code=200)
        reply.json.return_value = {
            "choices": [{"message": {"content": None, "refusal": "No."}}]
        }
        adapter._transport.post.return_value = reply
        with pytest.raises(DegradedResponse) as caught:
            adapter.invoke(_MESSAGES, response_schema=_SCHEMA)
        assert caught.value.raw_output == "No."
        reply.json.return_value = {"choices": [{"message": {"content": None}}]}
        assert adapter.invoke(_MESSAGES).text == ""
    finally:
        adapter._patcher.stop()


def test_an_openai_reply_with_no_text_reads_as_the_empty_text():
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    mocks["async_client"].chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, refusal=None))],
        usage=None,
    )
    assert adapter.invoke(_MESSAGES).text == ""


@pytest.mark.parametrize("entry", ["stream", "astream"])
def test_the_null_removal_is_stated_by_an_event_naming_its_paths(entry):
    from fairlib.core.events import AddedNullsRemovedEvent

    parts = ['{"answer": ', '"a", "count"', ": null}"]
    adapter = _openai_streaming(_openai_chunks(parts))
    bus = AgentEventBus()
    removed: List[AddedNullsRemovedEvent] = []
    bus.subscribe(AddedNullsRemovedEvent, removed.append)
    adapter.bind_event_bus(bus)
    _streamed(adapter, entry, {**_SCHEMA, "required": ["answer"]})
    assert [(event.provider, event.paths) for event in removed] == [
        ("openai", ("#/count",))
    ]


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_the_null_removal_of_a_whole_reply_is_stated_by_the_same_event(entry):
    from fairlib.core.events import AddedNullsRemovedEvent
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    mocks["async_client"].chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"answer": "a", "count": null}', refusal=None
                )
            )
        ],
        usage=None,
    )
    bus = AgentEventBus()
    removed: List[AddedNullsRemovedEvent] = []
    bus.subscribe(AddedNullsRemovedEvent, removed.append)
    adapter.bind_event_bus(bus)
    schema = {**_SCHEMA, "required": ["answer"]}
    if entry == "invoke":
        reply = adapter.invoke(_MESSAGES, response_schema=schema)
    else:
        reply = asyncio.run(
            asyncio.wait_for(adapter.ainvoke(_MESSAGES, response_schema=schema), 5)
        )
    assert reply.text == '{"answer": "a"}'
    assert [(event.provider, event.paths) for event in removed] == [
        ("openai", ("#/count",))
    ]


def _bare_huggingface() -> Any:
    from tests.modules.mal.test_huggingface_adapter import _make_adapter

    adapter, _ = _make_adapter()
    return adapter


def test_a_huggingface_adapter_holds_no_grammar_compiler_until_a_constrained_call():
    assert _bare_huggingface()._compiler is None


def test_a_model_whose_vocabulary_size_cannot_be_read_is_refused():
    adapter = _bare_huggingface()
    adapter.model = SimpleNamespace(config=SimpleNamespace(vocab_size=None))
    with pytest.raises(ConfigurationError, match="cannot read the model's vocabulary"):
        adapter._grammar_compiler()


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (SimpleNamespace(vocab_size=32), 32),
        (
            SimpleNamespace(
                vocab_size=None,
                get_text_config=lambda: SimpleNamespace(vocab_size=64),
            ),
            64,
        ),
    ],
    ids=["config", "text-config"],
)
def test_the_vocabulary_size_is_read_from_the_model(config, expected):
    adapter = _bare_huggingface()
    adapter.model = SimpleNamespace(config=config)
    assert adapter._vocabulary_size() == expected


def test_a_grammar_backend_that_cannot_read_the_tokenizer_is_a_configuration_error():
    adapter = _bare_huggingface()
    adapter.model = SimpleNamespace(config=SimpleNamespace(vocab_size=32))
    with patch(
        "xgrammar.TokenizerInfo.from_huggingface", side_effect=RuntimeError("skew")
    ):
        with pytest.raises(ConfigurationError, match="could not build the grammar"):
            adapter._grammar_compiler()
    assert adapter._compiler is None


def test_a_logits_processor_that_cannot_load_is_a_configuration_error():
    import builtins

    adapter = _bare_huggingface()
    real_import = builtins.__import__

    def refusing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "xgrammar.contrib.hf":
            raise ImportError("version skew")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", refusing):
        with pytest.raises(ConfigurationError, match="could not load the grammar"):
            adapter._schema_processors(_SCHEMA)


# A billed reply the adapter refuses is charged: 1000 prompt tokens at 0.001
# and 50 completion tokens at 0.002 cost 1.1 USD.
_BILLED_USD = 1.1


def _billing_budget() -> Any:
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        session_usd_ceiling=100.0,
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002),
    )


def _openai_billed_usage() -> Any:
    return SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        total_tokens=1050,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )


def _consume_stream(adapter: Any) -> None:
    from fairlib.core.streaming import StreamSource, consume_model_stream

    asyncio.run(
        consume_model_stream(
            adapter,
            _MESSAGES,
            events=None,
            source=StreamSource.PLANNER,
            generation_options={"response_schema": _SCHEMA},
        )
    )


@pytest.mark.parametrize("entry", _ENTRIES)
def test_an_openai_refusal_carries_the_usage_of_the_billed_reply(entry):
    adapter = _openai_refusing(entry, usage=_openai_billed_usage())

    async def drain() -> None:
        async for _ in adapter.astream(_MESSAGES, response_schema=_SCHEMA):
            pass

    with pytest.raises(DegradedResponse) as caught:
        if entry == "invoke":
            adapter.invoke(_MESSAGES, response_schema=_SCHEMA)
        elif entry == "ainvoke":
            asyncio.run(adapter.ainvoke(_MESSAGES, response_schema=_SCHEMA))
        elif entry == "stream":
            list(adapter.stream(_MESSAGES, response_schema=_SCHEMA))
        else:
            asyncio.run(drain())
    usage = caught.value.usage
    assert (usage.prompt_tokens, usage.completion_tokens) == (1000, 50)


@pytest.mark.parametrize("entry", ["invoke", "ainvoke", "astream"])
def test_an_openai_refusal_is_charged_to_the_cost_budget_once(entry):
    from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome

    adapter = _openai_refusing(entry, usage=_openai_billed_usage())
    budget = _billing_budget()
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        invocations: List[ModelInvocationEvent] = []
        bus.subscribe(ModelInvocationEvent, invocations.append)
        adapter.bind_event_bus(bus)
        with pytest.raises(DegradedResponse) as caught:
            if entry == "invoke":
                adapter.invoke(_MESSAGES, response_schema=_SCHEMA)
            elif entry == "ainvoke":
                asyncio.run(adapter.ainvoke(_MESSAGES, response_schema=_SCHEMA))
            else:
                _consume_stream(adapter)
        assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
        assert budget.reserved_usd == 0.0
        if entry != "astream":
            assert [(e.outcome, e.usage, e.reserved_usd) for e in invocations] == [
                (ModelInvocationOutcome.FAILED, caught.value.usage, 0.0)
            ]


@pytest.mark.parametrize("entry", ["invoke", "astream"])
def test_a_load_balancer_refusal_is_charged_to_the_cost_budget_once(entry):
    from tests.modules.mal.test_response_schema_per_adapter import (
        _load_balancer as built,
    )

    adapter, _, _ = built()
    try:
        reply = MagicMock(status_code=200)
        reply.json.return_value = {
            "choices": [{"message": {"content": None, "refusal": "No."}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
        }
        adapter._transport.post.return_value = reply
        budget = _billing_budget()
        with cost_budget_scope(budget):
            with pytest.raises(DegradedResponse) as caught:
                if entry == "invoke":
                    adapter.invoke(_MESSAGES, response_schema=_SCHEMA)
                else:
                    _consume_stream(adapter)
            assert caught.value.usage.prompt_tokens == 1000
            assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
            assert budget.reserved_usd == 0.0
    finally:
        adapter._patcher.stop()


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_an_anthropic_reply_with_no_text_is_charged_to_the_cost_budget(entry):
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    response = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="...")],
        stop_reason="end_turn",
        model="claude",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
    )

    async def create(**kwargs: Any) -> Any:
        return response

    mocks["async_client"].messages.create.side_effect = create
    budget = _billing_budget()
    with cost_budget_scope(budget):
        with pytest.raises(DegradedResponse) as caught:
            if entry == "invoke":
                adapter.invoke(_MESSAGES)
            else:
                asyncio.run(adapter.ainvoke(_MESSAGES))
        assert caught.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
        assert caught.value.usage.prompt_tokens == 1000
        assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
        assert budget.reserved_usd == 0.0


def test_an_openai_failure_with_no_billed_reply_releases_uncharged():
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    mocks["async_client"].chat.completions.create.side_effect = _Recorded("down")
    budget = _billing_budget()
    with cost_budget_scope(budget):
        with pytest.raises(DegradedResponse) as caught:
            adapter.invoke(_MESSAGES)
        assert caught.value.usage is None
        assert budget.session_spent_usd == 0.0
        assert budget.reserved_usd == 0.0


def _raised_and_charged(adapter: Any, call: Callable[[Any], None]) -> Any:
    """The failure call raises on adapter with a bound budget, and the budget after."""
    budget = _billing_budget()
    with cost_budget_scope(budget):
        with pytest.raises(DegradedResponse) as caught:
            call(adapter)
        return caught.value, budget


def _one_shot(entry: str) -> Callable[[Any], None]:
    def call(adapter: Any) -> None:
        if entry == "invoke":
            adapter.invoke(_MESSAGES)
        else:
            asyncio.run(adapter.ainvoke(_MESSAGES))

    return call


def _assert_billed_once(failure: Any, budget: Any) -> None:
    assert failure.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
    assert (failure.usage.prompt_tokens, failure.usage.completion_tokens) == (1000, 50)
    assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
    assert budget.reserved_usd == 0.0


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_a_gemini_response_with_no_candidate_is_charged_to_the_cost_budget(entry):
    genai_types = pytest.importorskip("google.genai.types")
    from tests.modules.mal.test_gemini_adapter import _make_adapter

    adapter, client, _ = _make_adapter()
    blocked = genai_types.GenerateContentResponse(
        candidates=[],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, candidates_token_count=50
        ),
    )
    client.models.generate_content = MagicMock(return_value=blocked)

    async def generate(**kwargs: Any) -> Any:
        return blocked

    client.aio.models.generate_content = MagicMock(side_effect=generate)
    _assert_billed_once(*_raised_and_charged(adapter, _one_shot(entry)))


def _ollama_counting(body: Dict[str, Any], lines: List[Dict[str, Any]]) -> Any:
    from unittest.mock import AsyncMock

    from tests.modules.mal.test_ollama_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = body
    mocks["client"].post = AsyncMock(return_value=response)

    class _Stream:
        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *exc: Any) -> bool:
            return False

        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self) -> Any:
            for line in lines:
                yield json.dumps(line)

    mocks["client"].stream = MagicMock(side_effect=lambda *a, **k: _Stream())
    return adapter


_OLLAMA_COUNTS = {"prompt_eval_count": 1000, "eval_count": 50, "done": True}


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_an_ollama_body_whose_content_cannot_be_read_is_charged_to_the_cost_budget(
    entry,
):
    body = {"message": {"role": "assistant", "content": 5}, **_OLLAMA_COUNTS}
    adapter = _ollama_counting(body, [])
    _assert_billed_once(*_raised_and_charged(adapter, _one_shot(entry)))


def test_an_ollama_terminal_frame_whose_content_cannot_be_read_is_charged_once():
    lines = [
        {"message": {"content": "partial"}, "done": False},
        {"message": {"content": 5}, **_OLLAMA_COUNTS},
    ]
    adapter = _ollama_counting({}, lines)
    _assert_billed_once(*_raised_and_charged(adapter, _consume_stream))


def test_an_ollama_line_that_reports_no_counts_fails_uncharged():
    lines = [{"message": {"content": 5}, "done": False}]
    failure, budget = _raised_and_charged(_ollama_counting({}, lines), _consume_stream)
    assert failure.usage is None
    assert budget.session_spent_usd == 0.0
    assert budget.reserved_usd == 0.0


def test_a_load_balancer_response_with_no_choices_is_charged_to_the_cost_budget():
    from tests.modules.mal.test_response_schema_per_adapter import (
        _load_balancer as built,
    )

    adapter, _, _ = built()
    try:
        reply = MagicMock(status_code=200)
        reply.json.return_value = {
            "choices": [],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
        }
        adapter._transport.post.return_value = reply
        adapter._transport.post.side_effect = None
        _assert_billed_once(*_raised_and_charged(adapter, _one_shot("invoke")))
    finally:
        adapter._patcher.stop()


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
def test_an_openai_reply_with_no_choice_is_charged_to_the_cost_budget(entry):
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    reply = SimpleNamespace(choices=[], usage=_openai_billed_usage(), model="gpt-4o")

    async def create(**kwargs: Any) -> Any:
        return reply

    mocks["async_client"].chat.completions.create.side_effect = create
    _assert_billed_once(*_raised_and_charged(adapter, _one_shot(entry)))


_LB_USAGE = {"prompt_tokens": 1000, "completion_tokens": 50}

# Bodies whose choices or first message is not an object: each was read with
# .get or [0] and escaped as a raw AttributeError or KeyError.
_LB_UNREADABLE = {
    "choices_text": {"choices": "abc"},
    "choices_of_a_number": {"choices": [1]},
    "choices_object": {"choices": {"a": 1}},
    "message_text": {"choices": [{"message": "hi"}]},
    "message_list": {"choices": [{"message": []}]},
}


def _load_balancer_answering(body: Any) -> Any:
    """A load balancer adapter whose manager answers every chat request with body."""
    from tests.modules.mal.test_response_schema_per_adapter import (
        _load_balancer as built,
    )

    adapter, _, _ = built()
    reply = MagicMock(status_code=200)
    reply.json.return_value = body
    adapter._transport.post.return_value = reply
    adapter._transport.post.side_effect = None
    return adapter


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
@pytest.mark.parametrize("shape", sorted(_LB_UNREADABLE))
def test_a_load_balancer_choice_that_is_not_an_object_is_charged_to_the_cost_budget(
    shape, entry
):
    adapter = _load_balancer_answering({**_LB_UNREADABLE[shape], "usage": _LB_USAGE})
    try:
        failure, budget = _raised_and_charged(adapter, _one_shot(entry))
        _assert_billed_once(failure, budget)
        assert failure.provider == "load_balancer"
    finally:
        adapter._patcher.stop()


def test_a_load_balancer_failure_carries_the_body_cut_to_the_raw_output_bound():
    from fairlib.modules.mal.schema_dialects import RAW_OUTPUT_CHARS

    body = {"choices": [], "pad": "x" * 5_000_000, "usage": _LB_USAGE}
    adapter = _load_balancer_answering(body)
    try:
        failure, budget = _raised_and_charged(adapter, _one_shot("invoke"))
        _assert_billed_once(failure, budget)
        assert len(failure.raw_output) == RAW_OUTPUT_CHARS
        assert failure.raw_output.endswith("...")
    finally:
        adapter._patcher.stop()


@pytest.mark.parametrize("choice", [{}, {"message": None}])
def test_a_load_balancer_choice_with_no_message_reads_as_the_empty_reply(choice):
    adapter = _load_balancer_answering({"choices": [choice], "usage": _LB_USAGE})
    try:
        budget = _billing_budget()
        with cost_budget_scope(budget):
            reply = adapter.invoke(_MESSAGES)
            assert reply.text == ""
            assert (reply.usage.prompt_tokens, reply.usage.completion_tokens) == (
                1000,
                50,
            )
            assert budget.session_spent_usd == pytest.approx(_BILLED_USD)
    finally:
        adapter._patcher.stop()


# Replies the SDK keeps as the body sent them: a choices field that is not a
# list, a choice that is not an object, and a message with no content field.
_OPENAI_UNREADABLE = {
    "choices_text": "abc",
    "choices_object": {"a": 1},
    "choice_of_a_number": [1],
    "choice_with_no_message_field": [SimpleNamespace()],
    "message_text": [SimpleNamespace(message="hi")],
    "message_list": [SimpleNamespace(message=[])],
}


def _openai_answering(choices: Any) -> Any:
    from tests.modules.mal.test_openai_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    reply = SimpleNamespace(
        choices=choices, usage=_openai_billed_usage(), model="gpt-4o"
    )

    async def create(**kwargs: Any) -> Any:
        return reply

    mocks["async_client"].chat.completions.create.side_effect = create
    return adapter


@pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
@pytest.mark.parametrize("shape", sorted(_OPENAI_UNREADABLE))
def test_an_openai_choice_that_cannot_be_read_is_charged_to_the_cost_budget(
    shape, entry
):
    adapter = _openai_answering(_OPENAI_UNREADABLE[shape])
    failure, budget = _raised_and_charged(adapter, _one_shot(entry))
    _assert_billed_once(failure, budget)
    assert failure.provider == "openai"


def test_an_openai_choice_whose_message_is_null_reads_as_the_empty_reply():
    adapter = _openai_answering([SimpleNamespace(message=None)])
    budget = _billing_budget()
    with cost_budget_scope(budget):
        reply = adapter.invoke(_MESSAGES)
        assert reply.text == ""
        assert reply.usage.prompt_tokens == 1000
        assert budget.session_spent_usd == pytest.approx(_BILLED_USD)


def test_an_anthropic_failure_carries_the_reply_cut_to_the_raw_output_bound():
    from fairlib.modules.mal.schema_dialects import RAW_OUTPUT_CHARS
    from tests.modules.mal.test_anthropic_adapter import _make_adapter

    adapter, mocks = _make_adapter()
    mocks["async_client"].messages.create = AsyncMock()
    mocks["async_client"].messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="x" * 5_000_000)],
        stop_reason="end_turn",
        model="claude",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
    )
    with pytest.raises(DegradedResponse) as caught:
        adapter.invoke(_MESSAGES)
    assert len(caught.value.raw_output) == RAW_OUTPUT_CHARS
    assert caught.value.raw_output.endswith("...")
