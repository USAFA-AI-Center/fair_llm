# <NOT_REVIEWED>
# test_anthropic_adapter.py

"""
Unit tests for the Anthropic adapter.
All tests mock the Anthropic client - no real API calls needed.
Requires the 'anthropic' package to be installed (optional dependency).
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Skip the entire module if the anthropic SDK is not installed.
# The adapter guards this with try/except ImportError, so Anthropic and
# AsyncAnthropic won't exist as module-level names to patch against.
pytest.importorskip("anthropic", reason="anthropic SDK not installed")

from fairlib.core.budget import cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    Message,
    TextBlock,
)
from fairlib.core.model_events import ModelRequest
from tests.fake_adapter import collected

# ---------------------------------------------------------------------------
# Helper to build a mock adapter
# ---------------------------------------------------------------------------


def _text_block(text: str) -> MagicMock:
    return MagicMock(type="text", text=text)


def _thinking_block() -> MagicMock:
    return MagicMock(type="thinking", thinking="")


def _make_adapter(
    api_key="test-key",
    model_name="claude-3-opus-20240229",
    options=None,
    timeout=None,
    **kwargs,
):
    """A ChatModel over an AnthropicAdapter whose async client is mocked."""
    with (
        patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
        patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic") as mock_async_cls,
    ):
        mock_async_client = MagicMock()
        mock_async_cls.return_value = mock_async_client

        from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

        adapter = AnthropicAdapter(api_key=api_key, model_name=model_name, **kwargs)

        return ChatModel(adapter, options=options, timeout=timeout), {
            "adapter": adapter,
            "async_client": mock_async_client,
        }


def _prepared(mocks, messages, **request):
    """The system prompt and message list prepare gives for messages."""
    prepared = mocks["adapter"].prepare(
        ModelRequest(tuple(messages), **request), stream=False
    )
    arguments = prepared.payload["request"]
    return arguments["system"], arguments["messages"]


# TestConstructor


class TestConstructor:
    def test_import_error_without_anthropic(self):
        with patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", False):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            with pytest.raises(ImportError, match="anthropic"):
                AnthropicAdapter(api_key="key")

    def test_missing_api_key_raises(self):
        with (
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"),
            patch.dict("os.environ", {}, clear=True),
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            with pytest.raises(AdapterError, match="API key"):
                AnthropicAdapter(api_key=None)

    def test_api_key_from_env(self):
        with (
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "env-key"}, clear=False),
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic") as mock_async,
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            AnthropicAdapter()
            assert mock_async.call_args.kwargs["api_key"] == "env-key"

    def test_model_name_stored(self):
        _, mocks = _make_adapter(model_name="claude-3-haiku-20240307")
        assert mocks["adapter"].model_name == "claude-3-haiku-20240307"

    def test_default_model_is_current_opus(self):
        with (
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"),
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            assert AnthropicAdapter(api_key="test-key").model_name == "claude-opus-4-8"


# TestPrepareMessages


class TestPrepareMessages:
    def test_extracts_system_prompt(self):
        _, mocks = _make_adapter()
        msgs = [
            Message.system("Be concise."),
            Message.user("Hello"),
        ]
        system_prompt, anthropic_msgs = _prepared(mocks, msgs)
        assert system_prompt == "Be concise."
        assert len(anthropic_msgs) == 1
        assert anthropic_msgs[0] == {"role": "user", "content": "Hello"}

    def test_no_system_prompt(self):
        _, mocks = _make_adapter()
        msgs = [Message.user("Hello")]
        system_prompt, anthropic_msgs = _prepared(mocks, msgs)
        assert system_prompt == ""
        assert len(anthropic_msgs) == 1

    def test_multiple_messages(self):
        _, mocks = _make_adapter()
        msgs = [
            Message.system("System"),
            Message.user("Q1"),
            Message.assistant("A1"),
            Message.user("Q2"),
        ]
        system_prompt, anthropic_msgs = _prepared(mocks, msgs)
        assert system_prompt == "System"
        assert len(anthropic_msgs) == 3
        assert [m["role"] for m in anthropic_msgs] == ["user", "assistant", "user"]

    def test_empty_messages(self):
        _, mocks = _make_adapter()
        system_prompt, anthropic_msgs = _prepared(mocks, [])
        assert system_prompt == ""
        assert anthropic_msgs == []

    def test_anthropic_carries_a_leading_system_run(self):
        _, mocks = _make_adapter()
        system_prompt, anthropic_msgs = _prepared(
            mocks,
            [
                Message.system("Sys-A"),
                Message.system("Sys-B"),
                Message.user("U"),
            ],
        )
        assert system_prompt == "Sys-A\n\nSys-B"
        assert anthropic_msgs == [{"role": "user", "content": "U"}]

    def test_a_late_system_message_is_refused_never_hoisted(self):
        from fairlib.core.errors import ConfigurationError

        adapter, mocks = _make_adapter()
        msgs = [
            Message.system("S"),
            Message.user("U"),
            Message.assistant("A"),
            Message.system("Observation: 5"),
        ]
        with pytest.raises(
            ConfigurationError, match="AnthropicAdapter refused message 3"
        ):
            asyncio.run(adapter.ainvoke(msgs))
        assert not mocks["async_client"].messages.create.called

    @pytest.mark.parametrize("tool_call_id", ["c1", None])
    def test_a_tool_message_is_refused(self, tool_call_id):
        from fairlib.core.errors import ConfigurationError

        adapter, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="tool_results"):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message.user("q"),
                        Message.tool_result(tool_call_id, "r"),
                    ]
                )
            )


# TestAInvoke


class TestAInvoke:
    def test_constructor_defaults_apply_and_call_options_override(self):
        adapter, mocks = _make_adapter(options={"temperature": 0.2, "max_tokens": 64})
        response = MagicMock()
        response.content = [_text_block("ok")]
        mocks["async_client"].messages.create = AsyncMock(return_value=response)

        asyncio.run(adapter.ainvoke([Message.user("hi")], temperature=0.4))

        call = mocks["async_client"].messages.create.call_args.kwargs
        assert call["extra_body"]["temperature"] == 0.4
        assert call["max_tokens"] == 64

    def test_ainvoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("Claude says hi")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.text == "Claude says hi"

    def test_ainvoke_passes_system_prompt_separately(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("reply")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(
            adapter.ainvoke(
                [
                    Message.system("Be brief."),
                    Message.user("hi"),
                ]
            )
        )
        call_kwargs = mocks["async_client"].messages.create.call_args.kwargs
        assert call_kwargs["system"] == "Be brief."
        assert len(call_kwargs["messages"]) == 1

    def test_ainvoke_default_max_tokens(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("reply")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(adapter.ainvoke([Message.user("hi")]))
        call_kwargs = mocks["async_client"].messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 2048

    def test_ainvoke_skips_leading_thinking_block(self):
        """Claude 5 replies lead with thinking; take the following text."""
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_thinking_block(), _text_block("pong")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message.user("ping")]))
        assert result.text == "pong"

    def test_ainvoke_joins_multiple_text_blocks(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [
            _thinking_block(),
            _text_block("hello"),
            _text_block(" world"),
        ]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert result.text == "hello world"

    def test_ainvoke_thinking_only_is_malformed(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_thinking_block()]
        mock_response.stop_reason = "max_tokens"
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
        assert "stop_reason='max_tokens'" in str(ei.value)

    def test_ainvoke_empty_content_is_malformed(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = []
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_ainvoke_on_api_error(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].messages.create = AsyncMock(
            side_effect=Exception("API error")
        )

        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert caught.value.provider == "anthropic"


# TestInvoke


class TestAWholeReply:
    def test_ainvoke_runs_the_async_client_to_its_end(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("sync reply")]
        mock_response.usage = MagicMock(input_tokens=4, output_tokens=2)
        mock_response.stop_reason = "end_turn"
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)
        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert result.text == "sync reply"
        assert mocks["async_client"].messages.create.call_count == 1

    def test_stream_runs_the_async_client_and_ends_with_the_usage(self):
        adapter, mocks = _make_adapter()

        async def text_stream():
            yield "sync "
            yield "stream"

        stream_cm = MagicMock()
        stream_obj = MagicMock()
        stream_obj.text_stream = text_stream()
        stream_obj.get_final_message = AsyncMock(return_value=_final_message())
        stream_cm.__aenter__ = AsyncMock(return_value=stream_obj)
        stream_cm.__aexit__ = AsyncMock(return_value=False)
        mocks["async_client"].messages.stream = MagicMock(return_value=stream_cm)
        chunks = collected(adapter.astream([Message.user("hi")]))
        assert [c.text for c in chunks] == ["sync ", "stream", ""]
        assert chunks[-1].usage.completion_tokens == 3


# TestAStream


class TestAStream:
    def test_astream_yields_chunks(self):
        adapter, mocks = _make_adapter()

        async def mock_text_stream():
            for chunk in ["Hello", " from", " Claude"]:
                yield chunk

        mock_stream_cm = MagicMock()
        mock_stream_obj = MagicMock()
        mock_stream_obj.text_stream = mock_text_stream()

        # The stream path uses: async with client.messages.stream(...) as stream
        mock_stream_cm.__aenter__ = AsyncMock(return_value=mock_stream_obj)
        mock_stream_cm.__aexit__ = AsyncMock(return_value=False)
        mock_stream_obj.get_final_message = AsyncMock(return_value=_final_message())
        mocks["async_client"].messages.stream.return_value = mock_stream_cm

        results = asyncio.run(_collect_astream(adapter, [Message.user("hi")]))
        assert [m.text for m in results] == ["Hello", " from", " Claude", ""]
        assert all(m.role == "assistant" for m in results)
        assert all(m.usage is None for m in results[:-1])
        usage = results[-1].usage
        assert (usage.prompt_tokens, usage.completion_tokens) == (7, 3)
        assert usage.done_reason is DoneReason.STOP

    def test_astream_routes_temperature_via_extra_body(self):
        """astream must use the same SDK 1.x extra_body sampling path as ainvoke."""
        adapter, mocks = _make_adapter()

        async def mock_text_stream():
            yield "ok"

        mock_stream_cm = MagicMock()
        mock_stream_obj = MagicMock()
        mock_stream_obj.text_stream = mock_text_stream()
        mock_stream_cm.__aenter__ = AsyncMock(return_value=mock_stream_obj)
        mock_stream_cm.__aexit__ = AsyncMock(return_value=False)
        mock_stream_obj.get_final_message = AsyncMock(return_value=_final_message())
        mocks["async_client"].messages.stream.return_value = mock_stream_cm

        results = asyncio.run(
            _collect_astream(adapter, [Message.user("hi")], temperature=0.3)
        )
        assert [m.text for m in results] == ["ok", ""]
        call_kwargs = mocks["async_client"].messages.stream.call_args.kwargs
        assert "temperature" not in call_kwargs
        assert call_kwargs["extra_body"]["temperature"] == 0.3


def _final_message(stop_reason="end_turn"):
    final = MagicMock()
    final.usage = MagicMock(input_tokens=7, output_tokens=3)
    final.stop_reason = stop_reason
    final.model = "claude-test"
    return final


def test_a_stream_cut_at_the_budget_reports_length_on_its_last_chunk():
    adapter, mocks = _make_adapter()

    async def mock_text_stream():
        yield "cut"

    stream_cm = MagicMock()
    stream_obj = MagicMock()
    stream_obj.text_stream = mock_text_stream()
    stream_obj.get_final_message = AsyncMock(return_value=_final_message("max_tokens"))
    stream_cm.__aenter__ = AsyncMock(return_value=stream_obj)
    stream_cm.__aexit__ = AsyncMock(return_value=False)
    mocks["async_client"].messages.stream.return_value = stream_cm
    results = asyncio.run(_collect_astream(adapter, [Message.user("hi")]))
    assert results[-1].usage.done_reason is DoneReason.LENGTH


async def _collect_astream(adapter, messages, **kwargs):
    results = []
    async for msg in adapter.astream(messages, **kwargs):
        results.append(msg)
    return results


# TestGetModelCapabilities


class TestGetModelCapabilities:
    def test_capabilities_declare_tool_results_false(self):
        adapter, _ = _make_adapter()
        assert adapter.get_model_capabilities().tool_results is False

    def test_capabilities(self):
        adapter, _ = _make_adapter()
        caps = adapter.get_model_capabilities()
        assert caps.streaming is True
        assert caps.tool_calling is False
        assert caps.input_media == frozenset()
        assert caps.max_context_window == 200000


def test_prepare_routes_temperature_to_extra_body():
    """anthropic SDK 1.x rejects temperature= as a typed kwarg."""
    _, mocks = _make_adapter()
    prepared = mocks["adapter"].prepare(
        ModelRequest((Message.user("hi"),), options={"temperature": 0.3, "top_p": 0.9}),
        stream=False,
    )
    out = prepared.payload["request"]
    assert "temperature" not in out
    assert "top_p" not in out
    assert out["extra_body"] == {"temperature": 0.3, "top_p": 0.9}


def test_ainvoke_temperature_reaches_api_via_extra_body():
    """Regression: anthropic 1.2 Messages.create rejects temperature= kwarg."""
    import json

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
        reply = asyncio.run(
            asyncio.wait_for(
                ChatModel(adapter).ainvoke([Message.user("hi")], temperature=0.3), 5
            )
        )

    assert reply.text == "ok"
    assert seen["body"]["temperature"] == 0.3


def test_describe_config():
    from fairlib.core.types import ModelDescription

    adapter, _ = _make_adapter(
        model_name="claude-3-opus-20240229", options={"temperature": 0.2}
    )
    assert adapter.describe_config() == ModelDescription(
        adapter="AnthropicAdapter",
        model_name="claude-3-opus-20240229",
        provider="anthropic",
        adapter_kwargs={"options": {"temperature": 0.2}},
    )


def test_credential_option_is_rejected_before_config_export():
    with pytest.raises(ConfigurationError, match="credential.*api_key"):
        _make_adapter(options={"api_key": "secret"})


def test_images_are_refused_on_the_typed_channel():
    # The adapter has no content-parts vision mapping, so a message
    # carrying images is refused rather than silently flattened to text.
    from fairlib.core.errors import ConfigurationError

    adapter, _ = _make_adapter()
    with pytest.raises(ConfigurationError, match="input_media"):
        asyncio.run(
            adapter.ainvoke(
                [
                    Message(
                        role="user",
                        content=(TextBlock("look"), MediaBlock("image/png", b"img")),
                    )
                ]
            )
        )


def test_stop_reaches_the_api_as_stop_sequences():
    """The neutral stop name is carried under the API's own spelling."""
    import json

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
        asyncio.run(
            asyncio.wait_for(
                ChatModel(adapter).ainvoke([Message.user("hi")], stop=["STOP"]), 5
            )
        )

    assert seen["body"]["stop_sequences"] == ["STOP"]
    assert "stop" not in seen["body"]


class _DeniesEquality(str):
    """A str whose own equality denies every other string."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = str.__hash__


def _anthropic_request_body(**kwargs):
    """Run one ainvoke over a mock transport and return the request body."""
    import json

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
        asyncio.run(
            asyncio.wait_for(
                ChatModel(adapter).ainvoke([Message.user("hi")], **kwargs), 5
            )
        )
    return seen["body"]


@pytest.mark.parametrize(
    "name, value, field",
    [("stop", ["STOP"], "stop_sequences"), ("max_tokens", 77, "max_tokens")],
)
def test_a_key_whose_equality_lies_lands_under_the_apis_name(name, value, field):
    """Option names are read as plain str at the entry, so the alias sees them."""
    body = _anthropic_request_body(**{_DeniesEquality(name): value})
    assert body[field] == value
    assert "stop" not in body


def test_a_key_whose_equality_lies_cannot_send_an_undeclared_option():
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="seed"):
        _anthropic_request_body(**{_DeniesEquality("seed"): 1})


@pytest.mark.parametrize("option", ["seed", "frequency_penalty", "presence_penalty"])
def test_an_option_the_messages_api_lacks_is_refused_typed(option):
    """An option with no field on this provider is a wiring error, not a crash."""
    from fairlib.core.errors import ConfigurationError

    adapter, clients = _make_adapter()
    with pytest.raises(ConfigurationError, match=option):
        asyncio.run(adapter.ainvoke([Message.user("hi")], **{option: 1}))
    assert not clients["async_client"].messages.create.called


def test_an_undeclared_option_is_refused_without_its_value():
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        asyncio.run(adapter.ainvoke([Message.user("hi")], metadata="value-q7"))
    assert "value-q7" not in str(caught.value)
    assert not mocks["async_client"].messages.create.called


def test_a_caller_extra_body_is_refused_never_merged():
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="transport setting"):
        asyncio.run(adapter.ainvoke([Message.user("hi")], extra_body={"x": "value-q7"}))
    assert not mocks["async_client"].messages.create.called


# A stream that fails after the provider reported usage: the adapter yields
# the snapshot's usage on a content-less chunk after a text delta, and
# consume_model_stream charges it.


def _connection_error():
    import anthropic

    return anthropic.APIConnectionError(request=MagicMock())


def _snapshot():
    """The message snapshot mid-stream: input counted, no stop reason yet."""
    snapshot = MagicMock()
    snapshot.usage = MagicMock(input_tokens=7, output_tokens=1)
    snapshot.stop_reason = None
    snapshot.model = "claude-test"
    return snapshot


def _failing_stream(stall: bool = False):
    """A stream object whose text stream gives one delta and then fails or stalls."""
    stream_obj = MagicMock()
    stream_obj.current_message_snapshot = _snapshot()

    async def atext_stream():
        yield "Hel"
        if stall:
            await asyncio.sleep(10)
        raise _connection_error()

    stream_obj.text_stream = atext_stream()
    stream_cm = MagicMock()
    stream_cm.__aenter__ = AsyncMock(return_value=stream_obj)
    stream_cm.__aexit__ = AsyncMock(return_value=False)
    return stream_cm


def _consumed_stream(adapter):
    """Consume astream with a budget and a bus; the budget, invocation records and failure."""
    from fairlib.core.budget import CostBudget, CostRates
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelInvocationEvent, StreamSource
    from fairlib.core.streaming import consume_model_stream

    budget = CostBudget(
        pricing=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002)
    )
    with cost_budget_scope(budget):
        bus = AgentEventBus()
        records = []
        bus.subscribe(ModelInvocationEvent, records.append)
        adapter.bind_event_bus(bus)
        with pytest.raises(DegradedResponse) as caught:
            asyncio.run(
                consume_model_stream(
                    adapter,
                    [Message.user("hi")],
                    events=bus,
                    source=StreamSource.PLANNER,
                )
            )
        return budget, records, caught.value


def test_a_stream_yields_the_snapshot_usage_before_failing():
    adapter, mocks = _make_adapter()
    mocks["async_client"].messages.stream = MagicMock(return_value=_failing_stream())
    chunks = []
    with pytest.raises(DegradedResponse):
        collected(adapter.astream([Message.user("hi")]), chunks)
    assert [c.text for c in chunks] == ["Hel", ""]
    partial = chunks[-1].usage
    assert (partial.prompt_tokens, partial.completion_tokens) == (7, 1)
    assert partial.done_reason is None


def test_an_async_stream_that_fails_after_its_usage_is_charged_it_once():
    adapter, mocks = _make_adapter()
    mocks["async_client"].messages.stream.return_value = _failing_stream()
    budget, records, _ = _consumed_stream(adapter)
    assert budget.session_spent_usd == pytest.approx(0.009)
    assert budget.reserved_usd == 0.0
    assert [(e.usage.prompt_tokens, e.usage.completion_tokens) for e in records] == [
        (7, 1)
    ]


def test_a_stream_that_fails_before_its_first_delta_yields_no_usage():
    from unittest.mock import PropertyMock

    adapter, mocks = _make_adapter()

    async def atext_stream():
        raise _connection_error()
        yield  # pragma: no cover - makes this an async generator

    stream_obj = MagicMock()
    # The SDK asserts when the snapshot is read before message_start.
    type(stream_obj).current_message_snapshot = PropertyMock(
        side_effect=AssertionError("no message_start yet")
    )
    stream_obj.text_stream = atext_stream()
    stream_cm = MagicMock()
    stream_cm.__aenter__ = AsyncMock(return_value=stream_obj)
    stream_cm.__aexit__ = AsyncMock(return_value=False)
    mocks["async_client"].messages.stream.return_value = stream_cm
    chunks = []

    async def collect():
        async for chunk in adapter.astream([Message.user("hi")]):
            chunks.append(chunk)

    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(collect())
    assert caught.value.kind is DegradedResponse.Kind.CONNECTION
    assert chunks == []


def test_an_async_stream_stalled_past_the_chunk_deadline_is_charged_its_usage():
    adapter, mocks = _make_adapter(timeout=0.2)
    mocks["async_client"].messages.stream.return_value = _failing_stream(stall=True)
    budget, _, failure = _consumed_stream(adapter)
    assert failure.kind is DegradedResponse.Kind.TIMEOUT
    assert budget.session_spent_usd == pytest.approx(0.009)
    assert budget.reserved_usd == 0.0


def test_a_snapshot_read_that_fails_is_logged_by_type_only(caplog):
    import logging
    from unittest.mock import PropertyMock

    from fairlib.modules.mal import anthropic_adapter

    stream_obj = MagicMock()
    type(stream_obj).current_message_snapshot = PropertyMock(
        side_effect=RuntimeError("sk-secret-in-the-sdk-text")
    )
    caplog.set_level(logging.DEBUG, logger=anthropic_adapter.__name__)
    assert anthropic_adapter._snapshot_usage(stream_obj) is None
    (record,) = [r for r in caplog.records if r.name == anthropic_adapter.__name__]
    assert record.levelno == logging.DEBUG
    assert "RuntimeError" in record.getMessage()
    assert "sk-secret" not in record.getMessage()
