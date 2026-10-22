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

from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.message import DoneReason, Message

# ---------------------------------------------------------------------------
# Helper to build a mock adapter
# ---------------------------------------------------------------------------


def _text_block(text: str) -> MagicMock:
    return MagicMock(type="text", text=text)


def _thinking_block() -> MagicMock:
    return MagicMock(type="thinking", thinking="")


def _make_adapter(api_key="test-key", model_name="claude-3-opus-20240229", **kwargs):
    """Construct an AnthropicAdapter with mocked clients."""
    with (
        patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
        patch("fairlib.modules.mal.anthropic_adapter.Anthropic") as mock_sync_cls,
        patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic") as mock_async_cls,
    ):
        mock_sync_client = MagicMock()
        mock_async_client = MagicMock()
        mock_sync_cls.return_value = mock_sync_client
        mock_async_cls.return_value = mock_async_client

        from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

        adapter = AnthropicAdapter(api_key=api_key, model_name=model_name, **kwargs)

        return adapter, {
            "sync_client": mock_sync_client,
            "async_client": mock_async_client,
        }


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
            patch("fairlib.modules.mal.anthropic_adapter.Anthropic"),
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
            patch("fairlib.modules.mal.anthropic_adapter.Anthropic") as mock_sync,
            patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"),
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            AnthropicAdapter()
            assert mock_sync.call_args.kwargs["api_key"] == "env-key"

    def test_model_name_stored(self):
        adapter, _ = _make_adapter(model_name="claude-3-haiku-20240307")
        assert adapter.model_name == "claude-3-haiku-20240307"

    def test_default_model_is_current_opus(self):
        with (
            patch("fairlib.modules.mal.anthropic_adapter.ANTHROPIC_INSTALLED", True),
            patch("fairlib.modules.mal.anthropic_adapter.Anthropic"),
            patch("fairlib.modules.mal.anthropic_adapter.AsyncAnthropic"),
        ):
            from fairlib.modules.mal.anthropic_adapter import AnthropicAdapter

            assert AnthropicAdapter(api_key="test-key").model_name == "claude-opus-4-8"


# TestPrepareMessages


class TestPrepareMessages:
    def test_extracts_system_prompt(self):
        adapter, _ = _make_adapter()
        msgs = [
            Message(role="system", content="Be concise."),
            Message(role="user", content="Hello"),
        ]
        system_prompt, anthropic_msgs = adapter._prepare_messages(msgs)
        assert system_prompt == "Be concise."
        assert len(anthropic_msgs) == 1
        assert anthropic_msgs[0] == {"role": "user", "content": "Hello"}

    def test_no_system_prompt(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="Hello")]
        system_prompt, anthropic_msgs = adapter._prepare_messages(msgs)
        assert system_prompt == ""
        assert len(anthropic_msgs) == 1

    def test_multiple_messages(self):
        adapter, _ = _make_adapter()
        msgs = [
            Message(role="system", content="System"),
            Message(role="user", content="Q1"),
            Message(role="assistant", content="A1"),
            Message(role="user", content="Q2"),
        ]
        system_prompt, anthropic_msgs = adapter._prepare_messages(msgs)
        assert system_prompt == "System"
        assert len(anthropic_msgs) == 3
        assert [m["role"] for m in anthropic_msgs] == ["user", "assistant", "user"]

    def test_empty_messages(self):
        adapter, _ = _make_adapter()
        system_prompt, anthropic_msgs = adapter._prepare_messages([])
        assert system_prompt == ""
        assert anthropic_msgs == []

    def test_anthropic_carries_a_leading_system_run(self):
        adapter, _ = _make_adapter()
        system_prompt, anthropic_msgs = adapter._prepare_messages(
            [
                Message(role="system", content="Sys-A"),
                Message(role="system", content="Sys-B"),
                Message(role="user", content="U"),
            ]
        )
        assert system_prompt == "Sys-A\n\nSys-B"
        assert anthropic_msgs == [{"role": "user", "content": "U"}]

    def test_a_late_system_message_is_refused_never_hoisted(self):
        from fairlib.core.errors import ConfigurationError

        adapter, mocks = _make_adapter()
        msgs = [
            Message(role="system", content="S"),
            Message(role="user", content="U"),
            Message(role="assistant", content="A"),
            Message(role="system", content="Observation: 5"),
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
            adapter._prepare_messages(
                [
                    Message(role="user", content="q"),
                    Message(role="tool", content="r", tool_call_id=tool_call_id),
                ]
            )


# TestAInvoke


class TestAInvoke:
    def test_constructor_defaults_apply_and_call_options_override(self):
        adapter, mocks = _make_adapter(options={"temperature": 0.2, "max_tokens": 64})
        response = MagicMock()
        response.content = [_text_block("ok")]
        mocks["async_client"].messages.create = AsyncMock(return_value=response)

        asyncio.run(
            adapter.ainvoke([Message(role="user", content="hi")], temperature=0.4)
        )

        call = mocks["async_client"].messages.create.call_args.kwargs
        assert call["extra_body"]["temperature"] == 0.4
        assert call["max_tokens"] == 64

    def test_ainvoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("Claude says hi")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.content == "Claude says hi"

    def test_ainvoke_passes_system_prompt_separately(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("reply")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        asyncio.run(
            adapter.ainvoke(
                [
                    Message(role="system", content="Be brief."),
                    Message(role="user", content="hi"),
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

        asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        call_kwargs = mocks["async_client"].messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == 2048

    def test_ainvoke_skips_leading_thinking_block(self):
        """Claude 5 replies lead with thinking; take the following text."""
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_thinking_block(), _text_block("pong")]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="ping")]))
        assert result.content == "pong"

    def test_ainvoke_joins_multiple_text_blocks(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [
            _thinking_block(),
            _text_block("hello"),
            _text_block(" world"),
        ]
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert result.content == "hello world"

    def test_ainvoke_thinking_only_is_malformed(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_thinking_block()]
        mock_response.stop_reason = "max_tokens"
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert ei.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
        assert "stop_reason='max_tokens'" in str(ei.value)

    def test_ainvoke_empty_content_is_malformed(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = []
        mocks["async_client"].messages.create = AsyncMock(return_value=mock_response)

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert ei.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_ainvoke_on_api_error(self):
        adapter, mocks = _make_adapter()
        # Simulate a generic exception (anthropic.APIError requires complex setup)
        mocks["async_client"].messages.create = AsyncMock(
            side_effect=Exception("API error")
        )

        # The adapter catches anthropic.APIError specifically, but generic Exception
        # will propagate - test that the adapter doesn't crash silently
        with pytest.raises(Exception):
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))


# TestInvoke


class TestInvoke:
    def test_invoke_calls_the_sync_client(self):
        """invoke() calls the provider through the sync client, never an event loop."""
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.content = [_text_block("sync reply")]
        mock_response.usage = MagicMock(input_tokens=4, output_tokens=2)
        mock_response.stop_reason = "end_turn"
        mocks["sync_client"].messages.create = MagicMock(return_value=mock_response)
        mocks["async_client"].messages.create = AsyncMock()
        result = adapter.invoke([Message(role="user", content="hi")])
        assert result.content == "sync reply"
        assert mocks["sync_client"].messages.create.call_count == 1
        assert not mocks["async_client"].messages.create.called

    def test_stream_calls_the_sync_client_and_ends_with_the_usage(self):
        adapter, mocks = _make_adapter()
        stream_cm = MagicMock()
        stream_obj = MagicMock()
        stream_obj.text_stream = iter(["sync ", "stream"])
        stream_obj.get_final_message = MagicMock(return_value=_final_message())
        stream_cm.__enter__ = MagicMock(return_value=stream_obj)
        stream_cm.__exit__ = MagicMock(return_value=False)
        mocks["sync_client"].messages.stream = MagicMock(return_value=stream_cm)
        chunks = list(adapter.stream([Message(role="user", content="hi")]))
        assert [c.content for c in chunks] == ["sync ", "stream", ""]
        assert chunks[-1].usage.completion_tokens == 3
        assert not mocks["async_client"].messages.stream.called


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

        # The astream method uses: async with self.async_client.messages.stream(...) as stream
        mock_stream_cm.__aenter__ = AsyncMock(return_value=mock_stream_obj)
        mock_stream_cm.__aexit__ = AsyncMock(return_value=False)
        mock_stream_obj.get_final_message = AsyncMock(return_value=_final_message())
        mocks["async_client"].messages.stream.return_value = mock_stream_cm

        results = asyncio.run(
            _collect_astream(adapter, [Message(role="user", content="hi")])
        )
        assert [m.content for m in results] == ["Hello", " from", " Claude", ""]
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
            _collect_astream(
                adapter, [Message(role="user", content="hi")], temperature=0.3
            )
        )
        assert [m.content for m in results] == ["ok", ""]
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
    results = asyncio.run(
        _collect_astream(adapter, [Message(role="user", content="hi")])
    )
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
        assert caps.vision is False
        assert caps.max_context_window == 200000


# TestChat


class TestChat:
    def test_chat_returns_string(self):
        adapter, _ = _make_adapter()
        with patch.object(adapter, "invoke") as mock_invoke:
            mock_invoke.return_value = Message(role="assistant", content="chat reply")
            result = adapter.chat([Message(role="user", content="hi")])
            assert result == "chat reply"

    def test_chat_passes_temperature(self):
        adapter, _ = _make_adapter()
        with patch.object(adapter, "invoke") as mock_invoke:
            mock_invoke.return_value = Message(role="assistant", content="reply")
            adapter.chat([Message(role="user", content="hi")], temperature=0.3)
            mock_invoke.assert_called_once()
            call_kwargs = mock_invoke.call_args
            assert call_kwargs.kwargs["temperature"] == 0.3


def test_sdk_request_kwargs_routes_temperature_to_extra_body():
    """anthropic SDK 1.x rejects temperature= as a typed kwarg."""
    from fairlib.modules.mal.anthropic_adapter import _sdk_request_kwargs

    out = _sdk_request_kwargs({"temperature": 0.3, "top_p": 0.9})
    assert "temperature" not in out
    assert "top_p" not in out
    assert out["extra_body"] == {"temperature": 0.3, "top_p": 0.9}


def test_ainvoke_temperature_reaches_api_via_extra_body():
    """Regression: anthropic 1.2 Messages.create rejects temperature= kwarg."""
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
        # Replace clients with MockTransport-backed ones (ctors already ran).
        adapter.sync_client = sync_client
        adapter.async_client = async_client
        reply = adapter.chat([Message(role="user", content="hi")], temperature=0.3)

    assert reply == "ok"
    assert seen["body"]["temperature"] == 0.3


def test_describe_config():
    from fairlib.core.interfaces.llm import ModelDescription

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
    with pytest.raises(ConfigurationError, match="vision"):
        adapter._prepare_messages(
            [Message(role="user", content="look", images=(b"img",))]
        )


def test_stop_reaches_the_api_as_stop_sequences():
    """The neutral stop name is carried under the API's own spelling."""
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
        asyncio.run(
            adapter.ainvoke([Message(role="user", content="hi")], stop=["STOP"])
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
        asyncio.run(adapter.ainvoke([Message(role="user", content="hi")], **kwargs))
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
        asyncio.run(
            adapter.ainvoke([Message(role="user", content="hi")], **{option: 1})
        )
    assert not clients["async_client"].messages.create.called


def test_an_undeclared_option_is_refused_without_its_value():
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        asyncio.run(
            adapter.ainvoke([Message(role="user", content="hi")], metadata="value-q7")
        )
    assert "value-q7" not in str(caught.value)
    assert not mocks["async_client"].messages.create.called


def test_a_caller_extra_body_is_refused_never_merged():
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="transport setting"):
        asyncio.run(
            adapter.ainvoke(
                [Message(role="user", content="hi")], extra_body={"x": "value-q7"}
            )
        )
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


def _failing_stream(sync: bool, stall: bool = False):
    """A stream object whose text stream gives one delta and then fails or stalls."""
    stream_obj = MagicMock()
    stream_obj.current_message_snapshot = _snapshot()
    if sync:

        def text_stream():
            yield "Hel"
            raise _connection_error()

        stream_obj.text_stream = text_stream()
        stream_cm = MagicMock()
        stream_cm.__enter__ = MagicMock(return_value=stream_obj)
        stream_cm.__exit__ = MagicMock(return_value=False)
        return stream_cm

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
    """Consume astream with a budget and a bus; the budget, end events and failure."""
    from fairlib.core.budget import CostBudget, CostRates
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelStreamEndEvent, StreamSource
    from fairlib.core.streaming import consume_model_stream

    budget = CostBudget(
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002)
    )
    adapter.bind_cost_budget(budget)
    bus = AgentEventBus()
    ends = []
    bus.subscribe(ModelStreamEndEvent, ends.append)
    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(
            consume_model_stream(
                adapter,
                [Message(role="user", content="hi")],
                events=bus,
                source=StreamSource.PLANNER,
            )
        )
    return budget, ends, caught.value


def test_a_sync_stream_yields_the_snapshot_usage_before_failing():
    adapter, mocks = _make_adapter()
    mocks["sync_client"].messages.stream = MagicMock(
        return_value=_failing_stream(sync=True)
    )
    chunks = []
    with pytest.raises(DegradedResponse):
        for chunk in adapter.stream([Message(role="user", content="hi")]):
            chunks.append(chunk)
    assert [c.content for c in chunks] == ["Hel", ""]
    partial = chunks[-1].usage
    assert (partial.prompt_tokens, partial.completion_tokens) == (7, 1)
    assert partial.done_reason is None


def test_an_async_stream_that_fails_after_its_usage_is_charged_it_once():
    adapter, mocks = _make_adapter()
    mocks["async_client"].messages.stream.return_value = _failing_stream(sync=False)
    budget, ends, _ = _consumed_stream(adapter)
    assert budget.session_spent_usd == pytest.approx(0.009)
    assert budget.reserved_usd == 0.0
    assert [(e.usage.prompt_tokens, e.usage.completion_tokens) for e in ends] == [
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
        async for chunk in adapter.astream([Message(role="user", content="hi")]):
            chunks.append(chunk)

    with pytest.raises(DegradedResponse) as caught:
        asyncio.run(collect())
    assert caught.value.kind is DegradedResponse.Kind.CONNECTION
    assert chunks == []


def test_an_async_stream_stalled_past_the_chunk_deadline_is_charged_its_usage():
    adapter, mocks = _make_adapter(timeout=0.2)
    mocks["async_client"].messages.stream.return_value = _failing_stream(
        sync=False, stall=True
    )
    budget, ends, failure = _consumed_stream(adapter)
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
