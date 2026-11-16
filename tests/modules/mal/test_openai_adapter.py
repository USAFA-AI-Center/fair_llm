# tests/modules/mal/test_openai_adapter.py

"""
Unit tests for the OpenAI adapter.
All tests mock the OpenAI client - no real API calls needed.
"""

import asyncio
from collections import UserDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    Message,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from fairlib.core.model_events import ModelRequest
from fairlib.core.types import ModelDescription
from tests.fake_adapter import collected
from tests.modules.mal.adapter_access import use_client

# ---------------------------------------------------------------------------
# Helper to build a mock adapter
# ---------------------------------------------------------------------------


def _make_adapter(api_key="test-key", model_name="gpt-4o", options=None, **kwargs):
    """A ChatModel over an OpenAIAdapter whose async client is mocked."""
    with (
        patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
        patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI") as mock_async_cls,
    ):
        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock()
        mock_async_cls.return_value = mock_async_client

        from fairlib.modules.mal.openai_adapter import OpenAIAdapter

        adapter = OpenAIAdapter(api_key=api_key, model_name=model_name, **kwargs)

        return ChatModel(adapter, options=options), {
            "adapter": adapter,
            "async_client": mock_async_client,
        }


async def _played(chunks):
    for chunk in chunks:
        yield chunk


def _request_messages(mocks, messages):
    """The message list prepare gives for messages."""
    request = ModelRequest(tuple(messages))
    return (
        mocks["adapter"].prepare(request, stream=False).payload["request"]["messages"]
    )


# TestConstructor


class TestConstructor:
    def test_import_error_without_openai(self):
        with patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", False):
            from fairlib.modules.mal.openai_adapter import OpenAIAdapter

            with pytest.raises(ImportError, match="openai"):
                OpenAIAdapter(api_key="key")

    def test_missing_api_key_raises(self):
        with (
            patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
            patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI"),
            patch.dict("os.environ", {}, clear=True),
        ):
            from fairlib.modules.mal.openai_adapter import OpenAIAdapter

            with pytest.raises(AdapterError, match="API key"):
                OpenAIAdapter(api_key=None)

    def test_api_key_from_env(self):
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "env-key"}, clear=False),
            patch("fairlib.modules.mal.openai_adapter.OPENAI_INSTALLED", True),
            patch("fairlib.modules.mal.openai_adapter.AsyncOpenAI") as mock_async,
        ):
            from fairlib.modules.mal.openai_adapter import OpenAIAdapter

            OpenAIAdapter()
            assert mock_async.call_args.kwargs["api_key"] == "env-key"

    def test_model_name_stored(self):
        _, mocks = _make_adapter(model_name="gpt-3.5-turbo")
        assert mocks["adapter"].model_name == "gpt-3.5-turbo"

    def test_describe_config(self):
        adapter, _ = _make_adapter(model_name="gpt-4o", options={"temperature": 0.2})
        assert adapter.describe_config() == ModelDescription(
            adapter="OpenAIAdapter",
            model_name="gpt-4o",
            provider="openai",
            adapter_kwargs={"options": {"temperature": 0.2}},
        )

    def test_credential_option_is_rejected_before_config_export(self):
        with pytest.raises(ConfigurationError, match="credential.*authorization"):
            _make_adapter(options={"extra_headers": {"authorization": "Bearer secret"}})

    def test_non_plain_nested_mapping_is_rejected_before_config_export(self):
        with pytest.raises(ConfigurationError, match="plain JSON-compatible"):
            _make_adapter(options={"extra_headers": UserDict({"authorization": "x"})})

    def test_list_subclass_cannot_hide_a_persisted_credential(self):
        class DisguisedList(list):
            pass

        with pytest.raises(ConfigurationError, match="plain JSON-compatible"):
            _make_adapter(
                options={
                    "extra_headers": DisguisedList([{"authorization": "Bearer secret"}])
                }
            )

    def test_string_subclass_cannot_disguise_persisted_credential_key(self):
        class DisguisedAuthorization(str):
            def casefold(self):
                return "safe"

        with pytest.raises(ConfigurationError, match="exact string keys"):
            _make_adapter(
                options={
                    "extra_headers": {
                        DisguisedAuthorization("authorization"): "Bearer secret"
                    }
                }
            )

    def test_cyclic_persisted_options_are_rejected(self):
        options = {}
        options["nested"] = options

        with pytest.raises(ConfigurationError, match="cyclic"):
            _make_adapter(options=options)

    def test_a_call_time_header_is_a_refused_transport_setting(self):
        adapter, _ = _make_adapter()

        with pytest.raises(ConfigurationError, match="transport setting") as caught:
            asyncio.run(
                adapter.ainvoke(
                    [Message.user("hi")],
                    extra_headers={"authorization": "Bearer transient"},
                )
            )
        assert "Bearer transient" not in str(caught.value)


# TestPrepareMessages


class TestPrepareMessages:
    def test_basic_messages(self):
        _, mocks = _make_adapter()
        msgs = [
            Message.system("You are helpful."),
            Message.user("Hello"),
        ]
        result = _request_messages(mocks, msgs)
        assert result == [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]

    def test_optional_fields_excluded_when_none(self):
        _, mocks = _make_adapter()
        result = _request_messages(mocks, [Message.user("hi")])
        d = result[0]
        assert "name" not in d
        assert "tool_calls" not in d
        assert "tool_call_id" not in d
        assert "metadata" not in d

    def test_a_tool_result_block_adds_no_tool_result_field(self):
        """An adapter declaring tool_results False sends role and content only."""
        _, mocks = _make_adapter()
        result = _request_messages(
            mocks,
            [
                Message(
                    role="user",
                    content=(TextBlock("q"), ToolResultBlock("c1", "f", "r")),
                )
            ],
        )
        assert set(result[0]) == {"role", "content"}

    def test_a_paired_tool_turn_is_refused(self):
        from fairlib.core.errors import ConfigurationError

        adapter, _ = _make_adapter()
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": "f", "arguments": {}},
        }
        with pytest.raises(
            ConfigurationError, match="does not declare the tool_results"
        ):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message.user("q"),
                        Message(
                            role="assistant",
                            content=(
                                ToolCallBlock(
                                    call["id"],
                                    call["function"]["name"],
                                    call["function"]["arguments"],
                                ),
                            ),
                        ),
                        Message.tool_result("c1", "result", name="f"),
                    ]
                )
            )

    def test_a_late_system_message_is_refused_naming_the_adapter(self):
        from fairlib.core.errors import ConfigurationError

        adapter, mocks = _make_adapter()
        late = [
            Message.system("S"),
            Message.user("U"),
            Message.assistant("A"),
            Message.system("late"),
        ]
        with pytest.raises(ConfigurationError, match="OpenAIAdapter refused message 3"):
            asyncio.run(adapter.ainvoke(late))
        assert not mocks["async_client"].chat.completions.create.called

    def test_openai_carries_a_leading_system_run(self):
        _, mocks = _make_adapter()
        result = _request_messages(
            mocks,
            [
                Message.system("Sys-A"),
                Message.system("Sys-B"),
                Message.user("U"),
            ],
        )
        assert [(m["role"], m["content"]) for m in result] == [
            ("system", "Sys-A"),
            ("system", "Sys-B"),
            ("user", "U"),
        ]


# TestInvoke


class TestAWholeReply:
    def test_constructor_defaults_apply_and_call_options_override(self):
        adapter, mocks = _make_adapter(options={"temperature": 0.2, "max_tokens": 64})
        response = MagicMock()
        response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None))]
        mocks["async_client"].chat.completions.create.return_value = response

        asyncio.run(adapter.ainvoke([Message.user("hi")], temperature=0.4))

        call = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert call["temperature"] == 0.4
        assert call["max_completion_tokens"] == 64
        assert "max_tokens" not in call

    def test_ainvoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello there!"
        mock_response.choices[0].message.tool_calls = None
        mocks["async_client"].chat.completions.create.return_value = mock_response

        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.text == "Hello there!"

    def test_ainvoke_passes_model_name(self):
        adapter, mocks = _make_adapter(model_name="gpt-3.5-turbo")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "reply"
        mock_response.choices[0].message.tool_calls = None
        mocks["async_client"].chat.completions.create.return_value = mock_response

        asyncio.run(adapter.ainvoke([Message.user("hi")]))
        call_kwargs = mocks["async_client"].chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == "gpt-3.5-turbo"

    def test_ainvoke_on_error_raises_adapter_error(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].chat.completions.create.side_effect = Exception(
            "API down"
        )

        with pytest.raises(AdapterError) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.provider == "openai"
        assert "API down" in str(ei.value)

    def test_ainvoke_classifies_rate_limit_as_degraded(self):
        adapter, mocks = _make_adapter()

        class RateLimitError(Exception):
            status_code = 429
            retry_after = 7

        mocks["async_client"].chat.completions.create.side_effect = RateLimitError(
            "slow down"
        )

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.kind is DegradedResponse.Kind.RATE_LIMIT
        assert ei.value.retryable is True
        assert ei.value.retry_after == 7.0
        assert ei.value.status_code == 429
        assert isinstance(ei.value.__cause__, RateLimitError)

    def test_ainvoke_forwards_kwargs(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "reply"
        mock_response.choices[0].message.tool_calls = None
        mocks["async_client"].chat.completions.create.return_value = mock_response

        asyncio.run(
            adapter.ainvoke([Message.user("hi")], temperature=0.2, max_tokens=100)
        )
        call_kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.2
        assert call_kwargs["max_completion_tokens"] == 100
        assert "max_tokens" not in call_kwargs

    @pytest.mark.parametrize("model_name", ["o3-mini", "gpt-5", "gpt-4o"])
    def test_max_tokens_aliases_to_max_completion_tokens(self, model_name):
        adapter, mocks = _make_adapter(
            model_name=model_name, options={"max_tokens": 100}
        )
        response = MagicMock()
        response.choices = [
            MagicMock(message=MagicMock(content="reply", tool_calls=None))
        ]
        mocks["async_client"].chat.completions.create.return_value = response

        asyncio.run(adapter.ainvoke([Message.user("hi")]))

        call_kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert call_kwargs["max_completion_tokens"] == 100
        assert "max_tokens" not in call_kwargs

    def test_call_max_tokens_overrides_constructor_max_completion_tokens(self):
        adapter, mocks = _make_adapter(options={"max_completion_tokens": 4000})
        response = MagicMock()
        response.choices = [
            MagicMock(message=MagicMock(content="reply", tool_calls=None))
        ]
        mocks["async_client"].chat.completions.create.return_value = response

        asyncio.run(adapter.ainvoke([Message.user("hi")], max_tokens=100))

        call_kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert call_kwargs["max_completion_tokens"] == 100
        assert "max_tokens" not in call_kwargs

    def test_both_token_budget_names_in_one_call_raise(self):
        adapter, mocks = _make_adapter()
        with pytest.raises(
            ConfigurationError, match="max_tokens.*max_completion_tokens"
        ):
            asyncio.run(
                adapter.ainvoke(
                    [Message.user("hi")],
                    max_tokens=100,
                    max_completion_tokens=200,
                )
            )
        mocks["async_client"].chat.completions.create.assert_not_called()

    def test_both_token_budget_names_at_construction_raise(self):
        with pytest.raises(
            ConfigurationError, match="max_tokens.*max_completion_tokens"
        ):
            _make_adapter(options={"max_tokens": 100, "max_completion_tokens": 200})


# TestAInvoke


class TestAInvoke:
    def test_ainvoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "async reply"
        mock_response.choices[0].message.tool_calls = None
        mocks["async_client"].chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert result.text == "async reply"

    def test_ainvoke_on_error_raises_adapter_error(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].chat.completions.create = AsyncMock(
            side_effect=Exception("async fail")
        )

        with pytest.raises(AdapterError) as ei:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert ei.value.provider == "openai"
        assert "async fail" in str(ei.value)


# TestStream


class TestStream:
    def test_stream_yields_chunks(self):
        adapter, mocks = _make_adapter()
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "Hello"
        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta.content = " world"
        chunk3 = MagicMock()
        chunk3.choices = [MagicMock()]
        chunk3.choices[0].delta.content = None
        chunk3.choices[0].delta = MagicMock(content=None)

        mocks["async_client"].chat.completions.create.return_value = _played(
            [chunk1, chunk2, chunk3]
        )

        results = collected(adapter.astream([Message.user("hi")]))
        assert [m.text for m in results] == ["Hello", " world", ""]
        assert results[-1].usage is not None
        assert results[-1].usage.done_reason is DoneReason.OTHER

    def test_stream_passes_stream_true(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].chat.completions.create.return_value = _played([])

        collected(adapter.astream([Message.user("hi")]))
        call_kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert call_kwargs["stream"] is True

    def test_stream_on_error_raises_degraded(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].chat.completions.create.side_effect = Exception(
            "stream fail"
        )

        with pytest.raises(DegradedResponse) as ei:
            collected(adapter.astream([Message.user("hi")]))
        assert ei.value.provider == "openai"
        assert "stream fail" in str(ei.value)


# TestAStream


class TestAStream:
    def test_astream_yields_chunks(self):
        adapter, mocks = _make_adapter()
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta.content = "async "
        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta.content = "stream"

        async def mock_stream():
            for c in [chunk1, chunk2]:
                yield c

        mocks["async_client"].chat.completions.create = AsyncMock(
            return_value=mock_stream()
        )

        results = asyncio.run(_collect_astream(adapter, [Message.user("hi")]))
        assert [m.text for m in results] == ["async ", "stream", ""]


def _usage_stream(finish_reason="stop"):
    """Text chunks, the chunk carrying the finish reason, then the usage chunk."""
    from types import SimpleNamespace

    def chunk(content=None, finish=None, usage=None, choices=True):
        return SimpleNamespace(
            model="gpt-test",
            usage=usage,
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=content), finish_reason=finish
                )
            ]
            if choices
            else [],
        )

    return [
        chunk("Hel"),
        chunk("lo"),
        chunk(None, finish=finish_reason),
        chunk(
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=2),
            choices=False,
        ),
    ]


class TestStreamUsage:
    def test_the_last_chunk_of_a_stream_carries_the_usage(self):
        adapter, mocks = _make_adapter()
        mocks["async_client"].chat.completions.create.return_value = _played(
            _usage_stream()
        )
        results = collected(adapter.astream([Message.user("hi")]))
        assert [m.text for m in results] == ["Hel", "lo", ""]
        assert all(m.usage is None for m in results[:-1])
        usage = results[-1].usage
        assert usage is not None
        assert (usage.prompt_tokens, usage.completion_tokens) == (11, 2)
        assert usage.done_reason is DoneReason.STOP
        kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert kwargs["stream_options"] == {"include_usage": True}

    def test_an_async_stream_cut_at_the_budget_reports_length(self):
        adapter, mocks = _make_adapter()

        async def chunks():
            for chunk in _usage_stream("length"):
                yield chunk

        mocks["async_client"].chat.completions.create = AsyncMock(return_value=chunks())
        results = asyncio.run(_collect_astream(adapter, [Message.user("hi")]))
        assert results[-1].usage.done_reason is DoneReason.LENGTH
        kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
        assert kwargs["stream_options"] == {"include_usage": True}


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
        assert caps.tool_results is False
        assert caps.input_media == frozenset()
        assert caps.max_context_window == 128000


class _HostileSdkException(Exception):
    def __str__(self):
        raise RuntimeError("hostile __str__")


def test_hostile_sdk_exception_becomes_degraded_response():
    """A provider exception whose __str__ raises still crosses the MAL
    boundary as a typed DegradedResponse."""
    from fairlib.core.errors import DegradedResponse
    from fairlib.core.message import Message
    from fairlib.modules.mal.openai_adapter import OpenAIAdapter

    class _Completions:
        async def create(self, **kwargs):
            raise _HostileSdkException("simulated")

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    adapter = OpenAIAdapter(api_key="sk-test-not-real", model_name="gpt-4o")
    client = _Client()
    use_client(adapter, client)
    with pytest.raises(DegradedResponse) as info:
        asyncio.run(ChatModel(adapter).ainvoke([Message.user("hi")]))
    assert "<unrenderable _HostileSdkException>" in str(info.value)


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


def test_top_k_is_refused_typed_not_reported_as_a_provider_degradation():
    """top_k is not a Chat Completions parameter, so it is a wiring error."""
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="top_k"):
        asyncio.run(adapter.ainvoke([Message.user("hi")], top_k=40))
    assert not mocks["async_client"].chat.completions.create.called


def test_an_undeclared_option_is_refused_without_its_value():
    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        asyncio.run(adapter.ainvoke([Message.user("hi")], logprobs="value-q7"))
    assert "value-q7" not in str(caught.value)
    assert not mocks["async_client"].chat.completions.create.called


def test_a_declared_provider_name_reaches_the_request():
    adapter, mocks = _make_adapter()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok"))]
    mocks["async_client"].chat.completions.create.return_value = response
    asyncio.run(adapter.ainvoke([Message.user("hi")], max_completion_tokens=7))
    kwargs = mocks["async_client"].chat.completions.create.call_args.kwargs
    assert kwargs["max_completion_tokens"] == 7
