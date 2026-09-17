# test_ollama_adapter.py

"""
Unit tests for the Ollama (local_llama) adapter.
All tests mock httpx - no real Ollama server needed.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message

# ---------------------------------------------------------------------------
# Helper to build a mock adapter
# ---------------------------------------------------------------------------


def _make_adapter(
    model_name="llama3", host="http://localhost:11434", vision=False, **kwargs
):
    """Construct an OllamaAdapter with a mocked httpx.AsyncClient."""
    with (
        patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", True),
        patch("fairlib.modules.mal.local_llama_adapter.httpx") as mock_httpx,
    ):
        mock_client = MagicMock()
        mock_httpx.AsyncClient.return_value = mock_client

        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(
            model_name=model_name, host=host, vision=vision, **kwargs
        )

        return adapter, {
            "httpx": mock_httpx,
            "client": mock_client,
        }


def _adapter_with_response(body):
    """Construct a mocked OllamaAdapter whose next POST returns the given JSON body."""
    adapter, mocks = _make_adapter()
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = body
    mocks["client"].post = AsyncMock(return_value=response)
    return adapter


# TestConstructor


class TestConstructor:
    def test_import_error_without_httpx(self):
        with patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", False):
            from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

            with pytest.raises(ImportError, match="httpx"):
                OllamaAdapter()

    def test_model_name_stored(self):
        adapter, _ = _make_adapter(model_name="mistral")
        assert adapter.model_name == "mistral"

    def test_api_url_constructed(self):
        adapter, _ = _make_adapter(host="http://10.0.0.1:11434")
        assert adapter.api_url == "http://10.0.0.1:11434/api/chat"

    def test_trailing_slash_stripped(self):
        adapter, _ = _make_adapter(host="http://localhost:11434/")
        assert adapter.api_url == "http://localhost:11434/api/chat"


# TestPreparePayload


class TestPreparePayload:
    def test_basic_payload(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="hello")]
        payload = adapter._prepare_payload(msgs, stream=False)
        assert payload["model"] == "llama3"
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "hello"}]

    def test_streaming_payload(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="hi")]
        payload = adapter._prepare_payload(msgs, stream=True)
        assert payload["stream"] is True

    def test_max_tokens_is_aliased_to_num_predict(self):
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model_name="test-model", options={"max_tokens": 9})
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False, temperature=0.1
        )
        assert payload["options"]["num_predict"] == 9
        assert "max_tokens" not in payload["options"]
        per_call = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False, max_tokens=4
        )
        assert per_call["options"]["num_predict"] == 4

    def test_a_calls_max_tokens_outranks_a_construction_time_num_predict(self):
        # A length retry raises max_tokens per call; a construction-time
        # num_predict must not silently keep the budget that just truncated.
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model_name="test-model", options={"num_predict": 512})
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False, max_tokens=2048
        )
        assert payload["options"]["num_predict"] == 2048
        assert "max_tokens" not in payload["options"]

    def test_a_calls_num_predict_outranks_a_construction_time_max_tokens(self):
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model_name="test-model", options={"max_tokens": 512})
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False, num_predict=7
        )
        assert payload["options"]["num_predict"] == 7

    def test_an_explicit_num_predict_wins_over_the_alias(self):
        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model_name="test-model")
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")],
            stream=False,
            max_tokens=4,
            num_predict=11,
        )
        assert payload["options"]["num_predict"] == 11

    def test_kwargs_in_options(self):
        adapter, _ = _make_adapter()
        msgs = [Message(role="user", content="hi")]
        payload = adapter._prepare_payload(msgs, stream=False, temperature=0.5)
        assert payload["options"]["temperature"] == 0.5

    def test_multiple_messages(self):
        adapter, _ = _make_adapter()
        msgs = [
            Message(role="system", content="Be helpful"),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
            Message(role="user", content="Bye"),
        ]
        payload = adapter._prepare_payload(msgs, stream=False)
        assert len(payload["messages"]) == 4
        assert [m["role"] for m in payload["messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]


# TestAInvoke


class TestAInvoke:
    def test_ainvoke_returns_message(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "  Hello there!  "}
        }
        mock_response.raise_for_status = MagicMock()
        mocks["client"].post = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.content == "Hello there!"

    def test_ainvoke_connection_error_raises_degraded(self):
        adapter, mocks = _make_adapter()

        import httpx

        mocks["client"].post = AsyncMock(side_effect=httpx.ConnectError("refused"))

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.CONNECTION
        assert ei.value.retryable is True
        assert "refused" in str(ei.value)

    def test_ainvoke_http_503_classified_as_server_error(self):
        adapter, mocks = _make_adapter()

        import httpx

        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_response.text = "no nodes available"
        error = httpx.HTTPStatusError(
            "service unavailable", request=MagicMock(), response=mock_response
        )

        def _raise():
            raise error

        mock_response.raise_for_status.side_effect = _raise
        mocks["client"].post = AsyncMock(return_value=mock_response)

        with pytest.raises(DegradedResponse) as ei:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert ei.value.provider == "ollama"
        assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
        assert ei.value.retryable is True

    def test_ainvoke_posts_to_correct_url(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "ok"}
        }
        mock_response.raise_for_status = MagicMock()
        mocks["client"].post = AsyncMock(return_value=mock_response)

        asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        call_args = mocks["client"].post.call_args
        assert call_args[0][0] == "http://localhost:11434/api/chat"

    def test_a_budget_key_whose_equality_lies_is_still_aliased(self):
        class _DeniesEquality(str):
            def __eq__(self, other):
                return False

            def __ne__(self, other):
                return True

            __hash__ = str.__hash__

        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"role": "assistant", "content": "ok"}
        }
        mock_response.raise_for_status = MagicMock()
        mocks["client"].post = AsyncMock(return_value=mock_response)

        asyncio.run(
            adapter.ainvoke(
                [Message(role="user", content="hi")],
                **{_DeniesEquality("max_tokens"): 5},
            )
        )
        options = mocks["client"].post.call_args.kwargs["json"]["options"]
        assert options == {"num_predict": 5}

    def test_ainvoke_missing_message_field(self):
        adapter, mocks = _make_adapter()
        mock_response = MagicMock()
        mock_response.json.return_value = {}
        mock_response.raise_for_status = MagicMock()
        mocks["client"].post = AsyncMock(return_value=mock_response)

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert result.role == "assistant"
        assert result.content == ""


# TestInvoke


class TestInvoke:
    def test_invoke_delegates_to_the_async_impl(self):
        adapter, _ = _make_adapter()
        with patch.object(adapter, "_ainvoke_impl", new_callable=AsyncMock) as impl:
            impl.return_value = Message(role="assistant", content="sync reply")
            result = adapter.invoke([Message(role="user", content="hi")])
            assert result.content == "sync reply"
            # The test double installed by _make_adapter is passed through
            # to the impl rather than replaced by a per-call client.
            assert impl.call_args[0][1] is adapter.client


# TestGetModelCapabilities


class TestGetModelCapabilities:
    def test_capabilities(self):
        adapter, _ = _make_adapter()
        caps = adapter.get_model_capabilities()
        assert caps.tool_calling is False
        assert caps.streaming is True
        assert caps.vision is False
        assert caps.max_context_window is None


def test_describe_config():
    from fairlib.core.interfaces.llm import ModelDescription

    adapter, _ = _make_adapter(model_name="llama3", host="http://ollama:11434")
    assert adapter.describe_config() == ModelDescription(
        adapter="OllamaAdapter",
        model_name="llama3",
        provider="ollama",
        adapter_kwargs={
            "host": "http://ollama:11434",
            "vision": False,
            "options": {},
        },
    )


def test_credential_option_is_rejected_before_config_export():
    from fairlib.core.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="credential.*bearer_token"):
        _make_adapter(options={"headers": {"bearer_token": "do-not-export"}})


def test_describe_config_preserves_ipv6_host():
    from fairlib.core.interfaces.llm import ModelDescription

    adapter, _ = _make_adapter(model_name="llama3", host="http://[::1]:11434")
    assert adapter.describe_config() == ModelDescription(
        adapter="OllamaAdapter",
        model_name="llama3",
        provider="ollama",
        adapter_kwargs={
            "host": "http://[::1]:11434",
            "vision": False,
            "options": {},
        },
    )


def test_bad_port_rejected_at_construction():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="invalid port"):
        OllamaAdapter("llama3", host="http://ollama:abc")


def test_credentialed_host_rejected():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(
        ConfigurationError, match="must not embed credentials"
    ) as excinfo:
        OllamaAdapter("llama3", host="http://user:hunter2@ollama:11434")
    message = str(excinfo.value)
    assert "hunter2" not in message
    assert "user:" not in message


def test_invalid_host_with_credentials_redacts_password():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="invalid") as excinfo:
        OllamaAdapter("llama3", host="http://user:hunter2@[::1")
    message = str(excinfo.value)
    assert "hunter2" not in message
    assert "user:" not in message


def test_schemeless_userinfo_host_rejected_without_leaking_password():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="http or https") as excinfo:
        OllamaAdapter("llama3", host="user:s3cret@10.0.0.5:11434")
    message = str(excinfo.value)
    assert "s3cret" not in message


def test_bare_host_port_without_scheme_rejected():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="http or https"):
        OllamaAdapter("llama3", host="localhost:11434")


def test_non_http_scheme_rejected():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="http or https"):
        OllamaAdapter("llama3", host="ftp://ollama:11434")


def test_host_without_hostname_rejected():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="invalid"):
        OllamaAdapter("llama3", host="http://:11434")


def test_invalid_port_rejected():
    from fairlib.core.errors import ConfigurationError
    from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

    with pytest.raises(ConfigurationError, match="invalid port"):
        OllamaAdapter("llama3", host="http://localhost:99999")


# ---------------------------------------------------------------------------
# Vision: image carriage into the provider payload
# ---------------------------------------------------------------------------


class TestVisionPayload:
    """Images on a Message are lifted into the payload entry as base64."""

    def test_message_images_become_base64_strings(self):
        import base64

        raw = b"\xff\xd8\xffnot-really-a-jpeg"
        adapter, _ = _make_adapter(vision=True)
        payload = adapter._prepare_payload(
            [Message(role="user", content="describe", images=(raw,))],
            stream=False,
        )
        entry = payload["messages"][0]
        assert entry["images"] == [base64.b64encode(raw).decode("ascii")]
        assert base64.b64decode(entry["images"][0]) == raw

    def test_images_key_absent_when_a_message_carries_none(self):
        adapter, _ = _make_adapter(vision=True)
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False
        )
        assert "images" not in payload["messages"][0]

    def test_text_only_payload_shape_is_unchanged(self):
        # A conversation with no images produces exactly the pre-vision
        # payload: role and content per entry, nothing else.
        adapter, _ = _make_adapter()
        payload = adapter._prepare_payload(
            [
                Message(role="system", content="be brief"),
                Message(role="user", content="hi"),
            ],
            stream=False,
        )
        assert payload["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]

    def test_only_the_carrying_message_gains_the_key(self):
        adapter, _ = _make_adapter(vision=True)
        payload = adapter._prepare_payload(
            [
                Message(role="user", content="plain"),
                Message(role="user", content="look", images=(b"img",)),
            ],
            stream=False,
        )
        assert "images" not in payload["messages"][0]
        assert "images" in payload["messages"][1]

    def test_tool_role_flattening_is_preserved(self):
        adapter, _ = _make_adapter(vision=True)
        payload = adapter._prepare_payload(
            [Message(role="tool", content="Observation: done")], stream=False
        )
        assert payload["messages"][0]["role"] == "system"


class TestVisionCapability:
    """The vision flag rides the capabilities record, never the adapter type."""

    def test_vision_defaults_to_false(self):
        adapter, _ = _make_adapter()
        assert adapter.get_model_capabilities().vision is False

    def test_vision_flag_reaches_capabilities(self):
        adapter, _ = _make_adapter(vision=True)
        assert adapter.get_model_capabilities().vision is True

    def test_vision_flag_reaches_describe_config(self):
        adapter, _ = _make_adapter(host="http://ollama:11434", vision=True)
        assert adapter.describe_config().adapter_kwargs == {
            "host": "http://ollama:11434",
            "vision": True,
            "options": {},
        }


# ---------------------------------------------------------------------------
# One httpx client never crosses event loops
# ---------------------------------------------------------------------------


class TestClientAcrossLoops:
    """A real httpx.AsyncClient binds its pool to the first loop that uses
    it, so the adapter rebuilds it when a call arrives on a different loop;
    test doubles installed on adapter.client are never touched."""

    def test_real_client_is_stable_within_one_loop(self):
        import httpx

        adapter, _ = _make_adapter()
        adapter.client = httpx.AsyncClient()

        async def two_lookups():
            return adapter._live_client(), adapter._live_client()

        first, second = asyncio.run(two_lookups())
        assert first is second
        asyncio.run(adapter.client.aclose())

    def test_real_client_is_replaced_when_the_loop_changes(self):
        import httpx

        adapter, _ = _make_adapter()
        adapter.client = httpx.AsyncClient()

        async def lookup():
            client = adapter._live_client()
            # Flush the scheduled aclose of any displaced client.
            await asyncio.sleep(0)
            return client

        first = asyncio.run(lookup())
        second = asyncio.run(lookup())
        assert first is not second
        assert second is adapter.client
        assert first.is_closed
        asyncio.run(adapter.client.aclose())

    def test_a_test_double_is_never_replaced(self):
        adapter, mocks = _make_adapter()

        async def lookup():
            return adapter._live_client()

        first = asyncio.run(lookup())
        second = asyncio.run(lookup())
        assert first is mocks["client"]
        assert second is mocks["client"]


class TestImageRefusal:
    """A non-vision adapter refuses images on the typed channel."""

    def test_images_without_vision_raise_configuration_error(self):
        from fairlib.core.errors import ConfigurationError

        adapter, _ = _make_adapter(vision=False)
        with pytest.raises(ConfigurationError, match="vision"):
            adapter._prepare_payload(
                [Message(role="user", content="look", images=(b"img",))],
                stream=False,
            )

    def test_vision_adapter_accepts_images(self):
        adapter, _ = _make_adapter(vision=True)
        payload = adapter._prepare_payload(
            [Message(role="user", content="look", images=(b"img",))], stream=False
        )
        assert "images" in payload["messages"][0]


class TestSyncBridgePerCallClient:
    """The sync bridges drive each call on a per-call ephemeral client
    and never mutate or close adapter client state, so one adapter
    instance is safe for concurrent sync calls across threads and an
    installed test double or custom client is never replaced."""

    @staticmethod
    def _instrumented(created):
        # A genuine httpx.AsyncClient subclass whose every instance uses
        # a mock transport and records itself, so a test can assert on
        # exactly which clients a bridge created and closed.
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "ok"}}
            )

        class Instrumented(httpx.AsyncClient):
            def __init__(self, *args, **kwargs):
                kwargs.setdefault("transport", httpx.MockTransport(handler))
                super().__init__(*args, **kwargs)
                created.append(self)

        return Instrumented

    def test_concurrent_invokes_on_a_test_double_leave_it_installed(self):
        import threading

        adapter, mocks = _make_adapter()
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.json.return_value = {"message": {"role": "assistant", "content": "ok"}}
        mocks["client"].post = AsyncMock(return_value=response)

        barrier = threading.Barrier(8)
        results = []

        def call():
            barrier.wait()
            results.append(adapter.invoke([Message(role="user", content="hi")]))

        threads = [threading.Thread(target=call) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(results) == 8
        assert all(reply.content == "ok" for reply in results)
        assert adapter.client is mocks["client"]

    def test_concurrent_invokes_close_every_per_call_client(self):
        import threading

        import httpx

        adapter, _ = _make_adapter()
        created = []
        instrumented = self._instrumented(created)
        installed = instrumented()
        adapter.client = installed

        barrier = threading.Barrier(8)
        results = []
        with patch.object(httpx, "AsyncClient", instrumented):

            def call():
                barrier.wait()
                results.append(adapter.invoke([Message(role="user", content="hi")]))

            threads = [threading.Thread(target=call) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        assert len(results) == 8
        assert all(reply.content == "ok" for reply in results)
        assert adapter.client is installed
        assert not installed.is_closed
        per_call = [client for client in created if client is not installed]
        assert len(per_call) == 8
        assert all(client.is_closed for client in per_call)
        asyncio.run(installed.aclose())

    def test_sequential_invoke_never_consumes_an_installed_httpx_client(self):
        import httpx

        adapter, _ = _make_adapter()
        created = []
        instrumented = self._instrumented(created)
        seen = []

        def counting_handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "installed"}}
            )

        installed = instrumented(transport=httpx.MockTransport(counting_handler))
        adapter.client = installed

        with patch.object(httpx, "AsyncClient", instrumented):
            reply = adapter.invoke([Message(role="user", content="hi")])

        assert reply.content == "ok"
        assert seen == []
        assert not installed.is_closed
        assert adapter.client is installed
        asyncio.run(installed.aclose())

    def test_stream_closes_its_per_call_client(self):
        import httpx

        adapter, _ = _make_adapter()
        created = []
        instrumented = self._instrumented(created)
        installed = instrumented()
        adapter.client = installed

        with patch.object(httpx, "AsyncClient", instrumented):
            chunks = list(adapter.stream([Message(role="user", content="hi")]))

        assert [chunk.content for chunk in chunks] == ["ok"]
        assert adapter.client is installed
        assert not installed.is_closed
        per_call = [client for client in created if client is not installed]
        assert len(per_call) == 1
        assert per_call[0].is_closed
        asyncio.run(installed.aclose())


def test_invoke_error_survives_a_failing_per_call_client_close():
    # The call's own typed error must propagate even when the per-call
    # client's aclose also fails; the close failure is logged, never
    # raised, and the installed client is untouched throughout.
    import httpx

    adapter, _ = _make_adapter()

    class ExplodingClient(httpx.AsyncClient):
        explode = True

        def __init__(self, *args, **kwargs):
            kwargs.setdefault(
                "transport",
                httpx.MockTransport(
                    lambda request: httpx.Response(500, text="server down")
                ),
            )
            super().__init__(*args, **kwargs)

        async def aclose(self):
            if self.explode:
                raise RuntimeError("aclose exploded")
            await super().aclose()

    installed = ExplodingClient()
    installed.explode = False
    adapter.client = installed

    with patch.object(httpx, "AsyncClient", ExplodingClient):
        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message(role="user", content="hi")])

    assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
    assert adapter.client is installed
    assert not installed.is_closed
    asyncio.run(installed.aclose())


class TestUsageMapping:
    """The adapter maps Ollama's usage fields onto the returned Message,
    normalizing done_reason while preserving the raw provider string."""

    def test_usage_is_mapped_from_the_response_body(self):
        from fairlib.core.message import DoneReason

        adapter = _adapter_with_response(
            {
                "model": "conformance-llama",
                "message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 11,
                "eval_count": 7,
                "total_duration": 2_000_000,
                "done_reason": "stop",
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage is not None
        assert reply.usage.prompt_tokens == 11
        assert reply.usage.completion_tokens == 7
        # total_duration is nanoseconds; the record carries milliseconds.
        assert reply.usage.total_duration_ms == 2.0
        assert reply.usage.model == "conformance-llama"
        assert reply.usage.done_reason is DoneReason.STOP
        assert reply.usage.raw_done_reason == "stop"

    def test_length_done_reason_normalizes_to_the_length_sentinel(self):
        from fairlib.core.message import DoneReason

        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": ""},
                "done_reason": "length",
                "prompt_eval_count": 4096,
                "eval_count": 0,
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.raw_done_reason == "length"

    def test_unmapped_done_reason_becomes_other_with_raw_preserved(self):
        from fairlib.core.message import DoneReason

        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "done_reason": "load",
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.done_reason is DoneReason.OTHER
        assert reply.usage.raw_done_reason == "load"

    def test_response_without_usage_fields_yields_no_usage(self):
        adapter = _adapter_with_response(
            {"message": {"role": "assistant", "content": "ok"}}
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage is None


class TestUsageMappingHostileBody:
    """A malformed provider usage field is dropped, never crashes the call:
    the response body is untrusted and telemetry is best-effort."""

    @pytest.mark.parametrize("bad_duration", ["not-a-number", {"ns": 1}, [1, 2], True])
    def test_non_numeric_total_duration_is_dropped_not_raised(self, bad_duration):
        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "total_duration": bad_duration,
                "prompt_eval_count": 5,
                "done_reason": "stop",
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.total_duration_ms is None
        assert reply.usage.prompt_tokens == 5

    @pytest.mark.parametrize("bad_done", [["stop"], {"reason": "stop"}, 7])
    def test_non_string_done_reason_is_dropped_not_raised(self, bad_done):
        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "done_reason": bad_done,
                "eval_count": 3,
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.done_reason is None
        assert reply.usage.raw_done_reason is None
        assert reply.usage.completion_tokens == 3

    @pytest.mark.parametrize("bad_duration", [10**400, float("inf")])
    def test_non_finite_total_duration_is_dropped_not_raised(self, bad_duration):
        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "total_duration": bad_duration,
                "eval_count": 4,
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.total_duration_ms is None
        assert reply.usage.completion_tokens == 4

    def test_dos_magnitude_token_count_is_dropped(self):
        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "prompt_eval_count": 10**4400,
                "eval_count": 6,
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.prompt_tokens is None
        assert reply.usage.completion_tokens == 6

    def test_body_with_only_malformed_usage_yields_no_usage(self):
        adapter = _adapter_with_response(
            {
                "message": {"role": "assistant", "content": "ok"},
                "total_duration": "garbage",
                "prompt_eval_count": "garbage",
            }
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage is None


class TestDefaultOptions:
    """Constructor options ride on every call and a call's kwargs override them."""

    def test_options_are_sent_and_call_kwargs_win(self):
        adapter, mocks = _make_adapter()
        adapter.options = {"num_predict": 4, "temperature": 0.1}
        payload = adapter._prepare_payload(
            [Message(role="user", content="hi")], stream=False, temperature=0.9
        )
        assert payload["options"] == {"num_predict": 4, "temperature": 0.9}

    def test_options_are_a_constructor_kwarg_and_surface_in_describe_config(self):
        with (
            patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", True),
            patch("fairlib.modules.mal.local_llama_adapter.httpx"),
        ):
            from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

            adapter = OllamaAdapter(model_name="llama3", options={"num_predict": 2})
        assert adapter.describe_config().adapter_kwargs["options"] == {"num_predict": 2}
        assert OllamaAdapter(model_name="llama3").options == {}


def test_a_non_serializable_option_value_is_refused_before_the_post():
    """The body travels as JSON, so a value the adapter cannot encode is typed."""
    from fairlib.core.errors import ConfigurationError

    adapter, mocks = _make_adapter()
    with pytest.raises(ConfigurationError, match="JSON-serializable"):
        asyncio.run(
            adapter.ainvoke([Message(role="user", content="hi")], stop={"a", "b"})
        )
    assert not mocks["client"].post.called
