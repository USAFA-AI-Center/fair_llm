# test_ollama_adapter.py

"""
Unit tests for the Ollama (local_llama) adapter.
All tests mock httpx — no real Ollama server needed.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fairlib.core.errors import DegradedResponse
from fairlib.core.message import Message

# ---------------------------------------------------------------------------
# Helper to build a mock adapter
# ---------------------------------------------------------------------------


def _make_adapter(model_name="llama3", host="http://localhost:11434", vision=False):
    """Construct an OllamaAdapter with a mocked httpx.AsyncClient."""
    with (
        patch("fairlib.modules.mal.local_llama_adapter.HTTPX_INSTALLED", True),
        patch("fairlib.modules.mal.local_llama_adapter.httpx") as mock_httpx,
    ):
        mock_client = MagicMock()
        mock_httpx.AsyncClient.return_value = mock_client

        from fairlib.modules.mal.local_llama_adapter import OllamaAdapter

        adapter = OllamaAdapter(model_name=model_name, host=host, vision=vision)

        return adapter, {
            "httpx": mock_httpx,
            "client": mock_client,
        }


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
    def test_invoke_delegates_to_ainvoke(self):
        adapter, _ = _make_adapter()
        with patch.object(adapter, "ainvoke", new_callable=AsyncMock) as mock_ainvoke:
            mock_ainvoke.return_value = Message(role="assistant", content="sync reply")
            result = adapter.invoke([Message(role="user", content="hi")])
            assert result.content == "sync reply"


# TestGetModelCapabilities


class TestGetModelCapabilities:
    def test_capabilities(self):
        adapter, _ = _make_adapter()
        caps = adapter.get_model_capabilities()
        assert caps["function_calling"] is False
        assert caps["tool_calling"] is False
        assert caps["supports_streaming"] is True
        assert caps["supports_async"] is True


def test_describe_config():
    from fairlib.core.interfaces.llm import ModelDescription

    adapter, _ = _make_adapter(model_name="llama3", host="http://ollama:11434")
    assert adapter.describe_config() == ModelDescription(
        adapter="OllamaAdapter",
        model_name="llama3",
        provider="ollama",
        adapter_kwargs={"host": "http://ollama:11434", "vision": False},
    )


def test_describe_config_preserves_ipv6_host():
    from fairlib.core.interfaces.llm import ModelDescription

    adapter, _ = _make_adapter(model_name="llama3", host="http://[::1]:11434")
    assert adapter.describe_config() == ModelDescription(
        adapter="OllamaAdapter",
        model_name="llama3",
        provider="ollama",
        adapter_kwargs={"host": "http://[::1]:11434", "vision": False},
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
    """The vision flag rides the capability dict, never the adapter type."""

    def test_vision_defaults_to_false(self):
        adapter, _ = _make_adapter()
        assert adapter.get_model_capabilities()["vision"] is False

    def test_vision_flag_reaches_capabilities(self):
        adapter, _ = _make_adapter(vision=True)
        assert adapter.get_model_capabilities()["vision"] is True

    def test_vision_flag_reaches_describe_config(self):
        adapter, _ = _make_adapter(host="http://ollama:11434", vision=True)
        assert adapter.describe_config().adapter_kwargs == {
            "host": "http://ollama:11434",
            "vision": True,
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
            return adapter._live_client()

        first = asyncio.run(lookup())
        second = asyncio.run(lookup())
        assert first is not second
        assert second is adapter.client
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


class TestSyncBridgeClientTeardown:
    """The sync bridges close a real client bound to their private loop,
    so teardown is orderly rather than a garbage-collector warning."""

    def test_invoke_closes_and_replaces_its_private_client(self):
        import httpx

        adapter, _ = _make_adapter()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "ok"}}
            )

        first = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        adapter.client = first
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.content == "ok"
        assert first.is_closed
        assert adapter.client is not first
        assert adapter._client_loop is None

    def test_invoke_leaves_a_test_double_untouched(self):
        adapter, mocks = _make_adapter()
        response = MagicMock()
        response.raise_for_status = MagicMock()
        response.json.return_value = {"message": {"role": "assistant", "content": "ok"}}
        mocks["client"].post = AsyncMock(return_value=response)
        adapter.invoke([Message(role="user", content="hi")])
        assert adapter.client is mocks["client"]


def test_invoke_error_survives_a_failing_client_close():
    # The call's own typed error must propagate even when teardown's
    # aclose also fails; the close failure is logged, never raised.
    import httpx

    adapter, _ = _make_adapter()

    class ExplodingClient(httpx.AsyncClient):
        async def aclose(self):
            raise RuntimeError("aclose exploded")

    adapter.client = ExplodingClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(500, text="server down")
        )
    )
    with pytest.raises(DegradedResponse) as ei:
        adapter.invoke([Message(role="user", content="hi")])
    assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
    assert isinstance(adapter.client, httpx.AsyncClient)
    assert adapter._client_loop is None
