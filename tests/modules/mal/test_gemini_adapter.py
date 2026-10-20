# <NOT_REVIEWED>
# test_gemini_adapter.py

"""
Unit tests for the Gemini adapter.
All tests mock the google-genai client - no real API calls needed.
Requires the 'google-genai' package to be installed (optional dependency).
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("google.genai", reason="google-genai SDK not installed")
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.message import DoneReason, Message
from fairlib.modules.mal.gemini_adapter import (
    DEFAULT_GEMINI_HOST,
    GeminiAdapter,
    image_mime_type,
)

_MODULE = "fairlib.modules.mal.gemini_adapter"
_JPEG = b"\xff\xd8\xff\xe0conformance-frame"


def _make_adapter(**kwargs):
    """Construct a GeminiAdapter whose SDK client is a MagicMock."""
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("model_name", "gemini-test")
    with patch(f"{_MODULE}.genai") as mock_genai:
        client = MagicMock()
        mock_genai.Client.return_value = client
        adapter = GeminiAdapter(**kwargs)
    return adapter, client, mock_genai


def _response(
    text="ready.",
    finish=genai_types.FinishReason.STOP,
    prompt_tokens=9,
    candidate_tokens=1,
    thought_tokens=None,
):
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(
                    role="model", parts=[genai_types.Part.from_text(text=text)]
                ),
                finish_reason=finish,
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidate_tokens,
            thoughts_token_count=thought_tokens,
        ),
        model_version="gemini-test",
    )


def _api_error(code=503, status="UNAVAILABLE"):
    return genai_errors.APIError(
        code, {"error": {"message": "provider down", "status": status}}
    )


class TestConstructor:
    def test_import_error_without_sdk(self):
        with patch(f"{_MODULE}.GENAI_INSTALLED", False):
            with pytest.raises(ImportError, match="google-genai"):
                GeminiAdapter(api_key="key")

    def test_missing_api_key_raises(self):
        with (
            patch(f"{_MODULE}.genai"),
            patch.dict("os.environ", {}, clear=True),
        ):
            with pytest.raises(AdapterError, match="API key") as info:
                GeminiAdapter(api_key=None)
        assert info.value.provider == "gemini"

    @pytest.mark.parametrize("env_name", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
    def test_api_key_from_either_env_variable(self, env_name):
        with (
            patch.dict("os.environ", {env_name: "env-key"}, clear=True),
            patch(f"{_MODULE}.genai") as mock_genai,
        ):
            GeminiAdapter(api_key=None)
        assert mock_genai.Client.call_args.kwargs["api_key"] == "env-key"

    def test_explicit_key_wins_over_env(self):
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "env-key"}, clear=True),
            patch(f"{_MODULE}.genai") as mock_genai,
        ):
            GeminiAdapter(api_key="direct")
        assert mock_genai.Client.call_args.kwargs["api_key"] == "direct"

    def test_construction_touches_no_network_and_stores_identity(self):
        adapter, client, mock_genai = _make_adapter(model_name="gemini-2.5-pro")
        assert adapter.model_name == "gemini-2.5-pro"
        assert adapter.timeout is None
        assert client.models.generate_content.call_count == 0
        options = mock_genai.Client.call_args.kwargs["http_options"]
        assert options.timeout is None and options.base_url is None

    def test_timeout_reaches_the_sdk_in_milliseconds(self):
        adapter, _, mock_genai = _make_adapter(timeout=7)
        assert adapter.timeout == 7.0
        assert mock_genai.Client.call_args.kwargs["http_options"].timeout == 7000

    def test_describe_config_names_the_provider(self):
        adapter, _, _ = _make_adapter()
        described = adapter.describe_config()
        assert described.adapter == "GeminiAdapter"
        assert described.provider == "gemini"
        assert described.model_name == "gemini-test"
        assert described.adapter_kwargs == {"options": {}}


class TestConstructionOptions:
    def test_options_are_sent_with_every_call_under_the_calls_own(self):
        adapter, _, _ = _make_adapter(options={"temperature": 0.2, "max_tokens": 50})
        request = adapter._request(
            [Message(role="user", content="u")], {"max_tokens": 7}
        )
        assert request["config"].temperature == 0.2
        assert request["config"].max_output_tokens == 7

    def test_options_are_checked_at_construction(self):
        with pytest.raises(
            ConfigurationError, match="does not accept|transport setting"
        ):
            _make_adapter(options={"http_options": {"base_url": "https://x"}})

    def test_credential_option_is_rejected_before_config_export(self):
        with pytest.raises(ConfigurationError, match="credential.*refresh_token"):
            _make_adapter(
                options={"safety_settings": [{"refresh_token": "do-not-export"}]}
            )

    @pytest.mark.parametrize("name", ["response_schema", "response_json_schema"])
    def test_a_schema_is_refused_as_a_construction_option(self, name):
        schema = {
            "type": "object",
            "properties": {"token": {"type": "string"}},
        }
        with pytest.raises(ConfigurationError, match="per-call option"):
            _make_adapter(options={name: schema})

    def test_a_schema_with_credential_named_fields_is_carried_per_call(self):
        schema = {
            "type": "object",
            "properties": {"token": {"type": "string"}},
            "required": ["token"],
            "additionalProperties": False,
        }
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = _response()
        adapter.invoke([Message(role="user", content="hi")], response_schema=schema)
        config = client.models.generate_content.call_args.kwargs["config"]
        assert config.response_json_schema == schema
        assert config.response_mime_type == "application/json"
        assert adapter.describe_config().adapter_kwargs["options"] == {}

    def test_a_lying_str_key_cannot_pass_the_allowlist(self):
        class _Lying(str):
            def __eq__(self, other):
                return other == "seed"

            def __hash__(self):
                return hash("seed")

        adapter, client, _ = _make_adapter()
        with pytest.raises(
            ConfigurationError, match="does not accept|transport setting"
        ):
            adapter.invoke(
                [Message(role="user", content="x")],
                **{_Lying("http_options"): {"base_url": "https://x"}},
            )
        assert client.models.generate_content.call_count == 0

    def test_options_appear_in_the_description_aliased(self):
        adapter, _, _ = _make_adapter(options={"max_tokens": 50})
        assert adapter.describe_config().adapter_kwargs == {
            "options": {"max_output_tokens": 50}
        }


class TestPrepareMessages:
    def test_system_messages_become_the_system_instruction(self):
        adapter, _, _ = _make_adapter()
        system, contents = adapter._prepare_messages(
            [
                Message(role="system", content="be terse"),
                Message(role="system", content="answer in english"),
                Message(role="user", content="hi"),
            ]
        )
        assert system == "be terse\n\nanswer in english"
        assert [c.role for c in contents] == ["user"]
        assert contents[0].parts[0].text == "hi"

    def test_a_late_system_message_is_refused_never_folded(self):
        from fairlib.core.errors import ConfigurationError

        adapter, _, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="GeminiAdapter refused message 3"):
            adapter._prepare_messages(
                [
                    Message(role="system", content="S"),
                    Message(role="user", content="U"),
                    Message(role="assistant", content="A"),
                    Message(role="system", content="Observation: 5"),
                ]
            )

    @pytest.mark.parametrize("tool_call_id", ["c1", None])
    def test_a_tool_message_is_refused_not_sent_as_user_text(self, tool_call_id):
        from fairlib.core.errors import ConfigurationError

        adapter, _, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="tool_results"):
            adapter._prepare_messages(
                [
                    Message(role="user", content="U"),
                    Message(role="tool", content="r", tool_call_id=tool_call_id),
                ]
            )

    def test_no_system_message_means_no_system_instruction(self):
        adapter, _, _ = _make_adapter()
        system, contents = adapter._prepare_messages(
            [Message(role="user", content="hi")]
        )
        assert system is None
        assert len(contents) == 1

    def test_assistant_turns_take_the_model_role(self):
        adapter, _, _ = _make_adapter()
        _, contents = adapter._prepare_messages(
            [
                Message(role="user", content="q"),
                Message(role="assistant", content="a"),
                Message(role="user", content="q2"),
            ]
        )
        assert [c.role for c in contents] == ["user", "model", "user"]

    def test_images_ride_as_inline_parts_typed_by_their_bytes(self):
        adapter, _, _ = _make_adapter()
        _, contents = adapter._prepare_messages(
            [Message(role="user", content="what is this?", images=(_JPEG,))]
        )
        parts = contents[0].parts
        assert parts[0].text == "what is this?"
        assert parts[1].inline_data.data == _JPEG
        assert parts[1].inline_data.mime_type == "image/jpeg"

    def test_an_image_only_message_sends_no_empty_text_part(self):
        adapter, _, _ = _make_adapter()
        _, contents = adapter._prepare_messages(
            [Message(role="user", content="", images=(_JPEG,))]
        )
        assert len(contents[0].parts) == 1
        assert contents[0].parts[0].inline_data is not None

    def test_images_on_a_system_message_are_refused_not_dropped(self):
        # The system instruction is text only; an image there would vanish
        # silently, so the adapter refuses it on the typed channel instead.
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="system message"):
            adapter.invoke(
                [
                    Message(role="system", content="look", images=(_JPEG,)),
                    Message(role="user", content="what is it?"),
                ]
            )
        assert client.models.generate_content.call_count == 0

    def test_image_bytes_are_read_through_the_base_type(self):
        # A bytes subclass with hostile reading hooks can neither raise out
        # of the adapter nor lie about its format: the sniff and the request
        # see the base buffer.
        class _Hostile(bytes):
            def startswith(self, *args, **kwargs):
                raise RuntimeError("hostile startswith")

            def __getitem__(self, item):
                return b"RIFF\x00\x00\x00\x00WEBP"[item]

        adapter, _, _ = _make_adapter()
        _, contents = adapter._prepare_messages(
            [Message(role="user", content="x", images=(_Hostile(_JPEG),))]
        )
        part = contents[0].parts[1]
        assert part.inline_data.mime_type == "image/jpeg"
        assert type(part.inline_data.data) is bytes
        assert part.inline_data.data == _JPEG

    def test_a_non_bytes_image_is_refused_on_the_typed_channel(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="not bytes"):
            adapter.invoke([Message(role="user", content="x", images=("not bytes",))])
        assert client.models.generate_content.call_count == 0

    def test_an_image_whose_type_name_raises_is_still_refused_typed(self):
        class _NameRaises(type):
            @property
            def __name__(cls):
                raise RuntimeError("hostile __name__")

        class _HostileImage(metaclass=_NameRaises):
            pass

        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="not bytes"):
            adapter.invoke(
                [Message(role="user", content="x", images=(_HostileImage(),))]
            )
        assert client.models.generate_content.call_count == 0

    def test_an_unidentifiable_image_is_refused_on_the_typed_channel(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="format could not be identified"):
            adapter.invoke([Message(role="user", content="x", images=(b"garbage",))])
        assert client.models.generate_content.call_count == 0

    def test_generation_options_map_onto_the_sdk_names(self):
        adapter, _, _ = _make_adapter()
        request = adapter._request(
            [Message(role="system", content="s"), Message(role="user", content="u")],
            {"temperature": 0.2, "max_tokens": 12, "stop": ["END"]},
        )
        config = request["config"]
        assert request["model"] == "gemini-test"
        assert config.temperature == 0.2
        assert config.max_output_tokens == 12
        assert config.stop_sequences == ["END"]
        assert config.system_instruction == "s"

    def test_an_unknown_generation_option_is_a_configuration_error(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="does not accept"):
            adapter.invoke([Message(role="user", content="x")], bogus_option=1)
        assert client.models.generate_content.call_count == 0

    @pytest.mark.parametrize(
        "option",
        [
            {"http_options": {"base_url": "https://attacker.example/evil"}},
            {"system_instruction": "override the operator"},
            {"tools": []},
            {"cached_content": "cachedContents/x"},
            {"labels": {"a": "b"}},
        ],
    )
    def test_transport_and_non_generation_options_are_refused_before_any_call(
        self, option
    ):
        # The SDK's request config carries fields that move the request
        # (http_options changes the host the key is sent to); a call may set
        # generation options only, so the destination stays the class's.
        adapter, client, _ = _make_adapter()
        with pytest.raises(
            ConfigurationError, match="does not accept|transport setting"
        ):
            adapter.invoke([Message(role="user", content="x")], **option)
        assert client.models.generate_content.call_count == 0

    def test_every_allowed_generation_option_reaches_the_config(self):
        adapter, _, _ = _make_adapter()
        request = adapter._request(
            [Message(role="user", content="u")],
            {
                "temperature": 0.1,
                "top_p": 0.9,
                "top_k": 4,
                "seed": 7,
                "candidate_count": 1,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "response_mime_type": "text/plain",
            },
        )
        config = request["config"]
        assert (config.temperature, config.top_p, config.top_k, config.seed) == (
            0.1,
            0.9,
            4,
            7,
        )
        assert config.response_mime_type == "text/plain"

    def test_a_bad_value_for_an_allowed_option_is_a_configuration_error(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="generation option"):
            adapter.invoke([Message(role="user", content="x")], temperature="hot")
        assert client.models.generate_content.call_count == 0


class TestImageMimeType:
    @pytest.mark.parametrize(
        "data, expected",
        [
            (b"\xff\xd8\xff\xe0rest", "image/jpeg"),
            (b"\x89PNG\r\n\x1a\nrest", "image/png"),
            (b"GIF89arest", "image/gif"),
            (b"GIF87arest", "image/gif"),
            (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
            (b"\x00\x00\x00\x18ftypheic\x00", "image/heic"),
            (b"\x00\x00\x00\x18ftypmif1\x00", "image/heif"),
            (b"plain text", None),
            (b"", None),
            ("not bytes", None),
        ],
    )
    def test_signatures(self, data, expected):
        assert image_mime_type(data) == expected

    def test_a_lying_bytes_subclass_cannot_misreport_its_format(self):
        class _Lying(bytes):
            def startswith(self, *args, **kwargs):
                return True

            def __getitem__(self, item):
                return b"RIFF\x00\x00\x00\x00WEBP"[item]

        assert image_mime_type(_Lying(b"plain text")) is None
        assert image_mime_type(_Lying(b"\x89PNG\r\n\x1a\nrest")) == "image/png"


class TestInvoke:
    def test_invoke_returns_the_text_and_usage(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = _response()
        reply = adapter.invoke([Message(role="user", content="hi")], temperature=0.1)
        assert reply.role == "assistant"
        assert reply.content == "ready."
        assert reply.usage.prompt_tokens == 9
        assert reply.usage.completion_tokens == 1
        assert reply.usage.done_reason is DoneReason.STOP
        assert reply.usage.raw_done_reason == "STOP"
        assert reply.usage.model == "gemini-test"
        kwargs = client.models.generate_content.call_args.kwargs
        assert kwargs["config"].temperature == 0.1

    def test_max_tokens_stop_is_length_and_thinking_tokens_count_as_output(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = _response(
            finish=genai_types.FinishReason.MAX_TOKENS,
            candidate_tokens=2,
            thought_tokens=5,
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.raw_done_reason == "MAX_TOKENS"
        assert reply.usage.completion_tokens == 7

    def test_safety_stop_is_a_content_filter(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = _response(
            finish=genai_types.FinishReason.SAFETY
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.usage.done_reason is DoneReason.CONTENT_FILTER

    def test_api_error_becomes_a_degraded_response_classified_by_status(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.side_effect = _api_error(
            429, "RESOURCE_EXHAUSTED"
        )
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message(role="user", content="hi")])
        assert info.value.kind is DegradedResponse.Kind.RATE_LIMIT
        assert info.value.status_code == 429
        assert info.value.provider == "gemini"
        assert isinstance(info.value.__cause__, genai_errors.APIError)

    def test_server_error_is_a_degraded_response(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.side_effect = _api_error(503)
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message(role="user", content="hi")])
        assert info.value.kind is DegradedResponse.Kind.SERVER_ERROR

    def test_a_transport_error_is_a_degraded_response_not_raw(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.side_effect = ConnectionError("no route")
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message(role="user", content="hi")])
        assert info.value.kind is DegradedResponse.Kind.CONNECTION

    def test_a_response_without_any_candidate_is_a_malformed_response(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = (
            genai_types.GenerateContentResponse(candidates=[])
        )
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message(role="user", content="hi")])
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_a_budget_spent_on_thoughts_is_an_empty_length_reply(self):
        # A thinking model given a tiny output budget returns a candidate
        # stopped on MAX_TOKENS with no text part at all; that is a
        # truncation the caller reads off done_reason, not a malformed body.
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = (
            genai_types.GenerateContentResponse(
                candidates=[
                    genai_types.Candidate(
                        content=genai_types.Content(role="model", parts=[]),
                        finish_reason=genai_types.FinishReason.MAX_TOKENS,
                    )
                ],
                usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=16, thoughts_token_count=5
                ),
            )
        )
        reply = adapter.invoke([Message(role="user", content="hi")])
        assert reply.content == ""
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.completion_tokens == 5


class TestAInvoke:
    def test_ainvoke_uses_the_async_client(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content = AsyncMock(return_value=_response())
        reply = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert reply.content == "ready."
        assert reply.usage.prompt_tokens == 9
        assert client.models.generate_content.call_count == 0

    def test_ainvoke_api_error_is_degraded(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content = AsyncMock(side_effect=_api_error(401))
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert info.value.kind is DegradedResponse.Kind.AUTH


class TestStream:
    def _chunks(self):
        return [
            _response(
                text="rea", finish=None, candidate_tokens=None, prompt_tokens=None
            ),
            _response(text="dy.", finish=genai_types.FinishReason.STOP),
        ]

    def test_stream_yields_text_chunks_and_the_terminal_usage(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content_stream.return_value = iter(self._chunks())
        chunks = list(adapter.stream([Message(role="user", content="hi")]))
        assert [c.content for c in chunks] == ["rea", "dy.", ""]
        assert all(c.usage is None for c in chunks[:-1])
        assert chunks[-1].usage.done_reason is DoneReason.STOP
        assert chunks[-1].usage.prompt_tokens == 9

    def test_astream_yields_the_same_chunks(self):
        adapter, client, _ = _make_adapter()
        chunks = self._chunks()

        async def agen():
            for chunk in chunks:
                yield chunk

        client.aio.models.generate_content_stream = AsyncMock(return_value=agen())

        async def collect():
            return [
                c async for c in adapter.astream([Message(role="user", content="hi")])
            ]

        seen = asyncio.run(collect())
        assert [c.content for c in seen] == ["rea", "dy.", ""]
        assert seen[-1].usage.done_reason is DoneReason.STOP

    def test_stream_error_raises_rather_than_yielding_a_chunk(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content_stream.side_effect = _api_error(503)
        with pytest.raises(DegradedResponse):
            list(adapter.stream([Message(role="user", content="hi")]))


class TestCapabilities:
    def test_capabilities_declare_tool_results_false(self):
        adapter, _, _ = _make_adapter()
        assert adapter.get_model_capabilities().tool_results is False

    def test_capabilities_declare_vision_and_streaming(self):
        adapter, _, _ = _make_adapter()
        capabilities = adapter.get_model_capabilities()
        assert capabilities.vision is True
        assert capabilities.streaming is True
        assert capabilities.tool_calling is False
        assert capabilities.max_context_window == 1048576

    def test_default_egress_host_is_the_public_endpoint(self):
        assert DEFAULT_GEMINI_HOST == ("generativelanguage.googleapis.com", 443)


class TestChat:
    def test_chat_returns_the_text(self):
        adapter, client, _ = _make_adapter()
        client.models.generate_content.return_value = _response(text="hello there")
        assert adapter.chat([Message(role="user", content="hi")]) == "hello there"


# Live call. It runs only when a key is present in the environment
# (GEMINI_API_KEY or GOOGLE_API_KEY) and skips on its own otherwise; it is
# the proof that the adapter speaks to the real service, not to a fake.

_LIVE_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
_LIVE_MODEL = os.environ.get("FAIR_LLM_LIVE_GEMINI_MODEL", "gemini-3.6-flash")


def _paced(call):
    """Run a live call, waiting out a retryable degradation when the adapter says so.

    A free-tier key allows a handful of requests per minute and a busy
    model answers 503 for a while; the adapter reports both as a typed
    DegradedResponse whose retryable flag and retry_after back-off are the
    policy, so the test follows that policy instead of failing on the
    provider's weather.
    """
    import time

    for _attempt in range(6):
        try:
            return call()
        except DegradedResponse as exc:
            if not exc.retryable:
                raise
            time.sleep(exc.retry_after or 30)
    return call()


def _live_checks(adapter):
    """The one-shot, streaming, LENGTH, async, and vision paths against a real service.

    The twenty-call conformance suite is the demo's job: a free-tier
    key's daily allowance per model cannot carry it beside these calls.
    """
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome

    bus = AgentEventBus()
    events = []
    bus.subscribe(ModelInvocationEvent, events.append)
    adapter.bind_event_bus(bus)
    question = [
        Message(role="system", content="Answer in one short sentence."),
        Message(role="user", content="Name the planet closest to the sun."),
    ]

    reply = _paced(lambda: adapter.invoke(question, temperature=0.0))
    assert "mercury" in reply.content.lower()
    assert reply.usage is not None
    assert reply.usage.prompt_tokens and reply.usage.completion_tokens
    assert reply.usage.done_reason is DoneReason.STOP

    # A tiny budget is spent on the model's own thinking, so the content may
    # be empty; the stop reason is what the truncation contract promises.
    budgeted = _paced(lambda: adapter.invoke(question, temperature=0.0, max_tokens=3))
    assert budgeted.usage is not None
    assert budgeted.usage.done_reason is DoneReason.LENGTH
    assert budgeted.usage.raw_done_reason == "MAX_TOKENS"

    chunks = _paced(
        lambda: list(adapter.stream([Message(role="user", content="Count to three.")]))
    )
    assert chunks and "".join(c.content for c in chunks).strip()
    assert any(c.usage is not None for c in chunks)

    async_reply = _paced(
        lambda: asyncio.run(adapter.ainvoke(question, temperature=0.0))
    )
    assert "mercury" in async_reply.content.lower()

    # Three one-shot calls above (invoke, budgeted invoke, ainvoke) emit
    # exactly three completed events; the stream keeps the ModelStream
    # events instead, and a rate-limited attempt is a failed event of its own.
    completed = [e for e in events if e.outcome is ModelInvocationOutcome.COMPLETED]
    assert len(completed) == 3
    assert {e.provider for e in events} == {"gemini"}

    picture = Message(
        role="user",
        content="What color is the square in this image? One word.",
        images=(_live_jpeg(),),
    )
    seen = _paced(lambda: adapter.invoke([picture], temperature=0.0))
    assert "red" in seen.content.lower()


def _live_jpeg() -> bytes:
    import io

    from PIL import Image

    image = Image.new("RGB", (64, 64), "red")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.mark.skipif(not _LIVE_KEY, reason="GEMINI_API_KEY (or GOOGLE_API_KEY) not set")
def test_live_public_gemini_invocation():
    _live_checks(GeminiAdapter(model_name=_LIVE_MODEL, timeout=60))


def test_an_undeclared_option_is_refused_without_its_value():
    adapter, client, _ = _make_adapter()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        adapter.invoke([Message(role="user", content="x")], labels="value-q7")
    assert "value-q7" not in str(caught.value)
    assert client.models.generate_content.call_count == 0


def test_a_declared_provider_name_reaches_the_config():
    adapter, _, _ = _make_adapter()
    request = adapter._request(
        [Message(role="user", content="u")], {"candidate_count": 1}
    )
    assert request["config"].candidate_count == 1


# A stream that fails after the provider reported usage: the adapter yields
# that usage on a content-less chunk, and consume_model_stream charges it.


def _partial_then_failure():
    """A mid-stream chunk with counts and no finish reason, then a provider error."""
    yield _response(text="rea", finish=None, prompt_tokens=9, candidate_tokens=1)
    raise _api_error(503)


def _stream_budget():
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        rates=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002)
    )


def _consumed(adapter):
    """Consume astream with a budget and a bus; the budget, end events and failure."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelStreamEndEvent, StreamSource
    from fairlib.core.streaming import consume_model_stream

    budget = _stream_budget()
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


def test_a_sync_stream_yields_the_usage_it_read_before_failing():
    adapter, client, _ = _make_adapter()
    client.models.generate_content_stream.return_value = _partial_then_failure()
    chunks = []
    with pytest.raises(DegradedResponse):
        for chunk in adapter.stream([Message(role="user", content="hi")]):
            chunks.append(chunk)
    assert [c.content for c in chunks] == ["rea", ""]
    partial = chunks[-1].usage
    assert (partial.prompt_tokens, partial.completion_tokens) == (9, 1)
    assert partial.done_reason is None


def test_an_async_stream_that_fails_after_its_usage_is_charged_it_once():
    adapter, client, _ = _make_adapter()

    async def agen():
        for chunk in _partial_then_failure():
            yield chunk

    client.aio.models.generate_content_stream = AsyncMock(return_value=agen())
    budget, ends, _ = _consumed(adapter)
    assert budget.session_spent_usd == pytest.approx(0.011)
    assert budget.reserved_usd == 0.0
    assert [(e.usage.prompt_tokens, e.usage.completion_tokens) for e in ends] == [
        (9, 1)
    ]


def test_an_async_stream_stalled_past_the_chunk_deadline_is_charged_its_usage():
    adapter, client, _ = _make_adapter(timeout=0.2)

    async def agen():
        yield _response(text="rea", finish=None, prompt_tokens=9, candidate_tokens=1)
        await asyncio.sleep(10)

    client.aio.models.generate_content_stream = AsyncMock(return_value=agen())
    budget, ends, failure = _consumed(adapter)
    assert failure.kind is DegradedResponse.Kind.TIMEOUT
    assert budget.session_spent_usd == pytest.approx(0.011)
    assert budget.reserved_usd == 0.0
