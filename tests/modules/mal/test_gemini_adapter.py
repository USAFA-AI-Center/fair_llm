# tests/modules/mal/test_gemini_adapter.py

"""
Unit tests for the Gemini adapter.
The tests mock the google-genai client, except those that run the real one against
a local server to read what it sends. No test calls the API.
Requires the 'google-genai' package to be installed (optional dependency).
"""

import asyncio
import base64
import os
import threading
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("google.genai", reason="google-genai SDK not installed")
from google.genai import errors as genai_errors
from google.genai import types as genai_types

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
from fairlib.modules.mal.gemini_adapter import (
    DEFAULT_GEMINI_HOST,
    GeminiAdapter,
    image_mime_type,
)
from tests.fake_adapter import collected
from tests.modules.mal.http_stub import REPLY_TEXT, running_stub

_MODULE = "fairlib.modules.mal.gemini_adapter"
_JPEG = b"\xff\xd8\xff\xe0conformance-frame"


def _make_bare(**kwargs):
    """Construct a GeminiAdapter whose SDK client is a MagicMock."""
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("model_name", "gemini-test")
    with patch(f"{_MODULE}.genai") as mock_genai:
        client = MagicMock()
        client.aio.models.generate_content = AsyncMock()
        client.aio.models.generate_content_stream = AsyncMock()
        mock_genai.Client.return_value = client
        adapter = GeminiAdapter(**kwargs)
    return adapter, client, mock_genai


def _make_adapter(options=None, timeout=None, **kwargs):
    """A ChatModel over a GeminiAdapter whose SDK client is a MagicMock."""
    adapter, client, mock_genai = _make_bare(**kwargs)
    return ChatModel(adapter, options=options, timeout=timeout), client, mock_genai


def _arguments(adapter, messages, **options):
    """The generate_content arguments prepare gives for messages and options."""
    request = ModelRequest(tuple(messages), options=options)
    return adapter.prepare(request, stream=False).payload["request"]


def _split(adapter, messages):
    """The system instruction and the contents prepare gives for messages."""
    arguments = _arguments(adapter, messages)
    return arguments["config"].get("system_instruction"), arguments["contents"]


async def _played(chunks):
    for chunk in chunks:
        yield chunk


def _response(
    text: str = "ready.",
    finish: Optional[genai_types.FinishReason] = genai_types.FinishReason.STOP,
    prompt_tokens: Optional[int] = 9,
    candidate_tokens: Optional[int] = 1,
    thought_tokens: Optional[int] = None,
) -> genai_types.GenerateContentResponse:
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
        adapter, client, mock_genai = _make_bare(model_name="gemini-2.5-pro")
        assert adapter.model_name == "gemini-2.5-pro"
        assert client.aio.models.generate_content.call_count == 0
        options = mock_genai.Client.call_args.kwargs["http_options"]
        assert options.timeout is None and options.base_url is None

    def test_describe_config_names_the_provider(self):
        adapter, _, _ = _make_bare()
        described = adapter.describe_config()
        assert described.adapter == "GeminiAdapter"
        assert described.provider == "gemini"
        assert described.model_name == "gemini-test"
        assert described.adapter_kwargs == {}


class TestConstructionOptions:
    def test_options_are_sent_with_every_call_under_the_calls_own(self):
        adapter, client, _ = _make_adapter(
            options={"temperature": 0.2, "max_tokens": 50}
        )
        client.aio.models.generate_content.return_value = _response()
        asyncio.run(adapter.ainvoke([Message.user("u")], max_tokens=7))
        config = client.aio.models.generate_content.call_args.kwargs["config"]
        assert config["temperature"] == 0.2
        assert config["max_output_tokens"] == 7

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
        client.aio.models.generate_content.return_value = _response()
        asyncio.run(adapter.ainvoke([Message.user("hi")], response_schema=schema))
        config = client.aio.models.generate_content.call_args.kwargs["config"]
        assert config["response_json_schema"] == schema
        assert config["response_mime_type"] == "application/json"
        assert adapter.describe_config().adapter_kwargs == {}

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
            asyncio.run(
                adapter.ainvoke(
                    [Message.user("x")],
                    **{_Lying("http_options"): {"base_url": "https://x"}},
                )
            )
        assert client.aio.models.generate_content.call_count == 0

    def test_a_synonym_appears_in_the_description_under_its_neutral_name(self):
        adapter, _, _ = _make_adapter(options={"max_output_tokens": 50})
        assert adapter.describe_config().adapter_kwargs == {
            "options": {"max_tokens": 50}
        }


class TestPrepareMessages:
    def test_system_messages_become_the_system_instruction(self):
        adapter, _, _ = _make_bare()
        system, contents = _split(
            adapter,
            [
                Message.system("be terse"),
                Message.system("answer in english"),
                Message.user("hi"),
            ],
        )
        assert system == "be terse\n\nanswer in english"
        assert [c["role"] for c in contents] == ["user"]
        assert contents[0]["parts"][0]["text"] == "hi"

    def test_a_late_system_message_is_refused_never_folded(self):
        from fairlib.core.errors import ConfigurationError

        adapter, _, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="GeminiAdapter refused message 3"):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message.system("S"),
                        Message.user("U"),
                        Message.assistant("A"),
                        Message.system("Observation: 5"),
                    ]
                )
            )

    @pytest.mark.parametrize("tool_call_id", ["c1", None])
    def test_a_tool_message_is_refused_not_sent_as_user_text(self, tool_call_id):
        from fairlib.core.errors import ConfigurationError

        adapter, _, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="tool_results"):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message.user("U"),
                        Message.tool_result(tool_call_id, "r"),
                    ]
                )
            )

    def test_no_system_message_means_no_system_instruction(self):
        adapter, _, _ = _make_bare()
        system, contents = _split(adapter, [Message.user("hi")])
        assert system is None
        assert len(contents) == 1

    def test_assistant_turns_take_the_model_role(self):
        adapter, _, _ = _make_bare()
        _, contents = _split(
            adapter,
            [
                Message.user("q"),
                Message.assistant("a"),
                Message.user("q2"),
            ],
        )
        assert [c["role"] for c in contents] == ["user", "model", "user"]

    def test_images_ride_as_inline_parts_typed_by_their_bytes(self):
        """The bytes win over the block's stated type, since a provider needs the true one."""
        adapter, _, _ = _make_bare()
        _, contents = _split(
            adapter,
            [
                Message(
                    role="user",
                    content=(
                        TextBlock("what is this?"),
                        MediaBlock("image/png", _JPEG),
                    ),
                )
            ],
        )
        parts = contents[0]["parts"]
        assert parts[0]["text"] == "what is this?"
        assert parts[1]["inline_data"]["data"] == _JPEG
        assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"

    def test_an_image_only_message_sends_no_empty_text_part(self):
        adapter, _, _ = _make_bare()
        _, contents = _split(
            adapter,
            [
                Message(
                    role="user", content=(TextBlock(""), MediaBlock("image/png", _JPEG))
                )
            ],
        )
        assert len(contents[0]["parts"]) == 1
        assert contents[0]["parts"][0]["inline_data"] is not None

    def test_images_on_a_system_message_are_refused_not_dropped(self):
        # The system instruction is text only; an image there would vanish
        # silently, so the adapter refuses it on the typed channel instead.
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="system message"):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message(
                            role="system",
                            content=(TextBlock("look"), MediaBlock("image/png", _JPEG)),
                        ),
                        Message.user("what is it?"),
                    ]
                )
            )
        assert client.aio.models.generate_content.call_count == 0

    def test_image_bytes_are_read_through_the_base_type(self):
        # A bytes subclass with hostile reading hooks can neither raise out
        # of the adapter nor lie about its format: the sniff and the request
        # see the base buffer, and the bytes win over the block's stated type.
        class _Hostile(bytes):
            def startswith(self, *args, **kwargs):
                raise RuntimeError("hostile startswith")

            def __getitem__(self, item):
                return b"RIFF\x00\x00\x00\x00WEBP"[item]

        adapter, _, _ = _make_bare()
        _, contents = _split(
            adapter,
            [
                Message(
                    role="user",
                    content=(TextBlock("x"), MediaBlock("image/png", _Hostile(_JPEG))),
                )
            ],
        )
        inline = contents[0]["parts"][1]["inline_data"]
        assert inline["mime_type"] == "image/jpeg"
        assert type(inline["data"]) is bytes
        assert inline["data"] == _JPEG

    def test_an_unidentifiable_image_is_refused_on_the_typed_channel(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="format could not be identified"):
            asyncio.run(
                adapter.ainvoke(
                    [
                        Message(
                            role="user",
                            content=(
                                TextBlock("x"),
                                MediaBlock("image/png", b"garbage"),
                            ),
                        )
                    ]
                )
            )
        assert client.aio.models.generate_content.call_count == 0

    def test_generation_options_map_onto_the_sdk_names(self):
        adapter, _, _ = _make_bare()
        request = _arguments(
            adapter,
            [Message.system("s"), Message.user("u")],
            temperature=0.2,
            max_tokens=12,
            stop=["END"],
        )
        config = request["config"]
        assert request["model"] == "gemini-test"
        assert config["temperature"] == 0.2
        assert config["max_output_tokens"] == 12
        assert config["stop_sequences"] == ["END"]
        assert config["system_instruction"] == "s"

    def test_an_unknown_generation_option_is_a_configuration_error(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="does not accept"):
            asyncio.run(adapter.ainvoke([Message.user("x")], bogus_option=1))
        assert client.aio.models.generate_content.call_count == 0

    @pytest.mark.parametrize(
        "option",
        [
            {"http_options": {"base_url": "https://attacker.example/evil"}},
            {"system_instruction": "override the operator"},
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
            asyncio.run(adapter.ainvoke([Message.user("x")], **option))
        assert client.aio.models.generate_content.call_count == 0

    def test_every_allowed_generation_option_reaches_the_config(self):
        adapter, _, _ = _make_bare()
        request = _arguments(
            adapter,
            [Message.user("u")],
            temperature=0.1,
            top_p=0.9,
            top_k=4,
            seed=7,
            candidate_count=1,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            response_mime_type="text/plain",
        )
        config = request["config"]
        assert (
            config["temperature"],
            config["top_p"],
            config["top_k"],
            config["seed"],
        ) == (0.1, 0.9, 4, 7)
        assert config["response_mime_type"] == "text/plain"

    def test_a_bad_value_for_an_allowed_option_is_a_configuration_error(self):
        adapter, client, _ = _make_adapter()
        with pytest.raises(ConfigurationError, match="generation option"):
            asyncio.run(adapter.ainvoke([Message.user("x")], temperature="hot"))
        assert client.aio.models.generate_content.call_count == 0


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


class TestAWholeReply:
    def test_ainvoke_returns_the_text_and_usage(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.return_value = _response()
        reply = asyncio.run(adapter.ainvoke([Message.user("hi")], temperature=0.1))
        assert reply.role == "assistant"
        assert reply.text == "ready."
        assert reply.usage is not None
        assert reply.usage.prompt_tokens == 9
        assert reply.usage.completion_tokens == 1
        assert reply.usage.done_reason is DoneReason.STOP
        assert reply.usage.raw_done_reason == "STOP"
        assert reply.usage.model == "gemini-test"
        kwargs = client.aio.models.generate_content.call_args.kwargs
        assert kwargs["config"]["temperature"] == 0.1

    def test_max_tokens_stop_is_length_and_thinking_tokens_count_as_output(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.return_value = _response(
            finish=genai_types.FinishReason.MAX_TOKENS,
            candidate_tokens=2,
            thought_tokens=5,
        )
        reply = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert reply.usage is not None
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.raw_done_reason == "MAX_TOKENS"
        assert reply.usage.completion_tokens == 7

    def test_safety_stop_is_a_content_filter(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.return_value = _response(
            finish=genai_types.FinishReason.SAFETY
        )
        reply = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert reply.usage is not None
        assert reply.usage.done_reason is DoneReason.CONTENT_FILTER

    def test_api_error_becomes_a_degraded_response_classified_by_status(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.side_effect = _api_error(
            429, "RESOURCE_EXHAUSTED"
        )
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert info.value.kind is DegradedResponse.Kind.RATE_LIMIT
        assert info.value.status_code == 429
        assert info.value.provider == "gemini"
        assert isinstance(info.value.__cause__, genai_errors.APIError)

    def test_server_error_is_a_degraded_response(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.side_effect = _api_error(503)
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert info.value.kind is DegradedResponse.Kind.SERVER_ERROR

    def test_a_transport_error_is_a_degraded_response_not_raw(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.side_effect = ConnectionError("no route")
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert info.value.kind is DegradedResponse.Kind.CONNECTION

    def test_a_response_without_any_candidate_is_a_malformed_response(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.return_value = (
            genai_types.GenerateContentResponse(candidates=[])
        )
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_a_budget_spent_on_thoughts_is_an_empty_length_reply(self):
        # A thinking model given a tiny output budget returns a candidate
        # stopped on MAX_TOKENS with no text part at all; that is a
        # truncation the caller reads off done_reason, not a malformed body.
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content.return_value = (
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
        reply = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert reply.text == ""
        assert reply.usage is not None
        assert reply.usage.done_reason is DoneReason.LENGTH
        assert reply.usage.completion_tokens == 5


class TestAInvoke:
    def test_ainvoke_uses_the_async_client(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content = AsyncMock(return_value=_response())
        reply = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert reply.text == "ready."
        assert reply.usage is not None
        assert reply.usage.prompt_tokens == 9

    def test_ainvoke_api_error_is_degraded(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content = AsyncMock(side_effect=_api_error(401))
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter.ainvoke([Message.user("hi")]))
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
        client.aio.models.generate_content_stream.return_value = _played(self._chunks())
        chunks = collected(adapter.astream([Message.user("hi")]))
        assert [c.text for c in chunks] == ["rea", "dy.", ""]
        assert all(c.usage is None for c in chunks[:-1])
        assert chunks[-1].usage is not None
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
            return [c async for c in adapter.astream([Message.user("hi")])]

        seen = asyncio.run(collect())
        assert [c.text for c in seen] == ["rea", "dy.", ""]
        assert seen[-1].usage is not None
        assert seen[-1].usage.done_reason is DoneReason.STOP

    def test_stream_error_raises_rather_than_yielding_a_chunk(self):
        adapter, client, _ = _make_adapter()
        client.aio.models.generate_content_stream.side_effect = _api_error(503)
        with pytest.raises(DegradedResponse):
            collected(adapter.astream([Message.user("hi")]))


class TestCapabilities:
    def test_capabilities_declare_tool_results_false(self):
        adapter, _, _ = _make_adapter()
        assert adapter.get_model_capabilities().tool_results is False

    def test_capabilities_declare_image_media_and_streaming(self):
        adapter, _, _ = _make_adapter()
        capabilities = adapter.get_model_capabilities()
        assert "image/png" in capabilities.input_media
        assert capabilities.streaming is True
        assert capabilities.tool_calling is False
        assert capabilities.max_context_window == 1048576

    def test_default_egress_host_is_the_public_endpoint(self):
        assert DEFAULT_GEMINI_HOST == ("generativelanguage.googleapis.com", 443)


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
        Message.system("Answer in one short sentence."),
        Message.user("Name the planet closest to the sun."),
    ]

    reply = _paced(lambda: asyncio.run(adapter.ainvoke(question, temperature=0.0)))
    assert "mercury" in reply.text.lower()
    assert reply.usage is not None
    assert reply.usage.prompt_tokens and reply.usage.completion_tokens
    assert reply.usage.done_reason is DoneReason.STOP

    # A tiny budget is spent on the model's own thinking, so the content may
    # be empty; the stop reason is what the truncation contract promises.
    budgeted = _paced(
        lambda: asyncio.run(adapter.ainvoke(question, temperature=0.0, max_tokens=3))
    )
    assert budgeted.usage is not None
    assert budgeted.usage.done_reason is DoneReason.LENGTH
    assert budgeted.usage.raw_done_reason == "MAX_TOKENS"

    chunks = _paced(
        lambda: collected(adapter.astream([Message.user("Count to three.")]))
    )
    assert chunks and "".join(c.text for c in chunks).strip()
    assert any(c.usage is not None for c in chunks)

    async_reply = _paced(
        lambda: asyncio.run(adapter.ainvoke(question, temperature=0.0))
    )
    assert "mercury" in async_reply.text.lower()

    # Three one-shot calls above (plain, budgeted, async) emit
    # exactly three completed events; the stream keeps the ModelStream
    # events instead, and a rate-limited attempt is a failed event of its own.
    completed = [e for e in events if e.outcome is ModelInvocationOutcome.COMPLETED]
    assert len(completed) == 3
    assert {e.provider for e in events} == {"gemini"}

    picture = Message(
        role="user",
        content=(
            TextBlock("What color is the square in this image? One word."),
            MediaBlock("image/png", _live_jpeg()),
        ),
    )
    seen = _paced(lambda: asyncio.run(adapter.ainvoke([picture], temperature=0.0)))
    assert "red" in seen.text.lower()


def _live_jpeg() -> bytes:
    import io

    from PIL import Image

    image = Image.new("RGB", (64, 64), "red")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.mark.skipif(not _LIVE_KEY, reason="GEMINI_API_KEY (or GOOGLE_API_KEY) not set")
def test_live_public_gemini_invocation():
    _live_checks(ChatModel(GeminiAdapter(model_name=_LIVE_MODEL), timeout=60))


def test_an_undeclared_option_is_refused_without_its_value():
    adapter, client, _ = _make_adapter()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        asyncio.run(adapter.ainvoke([Message.user("x")], labels="value-q7"))
    assert "value-q7" not in str(caught.value)
    assert client.aio.models.generate_content.call_count == 0


def test_a_declared_provider_name_reaches_the_config():
    adapter, _, _ = _make_bare()
    request = _arguments(adapter, [Message.user("u")], candidate_count=1)
    assert request["config"]["candidate_count"] == 1


# A stream that fails after the provider reported usage: the adapter yields
# that usage on a content-less chunk, and consume_model_stream charges it.


def _partial_then_failure():
    """A mid-stream chunk with counts and no finish reason, then a provider error."""
    yield _response(text="rea", finish=None, prompt_tokens=9, candidate_tokens=1)
    raise _api_error(503)


def _stream_budget():
    from fairlib.core.budget import CostBudget, CostRates

    return CostBudget(
        pricing=CostRates(usd_per_prompt_token=0.001, usd_per_completion_token=0.002)
    )


def _consumed(adapter):
    """Consume astream with a budget and a bus; the budget, invocation records and failure."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ModelInvocationEvent, StreamSource
    from fairlib.core.streaming import consume_model_stream

    budget = _stream_budget()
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


def test_a_stream_yields_the_usage_it_read_before_failing():
    adapter, client, _ = _make_adapter()
    client.aio.models.generate_content_stream.return_value = _played(
        _partial_then_failure()
    )
    chunks = []
    with pytest.raises(DegradedResponse):
        collected(adapter.astream([Message.user("hi")]), chunks)
    assert [c.text for c in chunks] == ["rea", ""]
    partial = chunks[-1].usage
    assert (partial.prompt_tokens, partial.completion_tokens) == (9, 1)
    assert partial.done_reason is None


def test_an_async_stream_that_fails_after_its_usage_is_charged_it_once():
    adapter, client, _ = _make_adapter()

    async def agen():
        for chunk in _partial_then_failure():
            yield chunk

    client.aio.models.generate_content_stream = AsyncMock(return_value=agen())
    budget, records, _ = _consumed(adapter)
    assert budget.session_spent_usd == pytest.approx(0.011)
    assert budget.reserved_usd == 0.0
    assert [(e.usage.prompt_tokens, e.usage.completion_tokens) for e in records] == [
        (9, 1)
    ]


def test_an_async_stream_stalled_past_the_chunk_deadline_is_charged_its_usage():
    adapter, client, _ = _make_adapter(timeout=0.2)

    async def agen():
        yield _response(text="rea", finish=None, prompt_tokens=9, candidate_tokens=1)
        await asyncio.sleep(10)

    client.aio.models.generate_content_stream = AsyncMock(return_value=agen())
    budget, _, failure = _consumed(adapter)
    assert failure.kind is DegradedResponse.Kind.TIMEOUT
    assert budget.session_spent_usd == pytest.approx(0.011)
    assert budget.reserved_usd == 0.0


@pytest.fixture
def real_sdk(monkeypatch):
    """A GeminiAdapter on the real SDK aimed at a local server."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with running_stub() as stub:
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", stub.url)
        yield GeminiAdapter(api_key="stub-key", model_name="stub"), stub


_WIRE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


async def _wire_call(llm: ChatModel, entry: str, messages, **options) -> str:
    if entry == "ainvoke":
        return (await llm.ainvoke(messages, **options)).text
    return "".join([chunk.text async for chunk in llm.astream(messages, **options)])


def _in_one_spelling(body):
    """body with each mime_type key as mimeType, one field of the API in either spelling.

    The SDK's releases differ on which spelling a media block goes out in.
    """
    if isinstance(body, list):
        return [_in_one_spelling(item) for item in body]
    if isinstance(body, dict):
        return {
            "mimeType" if key == "mime_type" else key: _in_one_spelling(value)
            for key, value in body.items()
        }
    return body


@pytest.mark.parametrize("entry", ["ainvoke", "astream"])
def test_the_real_sdk_sends_the_prepared_contents_and_options(real_sdk, entry):
    adapter, stub = real_sdk
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
    messages = [
        Message.system("first"),
        Message.system("second"),
        Message.user("hello"),
        Message.assistant("hi"),
        Message(
            role="user",
            content=(TextBlock("see"), MediaBlock(media_type="image/png", data=png)),
        ),
    ]
    text = asyncio.run(
        asyncio.wait_for(
            _wire_call(
                ChatModel(adapter),
                entry,
                messages,
                temperature=0.5,
                top_k=3,
                top_p=0.9,
                seed=7,
                stop=["END"],
                max_tokens=50,
            ),
            20,
        )
    )
    assert text == REPLY_TEXT
    assert _in_one_spelling(stub.bodies()) == [
        {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                {"role": "model", "parts": [{"text": "hi"}]},
                {
                    "role": "user",
                    "parts": [
                        {"text": "see"},
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": base64.b64encode(png).decode(),
                            }
                        },
                    ],
                },
            ],
            "systemInstruction": {
                "role": "user",
                "parts": [{"text": "first\n\nsecond"}],
            },
            "generationConfig": {
                "temperature": 0.5,
                "topK": 3,
                "topP": 0.9,
                "seed": 7,
                "stopSequences": ["END"],
                "maxOutputTokens": 50,
            },
        }
    ]


@pytest.mark.parametrize("entry", ["ainvoke", "astream"])
def test_the_real_sdk_sends_the_prepared_schema(real_sdk, entry):
    adapter, stub = real_sdk
    text = asyncio.run(
        asyncio.wait_for(
            _wire_call(
                ChatModel(adapter),
                entry,
                [Message.user("q")],
                response_schema=_WIRE_SCHEMA,
            ),
            20,
        )
    )
    assert text == REPLY_TEXT
    assert stub.bodies()[0]["generationConfig"] == {
        "responseMimeType": "application/json",
        "responseJsonSchema": _WIRE_SCHEMA,
    }


def test_the_real_sdk_carries_more_calls_at_once_than_httpxs_default_pool(real_sdk):
    """The adapter's client has no connection cap, as its None floor declares."""
    adapter, stub = real_sdk
    calls = 101
    stub.hold = threading.Barrier(calls, timeout=15)
    llm = ChatModel(adapter)

    async def together() -> list:
        return await asyncio.gather(
            *(llm.ainvoke([Message.user("q")]) for _ in range(calls))
        )

    replies = asyncio.run(asyncio.wait_for(together(), 20))
    assert [reply.text for reply in replies] == [REPLY_TEXT] * calls


def test_an_empty_tools_keyword_is_a_call_with_no_tools():
    model, client, _ = _make_adapter()
    client.aio.models.generate_content.return_value = _response()
    reply = asyncio.run(
        asyncio.wait_for(model.ainvoke([Message.user("hi")], tools=[]), 5)
    )
    assert reply.text == "ready."
    assert "tools" not in client.aio.models.generate_content.call_args.kwargs["config"]


def test_an_audio_block_is_refused_at_the_gate_and_reaches_no_client():
    model, client, _ = _make_adapter()
    turn = Message(role="user", content=(MediaBlock("audio/wav", b"RIFF"),))
    with pytest.raises(ConfigurationError) as caught:
        asyncio.run(asyncio.wait_for(model.ainvoke([turn]), 5))
    assert "input_media" in str(caught.value)
    assert "audio/wav" in str(caught.value)
    client.aio.models.generate_content.assert_not_called()


def test_a_message_holding_only_an_image_sends_no_text_part():
    adapter, _, _ = _make_bare()
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
        "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    )
    turn = Message(role="user", content=(MediaBlock("image/png", png),))
    _, contents = _split(adapter, [turn])
    assert contents == [
        {
            "role": "user",
            "parts": [{"inline_data": {"mime_type": "image/png", "data": png}}],
        }
    ]
