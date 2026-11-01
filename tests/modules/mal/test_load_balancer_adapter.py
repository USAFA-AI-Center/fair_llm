# <NOT_REVIEWED>
# test_load_balancer_adapter.py

"""
Unit tests for the LoadBalancer adapter, driven through ChatModel.
All tests script the adapter's httpx transport - no real vLLM server needed.
"""

import asyncio
import inspect
import json
import logging
import socket
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from fairlib.core.budget import cost_budget_scope
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import AddedNullsRemovedEvent
from fairlib.core.message import (
    DoneReason,
    MediaBlock,
    Message,
    TextBlock,
)
from fairlib.core.model_events import ModelRequest
from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter
from fairlib.modules.mal.resilience import Resilience, log_breaker_change
from tests.modules.mal.adapter_access import adapter_of
from tests.modules.mal.lb_transport import json_response, patched_transport

# The transport stays scripted for the length of a test: a call reads the supported
# models through it first, and posts through it.

MODULE = "fairlib.modules.mal.load_balancer_adapter"
_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


@pytest.fixture
def adapter_and_mocks():
    """A ChatModel over a LoadBalancerAdapter, its transport scripted for the test."""
    with patched_transport() as transport:
        transport.get.return_value = json_response(
            {"supported_models": [_MODEL, "other-model"]}
        )
        transport.post.return_value = json_response(
            {"choices": [{"message": {"content": "ok"}}]}
        )
        yield ChatModel(LoadBalancerAdapter("10.0.0.1", _MODEL, port=8123)), transport


def _success_response(content="reply"):
    """Create a mock response with a successful chat completion."""
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status = MagicMock()
    resp.status_code = 200
    return resp


def _posted_body(transport):
    return transport.post.call_args.kwargs["json"]


def _prepared_messages(adapter, messages):
    """The wire messages prepare writes for messages."""
    prepared = adapter_of(adapter).prepare(ModelRequest(tuple(messages)), stream=False)
    return prepared.payload["request"]["messages"]


# TestConstructor


class TestConstructor:
    def test_basic_init(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        assert adapter_of(adapter).model_name == _MODEL
        assert adapter_of(adapter).base_url == "http://10.0.0.1:8123"

    def test_the_signature_is_the_one_spelling(self):
        assert list(inspect.signature(LoadBalancerAdapter).parameters) == [
            "manager_ip",
            "model_name",
            "port",
            "timeout",
            "generation_options",
        ]

    def test_constructing_it_opens_no_connection(self):
        # A connection made sits in the accept queue, even if its opener has closed it.
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(0.1)
            ChatModel(
                LoadBalancerAdapter("127.0.0.1", "m", port=listener.getsockname()[1])
            )
            with pytest.raises(TimeoutError):
                listener.accept()

    def test_rejects_manager_url_credentials(self):
        with pytest.raises(ConfigurationError, match="without.*credentials"):
            LoadBalancerAdapter("user:password@manager.example", "m")

    @pytest.mark.parametrize(
        "manager_ip",
        ["%2e%2e", r"host\x", "host;rm", "host with space"],
    )
    def test_rejects_confusable_manager_hosts(self, manager_ip):
        with pytest.raises(ConfigurationError, match="hostname or IP"):
            LoadBalancerAdapter(manager_ip, "m")

    def test_rejects_bare_ipv6_with_bracket_hint(self):
        with pytest.raises(ConfigurationError, match=r"\[::1\]"):
            LoadBalancerAdapter("::1", "m")

    @pytest.mark.parametrize(
        "manager_ip",
        [
            "model_manager",
            "lb_node.internal",
            "manager.example.",
            "localhost.",
            "[::1]",
        ],
    )
    def test_accepts_underscore_trailing_dot_and_bracketed_ipv6(self, manager_ip):
        assert LoadBalancerAdapter(manager_ip, "m").manager_ip == manager_ip

    def test_options_merge_over_the_private_defaults(self):
        with patched_transport() as transport:
            transport.get.return_value = json_response({"supported_models": ["m"]})
            transport.post.return_value = _success_response()
            model = ChatModel(
                LoadBalancerAdapter("10.0.0.1", "m"),
                options={"temperature": 0.3, "max_tokens": 128},
            )
            model.invoke([Message.user("hi")])
            model.invoke([Message.user("hi")], max_tokens=9)
            first, second = (
                call.kwargs["json"] for call in transport.post.call_args_list
            )
        assert (first["temperature"], first["max_tokens"]) == (0.3, 128)
        assert (second["temperature"], second["max_tokens"]) == (0.3, 9)

    def test_options_outside_generation_options_are_refused(self):
        with pytest.raises(
            ConfigurationError,
            match="does not carry the generation option",
        ):
            ChatModel(
                LoadBalancerAdapter("10.0.0.1", "m", generation_options=["top_p"]),
                options={"temperature": 0.2},
            )

    def test_credential_option_is_rejected_before_config_export(self):
        with pytest.raises(ConfigurationError, match="credential.*authorization"):
            ChatModel(
                LoadBalancerAdapter("10.0.0.1", "m"),
                options={"temperature": {"authorization": "Bearer secret"}},
            )

    def test_non_str_option_key_is_rejected_as_configuration_error(self):
        with pytest.raises(ConfigurationError, match="keys must be str"):
            ChatModel(
                LoadBalancerAdapter("10.0.0.1", "m"),
                options={5: 1, "bogus": 1},  # type: ignore[dict-item]
            )

    def test_custom_port(self):
        adapter = LoadBalancerAdapter("10.0.0.1", "m", port=9999)
        assert adapter.base_url == "http://10.0.0.1:9999"

    @pytest.mark.parametrize(
        "port",
        ["8123", "abc", "1@evil.example", 0, 70000, -1, True, 8123.0, None],
        ids=[
            "digit-str",
            "word-str",
            "userinfo-str",
            "zero",
            "above-65535",
            "negative",
            "bool",
            "float",
            "none",
        ],
    )
    def test_a_port_that_is_not_an_int_from_1_to_65535_is_refused(self, port):
        with pytest.raises(ConfigurationError, match="port"):
            LoadBalancerAdapter("10.0.0.1", "m", port=port)

    @pytest.mark.parametrize("port", [1, 65535])
    def test_the_port_range_ends_are_accepted(self, port):
        adapter = LoadBalancerAdapter("10.0.0.1", "m", port=port)
        assert adapter.base_url == f"http://10.0.0.1:{port}"

    def test_a_call_naming_no_option_sends_the_private_defaults(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        adapter.invoke([Message.user("hi")])
        body = _posted_body(transport)
        assert (body["temperature"], body["max_tokens"]) == (0.7, 512)


class TestNetworkEgress:
    def test_it_states_the_manager_it_was_built_with(self):
        adapter = LoadBalancerAdapter("10.0.0.5", "m", port=9000)
        assert adapter.network_egress() == (("10.0.0.5", 9000),)

    def test_an_ipv6_manager_is_stated_without_its_brackets(self):
        assert LoadBalancerAdapter("[::1]", "m").network_egress() == (("::1", 8123),)


class TestSettle:
    def test_the_first_call_reads_the_supported_models_and_later_calls_do_not(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        assert transport.get.call_count == 0
        adapter.invoke([Message.user("hi")])
        adapter.invoke([Message.user("hi")])
        assert transport.get.call_count == 1
        assert transport.get.call_args.args[0].endswith("/supported_models")
        assert transport.post.call_count == 2

    def test_an_unsupported_model_is_refused_at_the_first_call_and_not_kept(self):
        with patched_transport() as transport:
            transport.get.return_value = json_response(
                {"supported_models": ["other-model"]}
            )
            transport.post.return_value = _success_response()
            model = ChatModel(LoadBalancerAdapter("10.0.0.1", "unsupported-model"))
            with pytest.raises(AdapterError, match="not in the supported") as caught:
                model.invoke([Message.user("hi")])
            assert caught.value.provider == "load_balancer"
            assert not transport.post.called
            # The manager comes to serve it, and the next call reads again.
            transport.get.return_value = json_response(
                {"supported_models": ["unsupported-model"]}
            )
            assert model.invoke([Message.user("hi")]).text == "reply"
            assert transport.get.call_count == 2

    def test_a_manager_that_cannot_be_reached_is_typed_and_not_kept(self):
        with patched_transport() as transport:
            transport.get.side_effect = httpx.ConnectError("refused")
            transport.post.return_value = _success_response()
            model = ChatModel(LoadBalancerAdapter("10.0.0.1", "m"))
            with pytest.raises(DegradedResponse) as caught:
                model.invoke([Message.user("hi")])
            assert caught.value.kind is DegradedResponse.Kind.CONNECTION
            assert caught.value.provider == "load_balancer"
            assert not transport.post.called
            transport.get.side_effect = None
            transport.get.return_value = json_response({"supported_models": ["m"]})
            assert model.invoke([Message.user("hi")]).text == "reply"
            assert transport.get.call_count == 2

    def test_the_read_runs_under_the_adapters_deadline(self):
        async def never_answers(url, **kwargs):
            await asyncio.sleep(5)

        with patched_transport() as transport:
            transport.get.side_effect = never_answers
            model = ChatModel(LoadBalancerAdapter("10.0.0.1", "m", timeout=0.05))
            with pytest.raises(DegradedResponse) as caught:
                asyncio.run(asyncio.wait_for(model.ainvoke([Message.user("hi")]), 2))
        assert caught.value.kind is DegradedResponse.Kind.TIMEOUT

    def test_a_health_read_works_while_the_breaker_is_open(self, breaker_settings):
        breaker_settings(enabled=True, failure_threshold=1)
        with patched_transport() as transport:
            transport.get.return_value = json_response({"supported_models": ["m"]})
            transport.post.side_effect = httpx.ReadError("connection reset")
            raw = LoadBalancerAdapter("10.0.0.1", "m", timeout=10.0)
            raw._resilience = Resilience(
                provider="load_balancer", timeout=10.0, emit=log_breaker_change
            )
            model = ChatModel(raw)
            with pytest.raises(DegradedResponse):
                model.invoke([Message.user("hi")])
            with pytest.raises(DegradedResponse) as caught:
                model.invoke([Message.user("hi")])
            assert caught.value.kind is DegradedResponse.Kind.CIRCUIT_OPEN
            transport.get.return_value = json_response({"nodes": 3})
            health = asyncio.run(asyncio.wait_for(raw.get_health_status(), 5))
        assert health == {"nodes": 3}


# TestPreparedMessages


class TestPreparedMessages:
    def test_basic_messages(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        msgs = [
            Message.system("Be helpful"),
            Message.user("Hello"),
        ]
        assert _prepared_messages(adapter, msgs) == [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ]

    def test_a_tool_message_is_refused_not_remapped(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        for tool_call_id in ("c1", None):
            msgs = [
                Message.user("q"),
                Message.tool_result(tool_call_id, "result"),
            ]
            with pytest.raises(ConfigurationError, match="tool_results"):
                adapter.invoke(msgs)

    def test_a_late_system_message_is_refused_naming_the_adapter(
        self, adapter_and_mocks
    ):
        adapter, mocks = adapter_and_mocks
        msgs = [
            Message.user("U"),
            Message.assistant("A"),
            Message.system("late"),
        ]
        with pytest.raises(
            ConfigurationError, match="LoadBalancerAdapter refused message 2"
        ):
            adapter.invoke(msgs)

    def test_load_balancer_carries_a_leading_system_run(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        adapter.invoke(
            [
                Message.system("Sys-A"),
                Message.system("Sys-B"),
                Message.user("U"),
            ]
        )
        roles = [m["role"] for m in _posted_body(transport)["messages"]]
        assert roles == ["system", "system", "user"]

    def test_optional_fields_excluded_when_none(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        (entry,) = _prepared_messages(adapter, [Message.user("hi")])
        assert "tool_call_id" not in entry
        assert "name" not in entry


# TestInvoke


class TestInvoke:
    def test_invoke_returns_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("Hello from LB!")

        result = adapter.invoke([Message.user("hi")])
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.text == "Hello from LB!"

    def test_invoke_empty_choices_raises(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        resp = MagicMock()
        resp.json.return_value = {"choices": []}
        resp.raise_for_status = MagicMock()
        resp.status_code = 200
        transport.post.return_value = resp

        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message.user("hi")])
        assert ei.value.provider == "load_balancer"
        assert "no choices" in str(ei.value).lower()
        assert ei.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE
        # Policy must come from the table (via for_kind), not from
        # hand-written fields - so the two cannot silently drift apart.
        expected = DegradedResponse._POLICY[DegradedResponse.Kind.MALFORMED_RESPONSE]
        assert (ei.value.retryable, ei.value.should_compress) == expected

    def test_invoke_posts_correct_payload(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response()

        adapter.invoke(
            [
                Message.system("sys"),
                Message.user("hi"),
            ]
        )
        call_args = transport.post.call_args
        payload = call_args.kwargs["json"]
        assert payload["model"] == "mistralai/Mistral-7B-Instruct-v0.3"
        assert len(payload["messages"]) == 2

    def test_a_calls_model_or_messages_cannot_replace_the_adapters(
        self, adapter_and_mocks
    ):
        # A per-call "model" would bypass the manager's supported-models check
        # and desync the trace from the model that served the run, so it is
        # refused typed before any request, never silently dropped.
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response()
        with pytest.raises(ConfigurationError, match="does not accept the option"):
            adapter.invoke([Message.user("hi")], model="other-model", max_tokens=9)
        assert not transport.post.called

    def test_a_model_key_whose_equality_lies_is_still_kept_off_the_payload(
        self, adapter_and_mocks
    ):
        class _DeniesEquality(str):
            def __eq__(self, other):
                return False

            def __ne__(self, other):
                return True

            __hash__ = str.__hash__

        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response()
        with pytest.raises(ConfigurationError, match="'model'"):
            adapter.invoke(
                [Message.user("hi")],
                **{_DeniesEquality("model"): "other-model"},
            )
        assert not transport.post.called


# TestAInvoke


class TestAInvoke:
    def test_ainvoke_returns_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("async reply")

        result = asyncio.run(adapter.ainvoke([Message.user("hi")]))
        assert result.text == "async reply"


# TestStream


class TestStream:
    def test_stream_yields_single_message(self, adapter_and_mocks):
        """LoadBalancer doesn't support true streaming - returns full response."""
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("full response")

        text, closing = list(adapter.stream([Message.user("hi")]))
        assert text.text == "full response"
        assert closing.text == ""
        assert closing.usage.done_reason is DoneReason.OTHER


# TestAStream


class TestAStream:
    def test_astream_yields_single_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("async stream")

        async def _run():
            results = []
            async for msg in adapter.astream([Message.user("hi")]):
                results.append(msg)
            return results

        text, closing = asyncio.run(_run())
        assert text.text == "async stream"
        assert closing.usage.done_reason is DoneReason.OTHER


# TestGetModelCapabilities


class TestGetModelCapabilities:
    def test_capabilities_declare_tool_results_false(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        assert adapter.get_model_capabilities().tool_results is False

    def test_capabilities(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        caps = adapter.get_model_capabilities()
        assert caps.streaming is False
        assert caps.tool_calling is False
        assert caps.vision is False
        assert caps.max_context_window is None
        assert adapter.describe_config().model_name == (
            "mistralai/Mistral-7B-Instruct-v0.3"
        )


# TestRetryLogic


class TestRetryLogic:
    def test_a_read_timeout_is_final(self, adapter_and_mocks):
        # The request was sent, so the manager may have run it: a second
        # request could run the work twice.
        adapter, transport = adapter_and_mocks
        transport.post.side_effect = [
            httpx.ReadTimeout("timed out"),
            _success_response("retry ok"),
        ]

        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message.user("hi")])
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert transport.post.call_count == 1

    def test_503_retries_once(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}

        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            result = adapter.invoke([Message.user("hi")])
        assert result.text == "after retry"

    def test_503_retry_honors_bounded_retry_after(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        adapter_of(adapter).timeout = 120.0
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.headers = {"Retry-After": "90"}
        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.limit_float", return_value=0.0):
            with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
                adapter.invoke([Message.user("hi")])

        sleep.assert_called_once_with(90.0)

    def test_retry_after_nan_uses_default_and_stays_in_mal(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.headers = {"Retry-After": "nan"}
        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
            adapter.invoke([Message.user("hi")])

        sleep.assert_called_once_with(5.0)

    def test_exhausted_503_reports_same_retry_after_as_sleep_parse(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.text = "queue full"
        mock_503.headers = {"Retry-After": "-5"}
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
            with pytest.raises(DegradedResponse) as ei:
                adapter.invoke([Message.user("hi")])
        sleep.assert_called_once_with(0.0)
        assert ei.value.retry_after == 0.0

    def test_a_transport_error_body_is_bounded_on_both_failure_paths(
        self, adapter_and_mocks
    ):
        from fairlib.modules.mal.schema_dialects import RAW_OUTPUT_CHARS

        adapter, transport = adapter_and_mocks
        huge = "E" * 1_000_000
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": huge}
        mock_503.headers = {}
        transport.post.side_effect = [mock_503, mock_503]
        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse) as ei:
                adapter.invoke([Message.user("hi")])
        assert len(ei.value.raw_output) <= RAW_OUTPUT_CHARS
        assert len(str(ei.value)) < 2 * RAW_OUTPUT_CHARS

        refused = MagicMock()
        refused.status_code = 400
        refused.json.return_value = {"error": {"detail": huge}}
        transport.post.side_effect = [refused]
        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message.user("hi")])
        assert len(str(ei.value)) < 2 * RAW_OUTPUT_CHARS
        assert ei.value.raw_output is not None
        assert len(ei.value.raw_output) <= RAW_OUTPUT_CHARS

    def test_the_retry_line_bounds_the_transport_error_body(
        self, adapter_and_mocks, caplog
    ):
        from fairlib.modules.mal.schema_dialects import RAW_OUTPUT_CHARS

        adapter, transport = adapter_and_mocks
        failing = MagicMock()
        failing.status_code = 503
        failing.json.return_value = {"error": "E" * 1_000_000}
        failing.headers = {}
        transport.post.side_effect = [failing, failing]
        caplog.set_level(logging.INFO)
        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse):
                adapter.invoke([Message.user("hi")])
        failed = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Request failed")
        ]
        assert failed
        assert all(len(text) < 2 * RAW_OUTPUT_CHARS for text in failed)

    def test_exhausted_503_capped_retry_after_matches_sleep(self, adapter_and_mocks):
        # When limits.mal.max_retry_after_seconds caps the header, sleep and
        # DegradedResponse.retry_after must report that same capped delay.
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.text = "queue full"
        mock_503.headers = {"Retry-After": "3600"}
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.limit_float", return_value=60.0):
            with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
                with pytest.raises(DegradedResponse) as ei:
                    adapter.invoke([Message.user("hi")])
        sleep.assert_called_once_with(60.0)
        assert ei.value.retry_after == 60.0

    def test_exhausted_503_timeout_bounds_retry_after_when_cap_off(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        adapter_of(adapter).timeout = 30.0
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.text = "queue full"
        mock_503.headers = {"Retry-After": "1e308"}
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.limit_float", return_value=0.0):
            with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
                with pytest.raises(DegradedResponse) as ei:
                    adapter.invoke([Message.user("hi")])
        # The header is bounded by the timeout, and a 30 s back-off would end
        # past the 30 s deadline, so the busy answer ends the call at once.
        assert transport.post.call_count == 1
        sleep.assert_not_called()
        assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
        assert ei.value.retry_after == 30.0

    def test_non_retryable_400_is_attempted_once(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_400 = MagicMock()
        mock_400.status_code = 400
        mock_400.json.return_value = {"error": "bad request"}
        transport.post.return_value = mock_400

        with pytest.raises(DegradedResponse):
            adapter.invoke([Message.user("hi")])

        assert transport.post.call_count == 1

    def test_503_exhausted_raises_degraded_server_error(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.headers = {}
        # Both attempts return 503 -> retry exhausted -> SERVER_ERROR directly.
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse) as ei:
                adapter.invoke([Message.user("hi")])
        assert ei.value.provider == "load_balancer"
        assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
        assert ei.value.retryable is True
        assert ei.value.status_code == 503

    def test_503_with_non_json_body_still_server_error(self, adapter_and_mocks):
        # Regression: a reverse proxy answering 503 returns HTML or an empty
        # body. The json parse failure must not change the classification -
        # the 503 is plainly retryable SERVER_ERROR either way.
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.side_effect = ValueError("No JSON object could be decoded")
        mock_503.text = "<html>503 Service Unavailable</html>"
        mock_503.headers = {"Retry-After": "7"}
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse) as ei:
                adapter.invoke([Message.user("hi")])
        assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
        assert ei.value.retryable is True
        assert ei.value.status_code == 503
        assert ei.value.retry_after == 7.0

    @pytest.mark.parametrize("entry", ["invoke", "ainvoke"])
    def test_503_with_a_deeply_nested_json_body_is_still_server_error(
        self, adapter_and_mocks, entry
    ):
        # A body nested deeper than the JSON parser recurses raises a
        # RecursionError, which must not cross the MAL untyped.
        adapter, transport = adapter_and_mocks
        depth = 200_000
        nested = httpx.Response(
            503,
            content=b"[" * depth + b"]" * depth,
            headers={"Retry-After": "1"},
        )
        transport.post.side_effect = [nested, nested]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse) as ei:
                messages = [Message.user("hi")]
                if entry == "invoke":
                    adapter.invoke(messages)
                else:
                    asyncio.run(adapter.ainvoke(messages))
        assert type(ei.value) is DegradedResponse
        assert ei.value.kind is DegradedResponse.Kind.SERVER_ERROR
        assert ei.value.status_code == 503
        assert transport.post.call_count == 2

    def test_429_exhausted_classified_as_retryable_rate_limit(self, adapter_and_mocks):
        # Regression: the adapter flattens transport failures into a
        # RuntimeError. The upstream 429 status must survive that so
        # DegradedResponse.classify() types it as a retryable RATE_LIMIT. The error text is
        # deliberately keyword-free ("throttled by upstream"), so only the
        # preserved status code can produce the right kind - without it the
        # failure would fall through to UNKNOWN / not-retryable.
        adapter, transport = adapter_and_mocks
        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.json.return_value = {"error": "throttled by upstream"}
        transport.post.side_effect = [mock_429, mock_429]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse) as ei:
                adapter.invoke([Message.user("hi")])
        assert ei.value.kind is DegradedResponse.Kind.RATE_LIMIT
        assert ei.value.retryable is True
        assert ei.value.status_code == 429


# TestHealthAndModels


class TestHealthAndModels:
    def test_get_health_status(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "healthy", "nodes": 3}
        mock_response.raise_for_status = MagicMock()
        transport.get.return_value = mock_response

        result = asyncio.run(adapter_of(adapter).get_health_status())
        assert result["status"] == "healthy"

    def test_get_supported_models(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_response = MagicMock()
        mock_response.json.return_value = {"supported_models": ["model-a", "model-b"]}
        mock_response.raise_for_status = MagicMock()
        transport.get.return_value = mock_response

        result = asyncio.run(adapter_of(adapter).get_supported_models())
        assert result == ["model-a", "model-b"]


def test_describe_config_states_declared_generation_options_as_a_sorted_list():
    adapter = LoadBalancerAdapter(
        "10.0.0.1", "m", generation_options={"temperature", "max_tokens", "stop"}
    )
    assert adapter.describe_config().adapter_kwargs == {
        "manager_ip": "10.0.0.1",
        "port": 8123,
        "generation_options": ["max_tokens", "stop", "temperature"],
    }


def test_describe_config_states_no_generation_options_when_none_was_declared():
    adapter = LoadBalancerAdapter("10.0.0.1", "m")
    assert "generation_options" not in adapter.describe_config().adapter_kwargs


def test_describe_config_exports_the_endpoint(adapter_and_mocks):
    adapter, _ = adapter_and_mocks
    described = adapter.describe_config()
    assert described.model_name == "mistralai/Mistral-7B-Instruct-v0.3"
    assert described.adapter == "LoadBalancerAdapter"
    assert described.provider == "load_balancer"
    assert described.adapter_kwargs == {"manager_ip": "10.0.0.1", "port": 8123}


class TestMalformedManagerBodies:
    """A body that is not a JSON object is a typed MALFORMED_RESPONSE."""

    def test_supported_models_list_body(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.return_value = ["not", "an", "object"]
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter_of(adapter).get_supported_models())
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_health_body_that_is_not_json(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.side_effect = TypeError("boom")
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter_of(adapter).get_health_status())
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_chat_body_that_is_a_scalar(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        resp.json.return_value = 42
        transport.post.return_value = resp
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message.user("hi")])
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_supported_models_entry_that_is_not_a_list(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.return_value = {"supported_models": 12345}
        with pytest.raises(DegradedResponse) as info:
            asyncio.run(adapter_of(adapter).get_supported_models())
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE


def test_images_are_refused_on_the_typed_channel(adapter_and_mocks):
    # The balancer's vLLM payload has no image path, so a message
    # carrying images is refused rather than silently flattened to text.
    adapter, _ = adapter_and_mocks
    with pytest.raises(ConfigurationError, match="input_media does not declare"):
        adapter.invoke(
            [
                Message(
                    role="user",
                    content=(TextBlock("look"), MediaBlock("image/png", b"img")),
                )
            ]
        )


class TestGenerationOptionDeclaration:
    def _build(self, **kwargs):
        return LoadBalancerAdapter("10.0.0.1", _MODEL, **kwargs)

    def test_a_name_outside_the_vocabulary_is_refused_at_construction(self):
        with pytest.raises(ConfigurationError, match="'repetition_penalty'"):
            self._build(generation_options={"temperature", "repetition_penalty"})

    def test_non_iterable_declaration_is_refused_on_typed_channel(self):
        with pytest.raises(ConfigurationError, match="generation_options.*iterable"):
            self._build(generation_options=7)

    def test_hostile_iterable_failure_is_refused_on_typed_channel(self):
        class HostileOptions:
            def __iter__(self):
                raise RuntimeError("do not escape")

        with pytest.raises(ConfigurationError, match="generation_options.*iterable"):
            self._build(generation_options=HostileOptions())

    def test_the_declared_set_is_the_record_built_at_construction(self):
        adapter = self._build(generation_options=["temperature", "max_tokens"])
        record = adapter.get_model_capabilities()
        assert record.generation_options == frozenset({"temperature", "max_tokens"})
        assert adapter.get_model_capabilities() is record

    def test_narrowed_options_exclude_the_private_defaults(self):
        adapter = self._build(generation_options=["top_p"])
        prepared = adapter.prepare(ModelRequest((Message.user("hi"),)), stream=False)
        assert set(prepared.payload["request"]) == {"model", "messages"}


# TestStreamBudget


class TestStreamBudget:
    def test_a_streamed_call_is_charged_as_one_call(self, adapter_and_mocks):
        from fairlib.core.budget import CostBudget, CostRates
        from fairlib.core.events import StreamSource
        from fairlib.core.streaming import consume_model_stream

        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("streamed")
        budget = CostBudget(
            session_usd_ceiling=10.0,
            rates=CostRates(usd_per_prompt_token=0.01, usd_per_completion_token=0.01),
            estimated_completion_tokens=0,
        )
        with cost_budget_scope(budget):
            messages = [Message.user("word " * 80)]
            one_call = budget.estimate_call_usd(adapter, messages)
            result = asyncio.run(
                consume_model_stream(
                    adapter, messages, events=None, source=StreamSource.PLANNER
                )
            )
            assert result.text == "streamed"
            # The reply reports no usage, so the call settles at its estimate.
            assert one_call > 0.0
            assert budget.session_spent_usd == pytest.approx(one_call)
            assert budget.reserved_usd == pytest.approx(0.0)


def test_the_load_balancer_declares_no_provider_names(adapter_and_mocks):
    adapter, transport = adapter_and_mocks
    assert type(adapter_of(adapter)).provider_option_names == frozenset()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        adapter.invoke([Message.user("hi")], best_of="value-q7")
    assert "value-q7" not in str(caught.value)
    assert not transport.post.called


class TestReplyReading:
    def test_a_reply_with_no_finish_reason_still_states_its_done_reason(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("hello")
        reply = adapter.invoke([Message.user("hi")])
        assert reply.usage.done_reason is DoneReason.OTHER

    def test_a_reply_cut_at_the_output_limit_states_length(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = json_response(
            {"choices": [{"message": {"content": "cu"}, "finish_reason": "length"}]}
        )
        reply = adapter.invoke([Message.user("hi")])
        assert reply.text == "cu"
        assert reply.usage.done_reason is DoneReason.LENGTH

    def test_removed_nulls_are_published_on_the_bound_bus(self):
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": False,
        }
        heard = []
        bus = AgentEventBus()
        bus.subscribe(AddedNullsRemovedEvent, heard.append)
        with patched_transport() as transport:
            transport.get.return_value = json_response({"supported_models": ["m"]})
            transport.post.return_value = _success_response('{"a": "x", "b": null}')
            model = ChatModel(
                LoadBalancerAdapter(
                    "10.0.0.1", "m", generation_options=["response_schema"]
                )
            )
            model.bind_event_bus(bus)
            reply = model.invoke([Message.user("hi")], response_schema=schema)
            body = _posted_body(transport)
        assert json.loads(reply.text) == {"a": "x"}
        assert body["response_format"]["type"] == "json_schema"
        assert [event.paths for event in heard] == [("#/b",)]
