# <NOT_REVIEWED>
# test_load_balancer_adapter.py

"""
Unit tests for the LoadBalancer adapter.
All tests script the adapter's httpx transport - no real vLLM server needed.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from fairlib.core.errors import AdapterError, ConfigurationError, DegradedResponse
from fairlib.core.message import Message
from tests.modules.mal.lb_transport import patched_transport

# The transport stays scripted for the adapter's lifetime: construction
# reads the supported models through it, and every call posts through it.

MODULE = "fairlib.modules.mal.load_balancer_adapter"


@pytest.fixture
def adapter_and_mocks():
    """Create a LoadBalancerAdapter with its transport scripted for the duration of the test."""
    with patched_transport() as transport:
        # Mock validate response
        mock_validate = MagicMock()
        mock_validate.json.return_value = {
            "supported_models": ["mistralai/Mistral-7B-Instruct-v0.3", "other-model"]
        }
        mock_validate.raise_for_status = MagicMock()
        transport.get.return_value = mock_validate

        # Mock preload response
        mock_preload = MagicMock()
        mock_preload.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        mock_preload.raise_for_status = MagicMock()
        mock_preload.status_code = 200
        transport.post.return_value = mock_preload

        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        adapter = LoadBalancerAdapter(
            manager_ip="10.0.0.1",
            model="mistralai/Mistral-7B-Instruct-v0.3",
            port=8123,
            preload_model=False,
            verbose=False,
        )

        yield adapter, transport


def _success_response(content="reply"):
    """Create a mock response with a successful chat completion."""
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status = MagicMock()
    resp.status_code = 200
    return resp


# TestConstructor


class TestConstructor:
    def test_basic_init(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        assert adapter.model == "mistralai/Mistral-7B-Instruct-v0.3"
        assert adapter.base_url == "http://10.0.0.1:8123"

    def test_rejects_manager_url_credentials(self):
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with pytest.raises(ConfigurationError, match="without.*credentials"):
            LoadBalancerAdapter(
                manager_ip="user:password@manager.example",
                model="m",
                preload_model=False,
                verbose=False,
            )

    @pytest.mark.parametrize(
        "manager_ip",
        ["%2e%2e", r"host\x", "host;rm", "host with space"],
    )
    def test_rejects_confusable_manager_hosts(self, manager_ip):
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with pytest.raises(ConfigurationError, match="hostname or IP"):
            LoadBalancerAdapter(
                manager_ip=manager_ip,
                model="m",
                preload_model=False,
                verbose=False,
            )

    def test_rejects_bare_ipv6_with_bracket_hint(self):
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with pytest.raises(ConfigurationError, match=r"\[::1\]"):
            LoadBalancerAdapter(
                manager_ip="::1",
                model="m",
                preload_model=False,
                verbose=False,
            )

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
        with patched_transport() as transport:
            mock_validate = MagicMock()
            mock_validate.json.return_value = {"supported_models": ["m"]}
            mock_validate.raise_for_status = MagicMock()
            transport.get.return_value = mock_validate

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip=manager_ip,
                model="m",
                preload_model=False,
                verbose=False,
            )
            assert adapter.manager_ip == manager_ip

    def test_rejects_unknown_constructor_option(self):
        with pytest.raises(ConfigurationError, match="temperture"):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                temperture=0.2,
            )

    def test_model_name_alias_builds(self):
        with patched_transport() as transport:
            mock_validate = MagicMock()
            mock_validate.json.return_value = {"supported_models": ["m"]}
            mock_validate.raise_for_status = MagicMock()
            transport.get.return_value = mock_validate

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model_name="m",
                preload_model=False,
                verbose=False,
            )
            assert adapter.model == "m"

    def test_model_and_model_name_together_are_refused(self):
        with pytest.raises(ConfigurationError, match="exactly one of 'model'"):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                model_name="m",
                preload_model=False,
                verbose=False,
            )

    def test_neither_model_nor_model_name_is_refused(self):
        with pytest.raises(ConfigurationError, match="exactly one of 'model'"):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                preload_model=False,
                verbose=False,
            )

    def test_options_merge_into_generation_defaults(self):
        with patched_transport() as transport:
            mock_validate = MagicMock()
            mock_validate.json.return_value = {"supported_models": ["m"]}
            mock_validate.raise_for_status = MagicMock()
            transport.get.return_value = mock_validate

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                options={"temperature": 0.3, "max_tokens": 128},
            )
            assert adapter.default_gen_kwargs["temperature"] == 0.3
            assert adapter.default_gen_kwargs["max_tokens"] == 128

    def test_options_outside_generation_options_are_refused(self):
        with pytest.raises(
            ConfigurationError,
            match="does not carry the generation option",
        ):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                generation_options=["top_p"],
                options={"temperature": 0.2},
            )

    def test_credential_option_is_rejected_before_config_export(self):
        with pytest.raises(ConfigurationError, match="credential.*authorization"):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                options={"temperature": {"authorization": "Bearer secret"}},
            )

    def test_non_str_option_key_is_rejected_as_configuration_error(self):
        with pytest.raises(ConfigurationError, match="keys must be str"):
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                options={5: 1, "bogus": 1},  # type: ignore[dict-item]
            )

    def test_custom_port(self):
        with patched_transport() as transport:
            mock_validate = MagicMock()
            mock_validate.json.return_value = {"supported_models": ["m"]}
            mock_validate.raise_for_status = MagicMock()
            transport.get.return_value = mock_validate

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                port=9999,
                preload_model=False,
                verbose=False,
            )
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
        from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

        with patched_transport() as transport:
            transport.get.side_effect = AssertionError("no request may be sent")
            with pytest.raises(ConfigurationError, match="port"):
                LoadBalancerAdapter(
                    manager_ip="10.0.0.1",
                    model="m",
                    port=port,
                    preload_model=False,
                    verbose=False,
                )
            transport.get.assert_not_called()

    @pytest.mark.parametrize("port", [1, 65535])
    def test_the_port_range_ends_are_accepted(self, port):
        with patched_transport() as transport:
            transport.get.return_value = MagicMock(
                json=MagicMock(return_value={"supported_models": ["m"]})
            )

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                port=port,
                preload_model=False,
                verbose=False,
            )
        assert adapter.base_url == f"http://10.0.0.1:{port}"

    def test_default_gen_kwargs(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        assert "temperature" in adapter.default_gen_kwargs
        assert "max_tokens" in adapter.default_gen_kwargs

    def test_custom_gen_kwargs(self):
        with patched_transport() as transport:
            mock_validate = MagicMock()
            mock_validate.json.return_value = {"supported_models": ["m"]}
            mock_validate.raise_for_status = MagicMock()
            transport.get.return_value = mock_validate

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            adapter = LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="m",
                preload_model=False,
                verbose=False,
                temperature=0.3,
                max_tokens=1024,
            )
            assert adapter.default_gen_kwargs["temperature"] == 0.3
            assert adapter.default_gen_kwargs["max_tokens"] == 1024

    def test_validation_fails_unsupported_model(self):
        with patched_transport() as transport:
            mock_response = MagicMock()
            mock_response.json.return_value = {"supported_models": ["other-model"]}
            mock_response.raise_for_status = MagicMock()
            transport.get.return_value = mock_response

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            with pytest.raises(AdapterError, match="not in the supported models"):
                LoadBalancerAdapter(
                    manager_ip="10.0.0.1",
                    model="unsupported-model",
                    verbose=False,
                    preload_model=False,
                )

    def test_validation_connection_error(self):
        with patched_transport() as transport:
            transport.get.side_effect = httpx.ConnectError("refused")

            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            with pytest.raises(DegradedResponse):
                LoadBalancerAdapter(
                    manager_ip="10.0.0.1",
                    model="any",
                    verbose=False,
                    preload_model=False,
                )


# TestMessagesToApiFormat


class TestMessagesToApiFormat:
    def test_basic_messages(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        msgs = [
            Message(role="system", content="Be helpful"),
            Message(role="user", content="Hello"),
        ]
        result = adapter._messages_to_api_format(msgs)
        assert result == [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ]

    def test_a_tool_message_is_refused_not_remapped(self, adapter_and_mocks):
        from fairlib.core.errors import ConfigurationError

        adapter, _ = adapter_and_mocks
        for tool_call_id in ("c1", None):
            msgs = [
                Message(role="user", content="q"),
                Message(role="tool", content="result", tool_call_id=tool_call_id),
            ]
            with pytest.raises(ConfigurationError, match="tool_results"):
                adapter._messages_to_api_format(msgs)

    def test_a_late_system_message_is_refused_naming_the_adapter(
        self, adapter_and_mocks
    ):
        from fairlib.core.errors import ConfigurationError

        adapter, mocks = adapter_and_mocks
        msgs = [
            Message(role="user", content="U"),
            Message(role="assistant", content="A"),
            Message(role="system", content="late"),
        ]
        with pytest.raises(
            ConfigurationError, match="LoadBalancerAdapter refused message 2"
        ):
            adapter.invoke(msgs)

    def test_load_balancer_carries_a_leading_system_run(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        result = adapter._messages_to_api_format(
            [
                Message(role="system", content="Sys-A"),
                Message(role="system", content="Sys-B"),
                Message(role="user", content="U"),
            ]
        )
        assert [m["role"] for m in result] == ["system", "system", "user"]

    def test_optional_fields_excluded_when_none(self, adapter_and_mocks):
        adapter, _ = adapter_and_mocks
        msgs = [Message(role="user", content="hi")]
        result = adapter._messages_to_api_format(msgs)
        assert "tool_call_id" not in result[0]
        assert "name" not in result[0]


# TestInvoke


class TestInvoke:
    def test_invoke_returns_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("Hello from LB!")

        result = adapter.invoke([Message(role="user", content="hi")])
        assert isinstance(result, Message)
        assert result.role == "assistant"
        assert result.content == "Hello from LB!"

    def test_invoke_empty_choices_raises(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        resp = MagicMock()
        resp.json.return_value = {"choices": []}
        resp.raise_for_status = MagicMock()
        resp.status_code = 200
        transport.post.return_value = resp

        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message(role="user", content="hi")])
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
                Message(role="system", content="sys"),
                Message(role="user", content="hi"),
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
            adapter.invoke(
                [Message(role="user", content="hi")], model="other-model", max_tokens=9
            )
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
                [Message(role="user", content="hi")],
                **{_DeniesEquality("model"): "other-model"},
            )
        assert not transport.post.called


# TestAInvoke


class TestAInvoke:
    def test_ainvoke_returns_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("async reply")

        result = asyncio.run(adapter.ainvoke([Message(role="user", content="hi")]))
        assert result.content == "async reply"


# TestStream


class TestStream:
    def test_stream_yields_single_message(self, adapter_and_mocks):
        """LoadBalancer doesn't support true streaming - returns full response."""
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("full response")

        results = list(adapter.stream([Message(role="user", content="hi")]))
        assert len(results) == 1
        assert results[0].content == "full response"


# TestAStream


class TestAStream:
    def test_astream_yields_single_message(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.post.return_value = _success_response("async stream")

        async def _run():
            results = []
            async for msg in adapter.astream([Message(role="user", content="hi")]):
                results.append(msg)
            return results

        results = asyncio.run(_run())
        assert len(results) == 1
        assert results[0].content == "async stream"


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
            adapter.invoke([Message(role="user", content="hi")])
        assert ei.value.kind is DegradedResponse.Kind.TIMEOUT
        assert transport.post.call_count == 1

    def test_503_retries_once(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}

        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            result = adapter.invoke([Message(role="user", content="hi")])
        assert result.content == "after retry"

    def test_503_retry_honors_bounded_retry_after(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        adapter.timeout = 120.0
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.headers = {"Retry-After": "90"}
        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.limit_float", return_value=0.0):
            with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
                adapter.invoke([Message(role="user", content="hi")])

        sleep.assert_called_once_with(90.0)

    def test_retry_after_nan_uses_default_and_stays_in_mal(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.headers = {"Retry-After": "nan"}
        transport.post.side_effect = [mock_503, _success_response("after retry")]

        with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
            adapter.invoke([Message(role="user", content="hi")])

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
                adapter.invoke([Message(role="user", content="hi")])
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
                adapter.invoke([Message(role="user", content="hi")])
        assert len(ei.value.raw_output) <= RAW_OUTPUT_CHARS
        assert len(str(ei.value)) < 2 * RAW_OUTPUT_CHARS

        refused = MagicMock()
        refused.status_code = 400
        refused.json.return_value = {"error": {"detail": huge}}
        transport.post.side_effect = [refused]
        with pytest.raises(DegradedResponse) as ei:
            adapter.invoke([Message(role="user", content="hi")])
        assert len(str(ei.value)) < 2 * RAW_OUTPUT_CHARS
        assert ei.value.raw_output is not None
        assert len(ei.value.raw_output) <= RAW_OUTPUT_CHARS

    def test_the_retry_warning_bounds_the_transport_error_body(
        self, adapter_and_mocks, caplog
    ):
        from fairlib.modules.mal.schema_dialects import RAW_OUTPUT_CHARS

        adapter, transport = adapter_and_mocks
        adapter.verbose = True
        failing = MagicMock()
        failing.status_code = 503
        failing.json.return_value = {"error": "E" * 1_000_000}
        failing.headers = {}
        transport.post.side_effect = [failing, failing]
        caplog.set_level(logging.WARNING)
        with patch(f"{MODULE}.back_off", new_callable=AsyncMock):
            with pytest.raises(DegradedResponse):
                adapter.invoke([Message(role="user", content="hi")])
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
                    adapter.invoke([Message(role="user", content="hi")])
        sleep.assert_called_once_with(60.0)
        assert ei.value.retry_after == 60.0

    def test_exhausted_503_timeout_bounds_retry_after_when_cap_off(
        self, adapter_and_mocks
    ):
        adapter, transport = adapter_and_mocks
        adapter.timeout = 30.0
        mock_503 = MagicMock()
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "queue full"}
        mock_503.text = "queue full"
        mock_503.headers = {"Retry-After": "1e308"}
        transport.post.side_effect = [mock_503, mock_503]

        with patch(f"{MODULE}.limit_float", return_value=0.0):
            with patch(f"{MODULE}.back_off", new_callable=AsyncMock) as sleep:
                with pytest.raises(DegradedResponse) as ei:
                    adapter.invoke([Message(role="user", content="hi")])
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
            adapter.invoke([Message(role="user", content="hi")])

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
                adapter.invoke([Message(role="user", content="hi")])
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
                adapter.invoke([Message(role="user", content="hi")])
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
                messages = [Message(role="user", content="hi")]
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
                adapter.invoke([Message(role="user", content="hi")])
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

        result = adapter.get_health_status()
        assert result["status"] == "healthy"

    def test_get_supported_models(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        mock_response = MagicMock()
        mock_response.json.return_value = {"supported_models": ["model-a", "model-b"]}
        mock_response.raise_for_status = MagicMock()
        transport.get.return_value = mock_response

        result = adapter.get_supported_models()
        assert result == ["model-a", "model-b"]


def test_describe_config_exports_endpoint_and_generation_kwargs(adapter_and_mocks):
    adapter, _ = adapter_and_mocks
    described = adapter.describe_config()
    assert described.model_name == "mistralai/Mistral-7B-Instruct-v0.3"
    assert described.adapter == "LoadBalancerAdapter"
    assert described.provider == "load_balancer"
    kwargs = described.adapter_kwargs
    assert kwargs["manager_ip"] == "10.0.0.1"
    assert kwargs["port"] == 8123
    assert "temperature" in kwargs
    assert "max_tokens" in kwargs
    assert "verbose" not in kwargs


class TestMalformedManagerBodies:
    """A body that is not a JSON object is a typed MALFORMED_RESPONSE."""

    def test_supported_models_list_body(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.return_value = ["not", "an", "object"]
        with pytest.raises(DegradedResponse) as info:
            adapter.get_supported_models()
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_health_body_that_is_not_json(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.side_effect = TypeError("boom")
        with pytest.raises(DegradedResponse) as info:
            adapter.get_health_status()
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_chat_body_that_is_a_scalar(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        resp.json.return_value = 42
        transport.post.return_value = resp
        with pytest.raises(DegradedResponse) as info:
            adapter.invoke([Message(role="user", content="hi")])
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE

    def test_supported_models_entry_that_is_not_a_list(self, adapter_and_mocks):
        adapter, transport = adapter_and_mocks
        transport.get.return_value.json.return_value = {"supported_models": 12345}
        with pytest.raises(DegradedResponse) as info:
            adapter.get_supported_models()
        assert info.value.kind is DegradedResponse.Kind.MALFORMED_RESPONSE


def test_images_are_refused_on_the_typed_channel(adapter_and_mocks):
    # The balancer's vLLM payload has no image path, so a message
    # carrying images is refused rather than silently flattened to text.
    from fairlib.core.errors import ConfigurationError

    adapter, _ = adapter_and_mocks
    with pytest.raises(ConfigurationError, match="vision"):
        adapter._messages_to_api_format(
            [Message(role="user", content="look", images=(b"img",))]
        )


class TestGenerationOptionDeclaration:
    def _build(self, **kwargs):
        with patched_transport() as transport:
            validate = MagicMock()
            validate.json.return_value = {
                "supported_models": ["mistralai/Mistral-7B-Instruct-v0.3"]
            }
            validate.raise_for_status = MagicMock()
            transport.get.return_value = validate
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            return LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="mistralai/Mistral-7B-Instruct-v0.3",
                preload_model=False,
                verbose=False,
                **kwargs,
            )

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

    def test_narrowed_options_exclude_unrequested_generation_defaults(self):
        adapter = self._build(generation_options=["top_p"])

        assert adapter.default_gen_kwargs == {}

    def test_preload_omits_max_tokens_when_not_declared(self):
        with patched_transport() as transport:
            validate = MagicMock()
            validate.json.return_value = {
                "supported_models": ["mistralai/Mistral-7B-Instruct-v0.3"]
            }
            validate.raise_for_status = MagicMock()
            transport.get.return_value = validate
            preload = MagicMock()
            preload.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
            preload.raise_for_status = MagicMock()
            preload.status_code = 200
            transport.post.return_value = preload
            from fairlib.modules.mal.load_balancer_adapter import LoadBalancerAdapter

            LoadBalancerAdapter(
                manager_ip="10.0.0.1",
                model="mistralai/Mistral-7B-Instruct-v0.3",
                generation_options=["top_p"],
                preload_model=True,
                verbose=False,
            )
            payload = transport.post.call_args.kwargs["json"]
            assert "max_tokens" not in payload
            assert set(payload) == {"model", "messages"}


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
        adapter.bind_cost_budget(budget)
        messages = [Message(role="user", content="word " * 80)]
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
    assert type(adapter).provider_option_names == frozenset()
    with pytest.raises(ConfigurationError, match="does not accept") as caught:
        adapter.invoke([Message(role="user", content="hi")], best_of="value-q7")
    assert "value-q7" not in str(caught.value)
    assert not transport.post.called
