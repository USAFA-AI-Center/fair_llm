# <NOT_REVIEWED>
"""MAL egress target derivation from adapter endpoints."""

import importlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.modules.action.tools.grading_tool import GradeEssayFromRubricTool
from fairlib.modules.mal.egress_targets import (
    _host_port_from_url,
    declared_egress_for_llm,
    is_local_llm_adapter,
)


def test_https_url_defaults_to_port_443() -> None:
    assert _host_port_from_url("https://lb.internal") == ("lb.internal", 443)


def test_http_url_defaults_to_port_80() -> None:
    assert _host_port_from_url("http://lb.internal") == ("lb.internal", 80)


def test_explicit_port_preserved() -> None:
    assert _host_port_from_url("https://lb.internal:8443") == ("lb.internal", 8443)


def _gemini_adapter(**kwargs):
    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    from unittest.mock import MagicMock, patch

    with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        from fairlib.modules.mal.gemini_adapter import GeminiAdapter

        return GeminiAdapter(api_key="k", **kwargs)


def test_gemini_declares_the_public_endpoint_by_default() -> None:
    assert declared_egress_for_llm(ChatModel(_gemini_adapter())) == (
        ("generativelanguage.googleapis.com", 443),
    )


class _WrappedAdapter(ScriptedAdapter):
    """A ScriptedAdapter that states a transport target of its own."""

    def __init__(self, egress: object) -> None:
        super().__init__(["x"])
        self._egress = egress

    def network_egress(self):  # type: ignore[no-untyped-def]
        return self._egress


def test_a_wrapped_remote_adapter_gives_its_egress() -> None:
    model = ChatModel(_WrappedAdapter((("api.example.com", 443),)))
    assert declared_egress_for_llm(model) == (("api.example.com", 443),)
    assert is_local_llm_adapter(model) is False


def test_a_wrapped_local_adapter_is_local_and_gives_none() -> None:
    model = ChatModel(_WrappedAdapter(()))
    assert declared_egress_for_llm(model) is None
    assert is_local_llm_adapter(model) is True


def test_a_subclass_of_chat_model_answers_from_its_adapter_too() -> None:
    class _Subclass(ChatModel):
        pass

    remote = _Subclass(_WrappedAdapter((("api.example.com", 443),)))
    assert declared_egress_for_llm(remote) == (("api.example.com", 443),)
    assert is_local_llm_adapter(remote) is False
    assert is_local_llm_adapter(_Subclass(_WrappedAdapter(()))) is True


def test_an_object_only_claiming_to_be_a_chat_model_declares_nothing() -> None:
    """The real type decides, so a __class__ claim gets no say in declared egress."""
    claimant = MagicMock(spec=ChatModel)
    assert declared_egress_for_llm(claimant) is None
    assert is_local_llm_adapter(claimant) is False


def test_a_wrapped_adapters_malformed_answer_is_refused() -> None:
    model = ChatModel(_WrappedAdapter("api.example.com"))
    with pytest.raises(ConfigurationError, match="_WrappedAdapter"):
        declared_egress_for_llm(model)


def test_a_grading_tool_over_a_wrapped_remote_adapter_declares_its_target(
    tmp_path: Path,
) -> None:
    tool = GradeEssayFromRubricTool(
        ChatModel(_WrappedAdapter((("api.example.com", 443),))), tmp_path
    )
    assert tool.network_egress == (("api.example.com", 443),)


def test_a_grading_tool_over_a_wrapped_local_adapter_declares_no_egress(
    tmp_path: Path,
) -> None:
    tool = GradeEssayFromRubricTool(ChatModel(_WrappedAdapter(())), tmp_path)
    assert tool.network_egress is VERIFIED_NO_AGENT_SIDE_EGRESS


@pytest.mark.parametrize(
    "sdk, module, name, host",
    [
        ("openai", "openai_adapter", "OpenAIAdapter", "api.openai.com"),
        ("anthropic", "anthropic_adapter", "AnthropicAdapter", "api.anthropic.com"),
        (
            "google.genai",
            "gemini_adapter",
            "GeminiAdapter",
            "generativelanguage.googleapis.com",
        ),
    ],
)
def test_a_provider_adapter_declares_its_one_target(sdk, module, name, host):
    pytest.importorskip(sdk)
    adapter = getattr(importlib.import_module(f"fairlib.modules.mal.{module}"), name)
    assert adapter(api_key="k").network_egress() == ((host, 443),)
