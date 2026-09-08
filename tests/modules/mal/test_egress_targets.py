"""MAL egress target derivation from adapter endpoints."""

from fairlib.modules.mal.egress_targets import _host_port_from_url


def test_https_url_defaults_to_port_443() -> None:
    assert _host_port_from_url("https://lb.internal") == ("lb.internal", 443)


def test_http_url_defaults_to_port_80() -> None:
    assert _host_port_from_url("http://lb.internal") == ("lb.internal", 80)


def test_explicit_port_preserved() -> None:
    assert _host_port_from_url("https://lb.internal:8443") == ("lb.internal", 8443)


def _gemini_adapter(**kwargs):
    import pytest

    pytest.importorskip("google.genai", reason="google-genai SDK not installed")
    from unittest.mock import MagicMock, patch

    with patch("fairlib.modules.mal.gemini_adapter.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        from fairlib.modules.mal.gemini_adapter import GeminiAdapter

        return GeminiAdapter(api_key="k", **kwargs)


def test_gemini_declares_the_public_endpoint_by_default() -> None:
    from fairlib.modules.mal.egress_targets import declared_egress_for_llm

    assert declared_egress_for_llm(_gemini_adapter()) == (
        ("generativelanguage.googleapis.com", 443),
    )


def test_gemini_declares_the_gateway_host_when_base_url_is_set() -> None:
    from fairlib.modules.mal.egress_targets import declared_egress_for_llm

    adapter = _gemini_adapter(base_url="https://gateway.example.mil:8443/genai")
    assert declared_egress_for_llm(adapter) == (("gateway.example.mil", 8443),)
