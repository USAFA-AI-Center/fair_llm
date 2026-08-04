"""MAL egress target derivation from adapter endpoints."""

from fairlib.modules.mal.egress_targets import _host_port_from_url


def test_https_url_defaults_to_port_443() -> None:
    assert _host_port_from_url("https://lb.internal") == ("lb.internal", 443)


def test_http_url_defaults_to_port_80() -> None:
    assert _host_port_from_url("http://lb.internal") == ("lb.internal", 80)


def test_explicit_port_preserved() -> None:
    assert _host_port_from_url("https://lb.internal:8443") == ("lb.internal", 8443)
