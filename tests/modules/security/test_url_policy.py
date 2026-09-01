"""SSRF URL policy tests."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.security.url_policy import validate_fetch_url


def test_validate_fetch_url_accepts_public_https():
    host, port = validate_fetch_url("https://example.com/path")
    assert host == "example.com"
    assert port == 443


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/admin",
        "http://localhost/internal",
        "http://10.0.0.5/data",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://0.0.0.0/",
        "http://100.100.100.200/",
    ],
)
def test_validate_fetch_url_blocks_private_and_metadata(url):
    with pytest.raises(ToolInvocationError):
        validate_fetch_url(url)
