"""URL safety checks for web fetching and crawling."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from fairlib.core.errors import ToolInvocationError

_BLOCKED_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
    }
)


def validate_fetch_url(url: str, *, tool_name: str = "web_fetch") -> tuple[str, int]:
    """Validate URL scheme/host and return (host, port) for egress checks."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ToolInvocationError(
            f"Unsupported URL scheme: {scheme or 'missing'}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise ToolInvocationError(
            "URL missing hostname",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    if host in _METADATA_HOSTS:
        raise ToolInvocationError(
            f"Blocked metadata host: {host}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    port = parsed.port or (443 if scheme == "https" else 80)
    _reject_private_host(host)
    return host, port


def _reject_private_host(host: str) -> None:
    if host == "localhost":
        raise ToolInvocationError(
            "Blocked localhost destination",
            tool_name="web_fetch",
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        try:
            resolved = socket.getaddrinfo(host, None)
        except socket.gaierror as exc:
            raise ToolInvocationError(
                f"Cannot resolve host: {host}",
                tool_name="web_fetch",
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            ) from exc
        for item in resolved:
            addr = ipaddress.ip_address(item[4][0])
            _check_addr(addr, host)
        return
    _check_addr(addr, host)


def _check_addr(addr: ipaddress._BaseAddress, host: str) -> None:
    for network in _BLOCKED_NETWORKS:
        if addr in network:
            raise ToolInvocationError(
                f"Blocked private/reserved address: {host}",
                tool_name="web_fetch",
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
