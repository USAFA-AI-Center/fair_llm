"""URL safety checks for web fetching and crawling."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from fairlib.core.errors import ToolInvocationError

_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
    }
)


def validate_url_syntax(url: str, *, tool_name: str = "web_fetch") -> tuple[str, int]:
    """Validate scheme/host/metadata without DNS resolution.

    Use for inline/provider content that will not trigger an outbound fetch.
    """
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
    if host == "localhost":
        raise ToolInvocationError(
            "Blocked localhost destination",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        _check_addr(addr, host, tool_name=tool_name)
    port = parsed.port or (443 if scheme == "https" else 80)
    return host, port


def validate_fetch_url(url: str, *, tool_name: str = "web_fetch") -> tuple[str, int]:
    """Validate URL and resolve DNS to reject private/reserved destinations."""
    host, port = validate_url_syntax(url, tool_name=tool_name)
    _reject_private_host(host, tool_name=tool_name)
    return host, port


def _reject_private_host(host: str, *, tool_name: str) -> None:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        try:
            resolved = socket.getaddrinfo(host, None)
        except socket.gaierror as exc:
            raise ToolInvocationError(
                f"Cannot resolve host: {host}",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            ) from exc
        for item in resolved:
            _check_addr(ipaddress.ip_address(item[4][0]), host, tool_name=tool_name)
        return
    _check_addr(addr, host, tool_name=tool_name)


def _check_addr(addr: ipaddress._BaseAddress, host: str, *, tool_name: str) -> None:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_multicast
        or addr in ipaddress.ip_network("100.64.0.0/10")
    ):
        raise ToolInvocationError(
            f"Blocked private/reserved address: {host}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
