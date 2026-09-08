"""URL safety checks for web fetching and crawling."""

from __future__ import annotations

import ipaddress
import re
import socket
import unicodedata
from urllib.parse import unquote, urlparse

from fairlib.core.errors import (
    CapabilityDeniedError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.limits import bounded
from fairlib.core.security_context import current_security_manager
from fairlib.core.text_hygiene import strip_invisible_text

_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "168.63.129.16",  # Azure IMDS / wire server
        "metadata.google.internal",
    }
)
_AZURE_IMDS = ipaddress.IPv4Address("168.63.129.16")
# DNS rebinding helpers that embed IPs in the hostname.
_REBIND_SUFFIXES = (".nip.io", ".sslip.io")
_IPV4_OCTET = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.IGNORECASE)
# After unquote, hostnames must be DNS-safe ASCII (labels + dots + hyphen).
_SAFE_HOST = re.compile(r"^[a-z0-9.-]+$")


def validate_url_syntax(url: str, *, tool_name: str = "web_fetch") -> tuple[str, int]:
    """Validate scheme/host/metadata without DNS resolution.

    Use for inline/provider content that will not trigger an outbound fetch.
    """
    url = strip_invisible_text(url)
    # Reject controls/line separators even when text_hygiene is off.
    if any(
        ch.isspace() or unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in url
    ):
        raise ToolInvocationError(
            "URL contains control or whitespace characters",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    try:
        parsed = urlparse(url.strip())
    except ValueError as exc:
        raise ToolInvocationError(
            "Invalid URL",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        ) from exc
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ToolInvocationError(
            f"Unsupported URL scheme: {scheme or 'missing'}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    # Percent-encoded and fullwidth hosts must not bypass the no-DNS path.
    host = (
        unicodedata.normalize("NFKC", unquote((parsed.hostname or "")))
        .lower()
        .rstrip(".")
    )
    if not host:
        raise ToolInvocationError(
            "URL missing hostname",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    if not host.isascii():
        raise ToolInvocationError(
            f"Blocked non-ASCII or encoded host: {bounded(host, 100)}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
    addr = _coerce_ipv4_literal(host)
    if addr is None and not _SAFE_HOST.match(host):
        raise ToolInvocationError(
            f"Blocked non-ASCII or encoded host: {bounded(host, 100)}",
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
    for suffix in _REBIND_SUFFIXES:
        if host == suffix[1:] or host.endswith(suffix):
            raise ToolInvocationError(
                f"Blocked DNS-rebinding host: {host}",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
    if addr is not None:
        _check_addr(addr, host, tool_name=tool_name)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ToolInvocationError(
            "Invalid URL port",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        ) from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    return host, port


def _parse_ipv4_part(part: str) -> int | None:
    """Parse one IPv4 component (decimal / 0x hex / leading-zero octal)."""
    if not part or not _IPV4_OCTET.match(part):
        return None
    try:
        if part.lower().startswith("0x"):
            return int(part, 16)
        if len(part) > 1 and part.startswith("0") and part.isdigit():
            return int(part, 8)
        return int(part, 10)
    except ValueError:
        return None


def _coerce_ipv4_literal(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Decode dotted, short, decimal, hex, and octal IPv4 host literals.

    Browsers/curl accept forms like 127.1, 2130706433, 0x7f000001
    that ipaddress.ip_address rejects - block those when private/reserved.
    """
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass

    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return None
    nums: list[int] = []
    for part in parts:
        value = _parse_ipv4_part(part)
        if value is None:
            return None
        nums.append(value)

    try:
        if len(nums) == 1:
            if nums[0] > 0xFFFFFFFF:
                return None
            return ipaddress.IPv4Address(nums[0])
        if len(nums) == 2:
            a, b = nums
            if a > 0xFF or b > 0xFFFFFF:
                return None
            return ipaddress.IPv4Address((a << 24) | b)
        if len(nums) == 3:
            a, b, c = nums
            if a > 0xFF or b > 0xFF or c > 0xFFFF:
                return None
            return ipaddress.IPv4Address((a << 24) | (b << 16) | c)
        if any(x > 0xFF for x in nums):
            return None
        a, b, c, d = nums
        return ipaddress.IPv4Address((a << 24) | (b << 16) | (c << 8) | d)
    except (ValueError, ipaddress.AddressValueError):
        return None


def validate_fetch_url(url: str, *, tool_name: str = "web_fetch") -> tuple[str, int]:
    """Validate URL and resolve DNS to reject private/reserved destinations."""
    host, port = validate_url_syntax(url, tool_name=tool_name)
    _reject_private_host(host, tool_name=tool_name)
    return host, port


def _apply_managers(
    host: str,
    port: int,
    *,
    tool_name: str,
    security_manager=None,
) -> None:
    """Both ambient and injected managers must allow when both are set."""
    managers = []
    ctx = current_security_manager()
    if ctx is not None:
        managers.append(ctx)
    if security_manager is not None and security_manager is not ctx:
        managers.append(security_manager)
    for security in managers:
        try:
            security.validate_network_egress(host, port)
        except CapabilityDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc),
                host=host,
                port=port,
                tool_name=tool_name,
            ) from exc
        except EgressPolicyDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc),
                host=exc.host,
                port=exc.port,
                tool_name=tool_name,
            ) from exc


def validate_declared_egress(
    url: str,
    *,
    tool_name: str,
    security_manager=None,
) -> tuple[str, int]:
    """Syntax + dual-manager host check without DNS (inline / no-socket)."""
    host, port = validate_url_syntax(url, tool_name=tool_name)
    _apply_managers(host, port, tool_name=tool_name, security_manager=security_manager)
    return host, port


def validate_fetch_egress(
    url: str,
    *,
    tool_name: str,
    security_manager=None,
) -> tuple[str, int]:
    """Syntax + DNS + dual-manager egress check for a fetch URL."""
    host, port = validate_fetch_url(url, tool_name=tool_name)
    _apply_managers(host, port, tool_name=tool_name, security_manager=security_manager)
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
        if not resolved:
            raise ToolInvocationError(
                f"Cannot resolve host: {host}",
                tool_name=tool_name,
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )
        for item in resolved:
            _check_addr(ipaddress.ip_address(item[4][0]), host, tool_name=tool_name)
        return
    _check_addr(addr, host, tool_name=tool_name)


def _check_addr(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    host: str,
    *,
    tool_name: str,
) -> None:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if (
        addr == _AZURE_IMDS
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_multicast
        or (isinstance(addr, ipaddress.IPv6Address) and addr.is_site_local)
        or addr in ipaddress.ip_network("100.64.0.0/10")
    ):
        raise ToolInvocationError(
            f"Blocked private/reserved address: {host}",
            tool_name=tool_name,
            kind=ToolInvocationError.Kind.EGRESS_DENIED,
        )
