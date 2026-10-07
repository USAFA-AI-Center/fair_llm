"""Public URL policy for a remote Jina fetch (no direct target connection).

Same rejection categories as Agent-Reach's utils/url.py, with DNS checks and
standard ports only. Jina owns resolution/redirects on its remote side; these
checks cannot pin that service's DNS answers.
"""

import asyncio
import ipaddress
import socket
import unicodedata
from urllib.parse import urlsplit, urlunsplit

from pydantic_core import PydanticCustomError

from fairlib.core.errors import ToolInvocationError

_LOCAL_NAMES = (
    "localhost",
    "local",
    "localdomain",
    "internal",
    "lan",
    "home.arpa",
    "instance-data",
    "ip6-localhost",
    "ip6-loopback",
)


def _is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not address.is_multicast and not address.is_reserved


def public_http_url(url: str) -> str:
    """Reject ambiguous, credential-bearing, local, and non-HTTP URLs."""
    message = (
        "Only public HTTP(S) URLs on standard ports without credentials are allowed."
    )
    if "\\" in url or any(
        ch.isspace() or unicodedata.category(ch).startswith("C") for ch in url
    ):
        raise PydanticCustomError("public_url", message)
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or "%" in host
            or port not in (None, 80 if parsed.scheme == "http" else 443)
            or any(host == name or host.endswith("." + name) for name in _LOCAL_NAMES)
        ):
            raise PydanticCustomError("public_url", message)
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            try:
                address = ipaddress.IPv4Address(socket.inet_aton(host))
            except OSError:
                address = None
        if address is not None:
            if not _is_public(address):
                raise PydanticCustomError("public_url", message)
            host = f"[{address}]" if address.version == 6 else str(address)
        else:
            host = host.encode("idna").decode("ascii")
            if "." not in host or any(
                not part
                or not all(c.isalnum() or c == "-" for c in part)
                or part.startswith("-")
                or part.endswith("-")
                for part in host.split(".")
            ):
                raise PydanticCustomError("public_url", message)
        return urlunsplit((parsed.scheme, host, parsed.path or "/", parsed.query, ""))
    except (UnicodeError, ValueError):
        raise PydanticCustomError("public_url", message) from None


async def check_public_dns(url: str) -> None:
    """Reject a target if any locally resolved address is non-public."""
    parsed = urlsplit(url)
    addresses = await asyncio.get_running_loop().getaddrinfo(
        parsed.hostname,
        443 if parsed.scheme == "https" else 80,
        type=socket.SOCK_STREAM,
    )
    if not addresses or any(
        not _is_public(ipaddress.ip_address(row[4][0])) for row in addresses
    ):
        raise ToolInvocationError(
            "The target must resolve only to public addresses.",
            tool_name="read_web_page",
            kind=ToolInvocationError.Kind.VALIDATION,
        )
