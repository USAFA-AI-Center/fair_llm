# <NOT_REVIEWED>
"""What the MAL's httpx-based adapters share to build a client and wait out a retry.

tls_context is the one TLS context those clients verify with, so building a client
costs no context build. uncapped_limits is the pool they are built with. back_off is
the one awaited retry delay, so a waiting call holds no thread.

Everything here is private to the MAL.
"""

import asyncio
import ssl
import threading
from typing import Optional

import httpx

# The TLS context every client the HTTP adapters build verifies with,
# built on first use.
_tls_context: Optional[ssl.SSLContext] = None
_tls_lock = threading.Lock()


def tls_context() -> ssl.SSLContext:
    """The one TLS context the clients the HTTP adapters build verify with.

    httpx builds a new verifying context for every client that is not
    given one, which costs more than the rest of building the client, and
    an adapter builds a client per event loop and per manager read. This context
    is built once, on first use, the way httpx builds its default (certifi, or
    SSL_CERT_FILE / SSL_CERT_DIR when set), and shared by every client; an
    ssl.SSLContext is safe to share across threads and event loops.
    """
    global _tls_context
    with _tls_lock:
        if _tls_context is None:
            _tls_context = httpx.create_ssl_context()
        return _tls_context


def uncapped_limits() -> httpx.Limits:
    """httpx connection limits with no cap, for every client the HTTP adapters build.

    httpx's default pool holds 100 connections, so the 101st concurrent
    call would wait in the client for a free one. The adapters that build
    their clients here declare no client-side bound
    (guaranteed_concurrent_calls None), so those clients carry none.
    """
    return httpx.Limits(max_connections=None, max_keepalive_connections=None)


async def back_off(seconds: float) -> None:
    """Wait seconds before a retry, holding no thread."""
    await asyncio.sleep(seconds)
