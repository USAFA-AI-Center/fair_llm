# <NOT_REVIEWED>
"""Running an HTTP adapter's one async call path from every call entry.

The MAL's httpx-based adapters implement each call once, as a coroutine
under the resilience guard. run_sync, from the sync worker in core, runs that
coroutine for a synchronous entry, whether or not an event loop is running on
the calling thread. LoopBoundClient keeps an adapter's shared httpx.AsyncClient
usable when a call arrives on another event loop, closing the client it replaces, and
call_client gives a synchronous entry a client of its own for the length
of one call. tls_context is the one TLS context those clients verify
with, so a per-call client costs no context build, and built_client is
the one place a failure to build a client is typed. uncapped_limits is the
pool those clients are built with. back_off is the one awaited retry
delay, so a waiting call holds no thread.

Everything here is private to the MAL; the adapters supply their own
client factories, so every client is still built in the adapter's module.
"""

import asyncio
import contextlib
import ssl
import threading
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Optional,
    Tuple,
)

import httpx

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.core.log import get_logger

logger = get_logger(__name__)

# The TLS context every client the HTTP adapters build verifies with,
# built on first use.
_tls_context: Optional[ssl.SSLContext] = None
_tls_lock = threading.Lock()


def tls_context() -> ssl.SSLContext:
    """The one TLS context the clients the HTTP adapters build verify with.

    httpx builds a new verifying context for every client that is not
    given one, which costs more than the rest of building the client, and
    a synchronous call builds a client per call. This context is built once,
    on first use, the way httpx builds its default (certifi, or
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


def genuine_client(client: Any) -> bool:
    """Whether client is a real httpx.AsyncClient, which binds to an event loop.

    Anything else installed on an adapter's client attribute is a test
    double, and the adapter passes it through on every entry.
    """
    return isinstance(client, httpx.AsyncClient)


class _Held:
    """A real client the calls of one loop hold, and whether it was replaced."""

    __slots__ = ("client", "calls", "replaced")

    def __init__(self, client: Any) -> None:
        self.client = client
        self.calls = 0
        self.replaced = False


async def _close_client(client: Any) -> None:
    """Close a client the adapter no longer hands out; a failure is logged, never raised."""
    try:
        await client.aclose()
    except Exception as exc:
        logger.warning(
            "closing a replaced client failed: %s: %s",
            exception_type_name(exc),
            exception_text(exc),
        )


def built_client(factory: Callable[[], Any]) -> Any:
    """A new client from factory, a failure to build it typed.

    Every client the HTTP adapters build is built through here, directly
    (a constructor's client, a manager read's client, a synchronous
    stream's client) or through call_client and LoopBoundClient.

    A factory that raises a raw Exception (the shared TLS context failing
    to build from a bad SSL_CERT_FILE, an ssl.SSLError or OSError, say)
    raises ConfigurationError naming that error's type and bounded text,
    the error chained: the adapter cannot make a client, a setup problem
    the caller fixes. A FairlibError passes through unchanged, and so does
    a BaseException that is not an Exception (a cancellation, an
    interrupt).
    """
    try:
        return factory()
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            "the adapter could not build its HTTP client: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


class LoopBoundClient:
    """The client an adapter's async calls share, bound to one event loop at a time.

    httpx.AsyncClient binds its connection pool to the first loop that
    uses it, and touching that pool from another loop raises. The adapter's
    own client attribute stays the one place the client lives: read and
    store are its getter and setter, and reading it, comparing the running
    loop with the loop it is bound to, replacing a real client that has
    crossed loops with a new one from the adapter's factory, and storing
    that one happen under one lock, so callers on several loops at once
    never see a client paired with another loop. A call holds the client
    it is handed for its length (lease). A replaced client is closed on
    its own loop: when the last call holding it ends, or at once when none
    does and that loop is still running; one whose loop is no longer
    running holds only sockets of that loop and is left to the garbage
    collector. Callers that alternate between loops on one instance build
    a client at every switch. A test double installed on the attribute is
    never replaced, held or closed.
    """

    def __init__(
        self,
        read: Callable[[], Any],
        store: Callable[[Any], None],
        factory: Callable[[], Any],
    ) -> None:
        self._read = read
        self._store = store
        self._factory = factory
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()
        # The real clients calls hold now, by identity.
        self._held: Dict[int, _Held] = {}

    @contextlib.asynccontextmanager
    async def lease(self) -> AsyncIterator[Any]:
        """The client one call on the running loop uses, held until the call ends."""
        loop = asyncio.get_running_loop()
        with self._lock:
            client, retired = self._bound_locked(loop)
            held = None
            if genuine_client(client):
                held = self._held.get(id(client))
                if held is None or held.client is not client:
                    held = self._held[id(client)] = _Held(client)
                held.calls += 1
        self._close_now(retired)
        if held is None:
            yield client
            return
        try:
            yield client
        finally:
            with self._lock:
                held.calls -= 1
                last = held.calls == 0
                if last:
                    self._held.pop(id(client), None)
            if last and held.replaced:
                await _close_client(client)

    def _bound_locked(
        self, loop: asyncio.AbstractEventLoop
    ) -> Tuple[Any, Optional[Tuple[Any, asyncio.AbstractEventLoop]]]:
        """The client for loop, stored, and a replaced client no call holds.

        The new client is built before the current one is marked replaced,
        so a factory that raises leaves the current client stored, bound
        to its loop and open; its failure is typed as built_client types it.
        """
        client = self._read()
        retired = None
        previous = self._loop
        if previous is not None and previous is not loop and genuine_client(client):
            fresh = built_client(self._factory)
            held = self._held.get(id(client))
            if held is not None and held.client is client:
                # Calls on its own loop still hold it; the last one closes it.
                held.replaced = True
            else:
                retired = (client, previous)
            client = fresh
            self._store(client)
        self._loop = loop
        return client, retired

    @staticmethod
    def _close_now(
        retired: Optional[Tuple[Any, asyncio.AbstractEventLoop]],
    ) -> None:
        """Close a replaced client no call holds on its own loop, while that loop runs."""
        if retired is None:
            return
        client, loop = retired
        if loop.is_closed() or not loop.is_running():
            return
        closing = _close_client(client)
        try:
            asyncio.run_coroutine_threadsafe(closing, loop)
        except RuntimeError:
            # The loop closed in between; its sockets went with it.
            closing.close()


@contextlib.asynccontextmanager
async def call_client(installed: Any, factory: Callable[[], Any]) -> AsyncIterator[Any]:
    """The client one synchronous call uses, for the length of that call.

    A real client installed on the adapter belongs to the loop its async
    callers run on, so a synchronous call builds its own from factory and
    closes it on the same loop before that loop ends; the adapter's state
    is never touched, so one instance serves concurrent synchronous calls
    across threads. A test double installed on the adapter is used as is
    and never closed. A factory failure is typed as built_client types it.
    """
    if not genuine_client(installed):
        yield installed
        return
    client = built_client(factory)
    try:
        yield client
    finally:
        # A close failure is logged, never raised: teardown must not mask
        # the call's outcome.
        try:
            await client.aclose()
        except Exception as exc:
            logger.warning(
                "closing the per-call client failed: %s: %s",
                exception_type_name(exc),
                exception_text(exc),
            )
