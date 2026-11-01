# <NOT_REVIEWED>
"""The clients an adapter calls its provider through.

ClientPerLoop holds a client for each running event loop, built_client is the one
place a failure to build a client is typed, and new_http_client is the factory of an
adapter that calls its provider over plain httpx. Everything here is private to the
MAL; an adapter on an SDK supplies its own client factory.
"""

import asyncio
import threading
import weakref
from typing import Any, Callable, Optional

import httpx

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exception_text, exception_type_name
from fairlib.modules.mal._sync_bridge import tls_context, uncapped_limits


def new_http_client(*, timeout: Optional[float]) -> Any:
    """A new httpx client: the timeout, no connection cap, the shared TLS context."""
    return httpx.AsyncClient(
        timeout=timeout, limits=uncapped_limits(), verify=tls_context()
    )


def built_client(factory: Callable[[], Any]) -> Any:
    """A new client from factory, a failure to build it typed.

    Every client the HTTP adapters build is built through here, directly (a manager
    read's client) or through ClientPerLoop.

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


class ClientPerLoop:
    """One client for each running event loop, for an adapter calling through an SDK.

    A client's connection pool belongs to the loop that opened it. On another loop
    a pooled connection takes the request and never hands back the reply, so the
    SDK retries and the provider sees the call twice, or it raises outright. One
    adapter serves calls on many loops at once, and each loop gets its own client.

    factory runs once here, so a client that cannot be built fails where the adapter
    is constructed, and the first loop to call takes that client. A closed loop's
    client is dropped at the next call on any loop, so a caller running each call on
    a fresh loop holds no more than one spent client; its sockets go to the garbage
    collector, since nothing can close them with their loop gone. A failure to build
    a client is typed as built_client types it.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._unclaimed: Any = built_client(factory)
        self._clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Any]" = (
            weakref.WeakKeyDictionary()
        )

    def current(self) -> Any:
        """The client of the running loop."""
        loop = asyncio.get_running_loop()
        with self._lock:
            for known in [known for known in self._clients if known.is_closed()]:
                del self._clients[known]
            client = self._clients.get(loop)
            if client is None:
                client, self._unclaimed = self._unclaimed, None
                if client is None:
                    client = built_client(self._factory)
                self._clients[loop] = client
            return client
