# <NOT_REVIEWED>
"""A scripted transport for tests of LoadBalancerAdapter.

patched_transport() replaces the load balancer module's httpx for as long
as its block runs. Every client the adapter builds while it is active
answers through the Transport the block yields: get is the synchronous
client's get (the supported-models and health reads), and post is the
asynchronous client's post (every chat request, on every call entry).
Both are MagicMocks a test scripts with return_value or side_effect and
reads with call_args, and they are read at call time, so a test may also
replace one; a post that returns an awaitable is awaited. httpx's own
exception, limit and timeout types stay real.

The asynchronous client the adapter keeps is a test double, not an
httpx.AsyncClient, so every entry passes it through and it keeps answering
through the same Transport after the block has ended.
"""

import contextlib
import inspect
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import httpx

MODULE = "fairlib.modules.mal.load_balancer_adapter"


class Transport:
    """What the stand-in clients answer with, and the keywords each was built with."""

    def __init__(self) -> None:
        self.get = MagicMock(name="get")
        self.post = MagicMock(name="post")
        self.sync_clients: List[Dict[str, Any]] = []
        self.async_clients: List[Dict[str, Any]] = []


class _SyncClient:
    def __init__(self, transport: Transport, **kwargs: Any) -> None:
        self.transport = transport
        transport.sync_clients.append(kwargs)

    def get(self, url: str, **kwargs: Any) -> Any:
        return self.transport.get(url, **kwargs)

    def close(self) -> None:
        pass

    def __enter__(self) -> "_SyncClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _AsyncClient:
    def __init__(self, transport: Transport, **kwargs: Any) -> None:
        self.transport = transport
        transport.async_clients.append(kwargs)

    async def post(self, url: str, **kwargs: Any) -> Any:
        # A scripted post may be an AsyncMock or return a coroutine (one
        # that waits in a conformance gate, say); its result is awaited.
        reply = self.transport.post(url, **kwargs)
        if inspect.isawaitable(reply):
            reply = await reply
        return reply

    async def aclose(self) -> None:
        pass


def standin_httpx(transport: Transport) -> SimpleNamespace:
    """httpx as the adapter module sees it: real types, scripted clients."""
    names = {name: getattr(httpx, name) for name in dir(httpx) if name[:1] != "_"}
    names["Client"] = lambda **kwargs: _SyncClient(transport, **kwargs)
    names["AsyncClient"] = lambda **kwargs: _AsyncClient(transport, **kwargs)
    return SimpleNamespace(**names)


def json_response(payload: Any, status_code: int = 200) -> MagicMock:
    """A response double carrying payload as its JSON body."""
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.raise_for_status = MagicMock()
    response.headers = {}
    return response


@contextlib.contextmanager
def patched_transport() -> Iterator[Transport]:
    """The load balancer module's httpx, replaced by scripted clients for the block."""
    transport = Transport()
    with patch(f"{MODULE}.httpx", standin_httpx(transport)):
        yield transport
