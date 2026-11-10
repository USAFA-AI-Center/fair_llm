# <NOT_REVIEWED>
# tests/modules/mal/lb_transport.py
"""A scripted transport for tests of LoadBalancerAdapter.

patched_transport() replaces httpx, as the load balancer module and the client
factory it shares see it, for as long as its block runs. Every client the adapter
builds while it is active answers through the Transport the block yields: get is the
client's get (the supported-models and health reads), and post is the client's post
(every chat request). Both are MagicMocks a test scripts with return_value or
side_effect and reads with call_args, and they are read at call time, so a test may
also replace one; a call that returns an awaitable is awaited. httpx's own exception,
limit and timeout types stay real.

Building an adapter needs no transport, and a call reads the supported models first
and builds a client on each new event loop, so a call stays inside the block.
"""

import contextlib
import inspect
from types import SimpleNamespace
from typing import Any, Dict, Generator, List
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from tests.modules.mal.adapter_access import use_client

MODULE = "fairlib.modules.mal.load_balancer_adapter"
FACTORY_MODULE = "fairlib.modules.mal.client_per_loop"


class Transport:
    """What the stand-in clients answer with, and the keywords each was built with."""

    def __init__(self) -> None:
        self.get = MagicMock(name="get")
        self.post = MagicMock(name="post")
        self.async_clients: List[Dict[str, Any]] = []


class _AsyncClient:
    def __init__(self, transport: Transport, **kwargs: Any) -> None:
        self.transport = transport
        transport.async_clients.append(kwargs)

    async def get(self, url: str, **kwargs: Any) -> Any:
        reply = self.transport.get(url, **kwargs)
        if inspect.isawaitable(reply):
            reply = await reply
        return reply

    async def post(self, url: str, **kwargs: Any) -> Any:
        # A scripted post may be an AsyncMock or return a coroutine (one
        # that waits in a conformance gate, say); its result is awaited.
        reply = self.transport.post(url, **kwargs)
        if inspect.isawaitable(reply):
            reply = await reply
        return reply

    async def aclose(self) -> None:
        pass

    async def __aenter__(self) -> "_AsyncClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def standin_httpx(transport: Transport) -> SimpleNamespace:
    """httpx as the adapter module sees it: real types, scripted clients."""
    names = {name: getattr(httpx, name) for name in dir(httpx) if name[:1] != "_"}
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


def scripted_transport(adapter: Any) -> Transport:
    """A Transport for a builder a test calls: it answers adapter alone, with no patch.

    Its chat posts go through the transport's post, and its supported-models read
    names its own model.
    """
    transport = Transport()
    use_client(adapter, _AsyncClient(transport))
    adapter.get_supported_models = AsyncMock(return_value=[adapter.model_name])
    return transport


@contextlib.contextmanager
def patched_transport() -> Generator[Transport, None, None]:
    """httpx, as the load balancer sees it, replaced by scripted clients for the block."""
    transport = Transport()
    standin = standin_httpx(transport)
    with patch(f"{MODULE}.httpx", standin), patch(f"{FACTORY_MODULE}.httpx", standin):
        yield transport
