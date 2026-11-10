# <NOT_REVIEWED>
# tests/modules/mal/test_client_per_loop.py
"""The clients of the MAL: one per running event loop, the shared TLS context, a failure typed."""

import ast
import asyncio
import gc
import ssl
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import httpx
import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text
from fairlib.modules.mal import client_per_loop
from fairlib.modules.mal.client_per_loop import ClientPerLoop, built_client


class _SdkClient:
    """A stand-in client that can be weakly referenced."""


def _counted_factory() -> tuple[Any, list[Any]]:
    built: list[Any] = []

    def factory() -> _SdkClient:
        client = _SdkClient()
        built.append(weakref.ref(client))
        return client

    return factory, built


def test_the_first_loop_takes_the_client_built_at_construction():
    factory, built = _counted_factory()
    clients = ClientPerLoop(factory)
    assert len(built) == 1

    async def read() -> tuple[Any, Any]:
        return clients.current(), clients.current()

    first, again = asyncio.run(asyncio.wait_for(read(), 5))
    assert first is again
    assert first is built[0]()
    assert len(built) == 1


def test_a_factory_failure_at_construction_is_typed():
    def factory() -> Any:
        raise ssl.SSLError("not a certificate")

    with pytest.raises(ConfigurationError, match="SSLError"):
        ClientPerLoop(factory)


def test_a_factory_failure_on_a_later_loop_is_typed_and_leaves_the_first_client():
    calls = []

    def factory() -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise ssl.SSLError("not a certificate")
        return _SdkClient()

    clients = ClientPerLoop(factory)

    async def read() -> Any:
        return clients.current()

    first_loop = asyncio.new_event_loop()
    try:
        first = first_loop.run_until_complete(asyncio.wait_for(read(), 5))
        with pytest.raises(ConfigurationError, match="SSLError"):
            asyncio.run(asyncio.wait_for(read(), 5))
        assert first_loop.run_until_complete(asyncio.wait_for(read(), 5)) is first
    finally:
        first_loop.close()


def test_threads_on_their_own_loops_each_hold_one_client_at_once():
    factory, built = _counted_factory()
    clients = ClientPerLoop(factory)
    count = 8
    meet = threading.Barrier(count)
    seen: list[Any] = [None] * count

    async def read() -> Any:
        before = clients.current()
        await asyncio.to_thread(meet.wait, 5)
        assert clients.current() is before
        return before

    def run(slot: int) -> None:
        seen[slot] = asyncio.run(asyncio.wait_for(read(), 10))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
        assert not thread.is_alive()
    assert all(client is not None for client in seen)
    assert len({id(client) for client in seen}) == count
    assert len(built) == count


def test_the_client_of_a_closed_loop_is_dropped_at_the_next_call():
    factory, built = _counted_factory()
    clients = ClientPerLoop(factory)

    # A real client's sockets hold their loop, so the weak key alone would never fire.
    loops = []

    async def read() -> None:
        loops.append(asyncio.get_running_loop())
        clients.current()

    for _ in range(3):
        asyncio.run(asyncio.wait_for(read(), 5))
    gc.collect()
    assert [ref() is not None for ref in built] == [False, False, True]


def test_a_loop_nothing_refers_to_takes_its_client_with_it():
    factory, built = _counted_factory()
    clients = ClientPerLoop(factory)

    async def read() -> None:
        clients.current()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(asyncio.wait_for(read(), 5))
    loop.close()
    del loop
    gc.collect()
    assert built[0]() is None


def test_the_tls_context_is_built_once_and_shared_by_every_caller(monkeypatch):
    builds = []
    real_build = httpx.create_ssl_context

    def counting_build(*args, **kwargs):
        builds.append(threading.current_thread().name)
        # Widen the window in which concurrent first callers could each build one.
        time.sleep(0.05)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(httpx, "create_ssl_context", counting_build)
    monkeypatch.setattr(client_per_loop, "_tls_context", None)
    seen = []
    callers = [
        threading.Thread(target=lambda: seen.append(client_per_loop.tls_context()))
        for _ in range(8)
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(5.0)
    seen.append(client_per_loop.tls_context())
    assert len(builds) == 1
    assert len(seen) == 9
    assert all(context is seen[0] for context in seen)
    assert isinstance(seen[0], ssl.SSLContext)


class _NoClient(Exception):
    """The raw error a failing client factory raises."""


def _failing_factory(error: BaseException) -> Any:
    def build() -> Any:
        raise error

    return build


@pytest.mark.parametrize(
    "error",
    [
        ssl.SSLError(1, "no certificate or crl found"),
        FileNotFoundError(2, "No such file or directory"),
        _NoClient("no client"),
    ],
    ids=["ssl-error", "os-error", "other-exception"],
)
def test_a_client_factory_failure_is_a_configuration_error(error):
    with pytest.raises(ConfigurationError) as raised:
        built_client(_failing_factory(error))
    assert raised.value.__cause__ is error
    assert type(error).__name__ in str(raised.value)
    assert exception_text(error) in str(raised.value)


def test_a_client_factory_failure_reports_bounded_text():
    with pytest.raises(ConfigurationError) as raised:
        built_client(_failing_factory(_NoClient("x" * 100_000)))
    assert len(str(raised.value)) < 20_000


@pytest.mark.parametrize(
    "error",
    [ConfigurationError("unset endpoint"), asyncio.CancelledError()],
    ids=["fairlib-error", "cancelled"],
)
def test_a_typed_or_base_exception_from_the_factory_passes_through(error):
    with pytest.raises(type(error)) as raised:
        built_client(_failing_factory(error))
    assert raised.value is error


# The calls that build an HTTP client or the TLS context it verifies with.
_HTTPX_CLIENTS = frozenset({"Client", "AsyncClient", "create_ssl_context"})


def _builds_a_client(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "tls_context"
    if isinstance(func, ast.Attribute):
        if func.attr == "_new_client":
            return True
        return (
            func.attr in _HTTPX_CLIENTS
            and isinstance(func.value, ast.Name)
            and func.value.id == "httpx"
        )
    return False


def _under_the_typed_conversion(node: ast.AST, parents: dict) -> bool:
    """Whether the nearest enclosing scope of node types a build failure.

    That is a lambda handed straight to built_client, the adapters' client
    factory (new_http_client, which reaches a caller only through built_client), or
    tls_context itself.
    """
    scope = parents.get(node)
    while scope is not None:
        if isinstance(scope, ast.Lambda):
            call = parents.get(scope)
            return (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "built_client"
                and scope in call.args
            )
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return scope.name in ("new_http_client", "tls_context")
        scope = parents.get(scope)
    return False


def test_every_client_the_mal_builds_is_built_under_the_typed_conversion():
    # A client factory is passed by reference to built_client, never called
    # directly, and an httpx client or a TLS context is built only inside such a
    # factory.
    found = 0
    stray = []
    for path in sorted(Path(client_per_loop.__file__).parent.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _builds_a_client(node.func):
                found += 1
                if not _under_the_typed_conversion(node, parents):
                    stray.append(f"{path.name}:{node.lineno}")
    assert stray == []
    # The scan sees the adapters' factories, so an empty stray list is not vacuous.
    assert found >= 3
