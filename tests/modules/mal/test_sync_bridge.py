# <NOT_REVIEWED>
"""The HTTP helpers of the MAL's sync bridge: the shared TLS context and the clients."""

import ast
import asyncio
import ssl
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text
from fairlib.modules.mal import _sync_bridge
from fairlib.modules.mal._sync_bridge import (
    LoopBoundClient,
    call_client,
)


def test_the_tls_context_is_built_once_and_shared_by_every_caller(monkeypatch):
    builds = []
    real_build = httpx.create_ssl_context

    def counting_build(*args, **kwargs):
        builds.append(threading.current_thread().name)
        # Widen the window in which concurrent first callers could each build one.
        time.sleep(0.05)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(httpx, "create_ssl_context", counting_build)
    monkeypatch.setattr(_sync_bridge, "_tls_context", None)
    seen = []
    callers = [
        threading.Thread(target=lambda: seen.append(_sync_bridge.tls_context()))
        for _ in range(8)
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(5.0)
    seen.append(_sync_bridge.tls_context())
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


def _binding_with(factory: Any) -> tuple:
    """A LoopBoundClient over one real client, bound to a loop that has ended."""
    current = httpx.AsyncClient()
    slot = {"client": current, "stores": 0}

    def store(client: Any) -> None:
        slot["stores"] += 1
        slot["client"] = client

    binding = LoopBoundClient(lambda: slot["client"], store, factory)

    async def lookup() -> Any:
        async with binding.lease() as client:
            return client

    assert asyncio.run(lookup()) is current
    return binding, slot, current, lookup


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
    binding, slot, current, lookup = _binding_with(_failing_factory(error))
    with pytest.raises(ConfigurationError) as raised:
        asyncio.run(lookup())
    assert raised.value.__cause__ is error
    assert type(error).__name__ in str(raised.value)
    assert exception_text(error) in str(raised.value)
    # The current client stays stored and open.
    assert slot["client"] is current and slot["stores"] == 0
    assert not current.is_closed
    asyncio.run(current.aclose())


def test_a_client_factory_failure_reports_bounded_text():
    error = _NoClient("x" * 100_000)
    binding, slot, current, lookup = _binding_with(_failing_factory(error))
    with pytest.raises(ConfigurationError) as raised:
        asyncio.run(lookup())
    assert len(str(raised.value)) < 20_000
    asyncio.run(current.aclose())


@pytest.mark.parametrize(
    "error",
    [ConfigurationError("unset endpoint"), asyncio.CancelledError()],
    ids=["fairlib-error", "cancelled"],
)
def test_a_typed_or_base_exception_from_the_factory_passes_through(error):
    binding, slot, current, lookup = _binding_with(_failing_factory(error))

    async def caught() -> BaseException:
        try:
            await lookup()
        except BaseException as exc:  # noqa: BLE001 - the row reads what escaped
            return exc
        raise AssertionError("the lease did not raise")

    assert asyncio.run(caught()) is error
    assert slot["client"] is current and slot["stores"] == 0
    asyncio.run(current.aclose())


def test_a_per_call_client_factory_failure_is_a_configuration_error():
    error = ssl.SSLError(1, "no certificate or crl found")
    installed = httpx.AsyncClient()

    async def call() -> None:
        async with call_client(installed, _failing_factory(error)):
            raise AssertionError("the per-call client was built")

    with pytest.raises(ConfigurationError) as raised:
        asyncio.run(call())
    assert raised.value.__cause__ is error
    assert "SSLError" in str(raised.value)
    assert not installed.is_closed
    asyncio.run(installed.aclose())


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
    factories (_new_client, which reach a caller only through built_client,
    call_client or LoopBoundClient), or tls_context itself.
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
            return scope.name in ("_new_client", "tls_context")
        scope = parents.get(scope)
    return False


def test_every_client_the_mal_builds_is_built_under_the_typed_conversion():
    # A client factory is passed by reference (built_client, call_client,
    # LoopBoundClient), never called directly, and an httpx client or a TLS
    # context is built only inside such a factory.
    found = 0
    stray = []
    for path in sorted(Path(_sync_bridge.__file__).parent.rglob("*.py")):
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
    assert found >= 4
