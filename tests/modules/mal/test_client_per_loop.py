# <NOT_REVIEWED>
"""ClientPerLoop: one client for each running event loop, and a failure to build one typed."""

import asyncio
import gc
import ssl
import threading
import weakref
from typing import Any

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.modules.mal.client_per_loop import ClientPerLoop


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
