# <NOT_REVIEWED>
# tests/core/test_loop_lock.py
"""LoopLock holds one asyncio lock per event loop, so its holder outlives one asyncio.run."""

import asyncio
import threading
import time
from typing import List

from fairlib.core.loop_lock import LoopLock


async def _contended(lock: LoopLock, order: List[str]) -> None:
    async def holder(name: str) -> None:
        async with lock:
            order.append(f"{name}+")
            await asyncio.sleep(0.01)
            order.append(f"{name}-")

    await asyncio.wait_for(asyncio.gather(holder("a"), holder("b")), 5)


def test_one_holder_serializes_contended_entries_on_each_of_several_loops() -> None:
    lock = LoopLock()
    for _ in range(3):
        order: List[str] = []
        asyncio.run(_contended(lock, order))
        assert order == ["a+", "a-", "b+", "b-"]


def test_the_lock_of_a_closed_loop_goes_at_the_next_entry() -> None:
    lock = LoopLock()
    for _ in range(3):
        asyncio.run(_contended(lock, []))
    assert len(lock._locks) == 1


class _ClosedLoop:
    """A closed loop whose first is_closed holds its caller until another thread has asked."""

    def __init__(self) -> None:
        self.asked = threading.Event()
        self.calls = 0

    def is_closed(self) -> bool:
        self.calls += 1
        if self.calls == 1:
            self.asked.set()
            time.sleep(0.3)
        return True


def test_threads_running_loops_of_their_own_share_the_holder() -> None:
    lock = LoopLock()
    closed = _ClosedLoop()
    lock._locks[closed] = asyncio.Lock()  # type: ignore[index]
    raised: List[BaseException] = []

    def enter() -> None:
        async def once() -> None:
            async with lock:
                pass

        try:
            asyncio.run(asyncio.wait_for(once(), 5))
        except BaseException as exc:
            raised.append(exc)

    first = threading.Thread(target=enter)
    first.start()
    assert closed.asked.wait(5)
    second = threading.Thread(target=enter)
    second.start()
    first.join(10)
    second.join(10)
    assert not first.is_alive() and not second.is_alive()
    assert raised == []
    assert closed not in lock._locks
