# <NOT_REVIEWED>
# fairlib/core/loop_lock.py
"""One asyncio lock per event loop, held by an object that outlives one asyncio.run."""

from __future__ import annotations

import asyncio
import threading
from typing import Dict


class LoopLock:
    """An async lock whose holder serves code run under several event loops.

    An asyncio.Lock binds to the loop it is first contended on and refuses any
    other, so an object kept across asyncio.run calls holds one lock per loop:
    entries on one loop exclude each other, and entries on two loops do not
    meet. A closed loop's lock goes at the next entry, and threads that run
    loops of their own share the map under a thread lock.
    """

    def __init__(self) -> None:
        self._locks: Dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self) -> asyncio.Lock:
        """The lock of the running loop, made on first use."""
        loop = asyncio.get_running_loop()
        with self._guard:
            for closed in [held for held in self._locks if held.is_closed()]:
                del self._locks[closed]
            lock = self._locks.get(loop)
            if lock is None:
                lock = self._locks[loop] = asyncio.Lock()
            return lock

    async def __aenter__(self) -> None:
        await self._lock().acquire()

    async def __aexit__(self, *exc_info: object) -> None:
        self._lock().release()
