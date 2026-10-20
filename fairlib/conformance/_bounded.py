# <NOT_REVIEWED>
"""The bound both conformance suites put around every touch of the subject.

A subject under test is untrusted code: a call may never return, and so may
a read of one of its declared attributes (a property that spins, a
synchronous socket). bounded_await bounds what is awaited; off_loop runs a
synchronous touch on its own daemon thread, in a copy of the caller's
context, so a touch that blocks stalls that thread and never the loop, and
the same bound fires.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from typing import Awaitable, Callable, Optional, TypeVar, cast

from fairlib.core.errors import FairlibError

_T = TypeVar("_T")


class CallDeadlineError(FairlibError):
    """A call of the subject ran past the case's timeout_seconds and returned late."""


async def bounded_await(awaitable: Awaitable[_T], timeout_seconds: float) -> _T:
    """Await a call of the subject under test within timeout_seconds (0 = unbounded).

    A body that swallows its cancellation and returns late is still over
    the deadline: the elapsed time is checked on return as well. Both
    conformance suites bound their calls through here.
    """
    if timeout_seconds <= 0:
        return await awaitable
    started = time.perf_counter()
    result = await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    elapsed = time.perf_counter() - started
    if elapsed > timeout_seconds:
        raise CallDeadlineError(
            f"the call returned after {elapsed:.3f}s, "
            f"over timeout_seconds={timeout_seconds}"
        )
    return result


def close_stray(value: object) -> None:
    """Close a coroutine nobody will await; other values need no teardown.

    An unstarted async generator is collected quietly, so only a coroutine
    needs the explicit close.
    """
    if asyncio.iscoroutine(value):
        value.close()


async def off_loop(
    read: Callable[[], _T], bound: Callable[[Awaitable[_T]], Awaitable[_T]]
) -> _T:
    """One synchronous touch of the subject, off the loop thread, under bound.

    The whole closure runs on its own daemon thread, the attribute lookup
    included, in a copy of the caller's context (so a security manager bound
    where the suite runs is bound there too). A member that blocks when it
    is read stalls that thread, never the loop; the bound fires, and because
    the thread is a daemon outside any executor, neither loop shutdown nor
    interpreter exit waits on an abandoned touch.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[_T] = loop.create_future()
    context = contextvars.copy_context()

    def _worker() -> None:
        error: Optional[BaseException] = None
        result: object = None
        try:
            result = context.run(read)
        except BaseException as exc:
            error = exc

        def _deliver() -> None:
            if future.cancelled():
                # The bound already fired; a result delivered too late is
                # closed so it does not warn at collection.
                close_stray(result)
            elif error is not None:
                future.set_exception(error)
            else:
                # The closure's real return type is pinned by the caller's
                # own annotation on read.
                future.set_result(cast(_T, result))

        try:
            loop.call_soon_threadsafe(_deliver)
        except RuntimeError:
            # The loop is already closed; a touch that outlived the report
            # has nobody left to deliver to.
            close_stray(result)

    threading.Thread(
        target=_worker, name="fairlib-conformance-touch", daemon=True
    ).start()
    try:
        return await bound(future)
    except BaseException:
        # The deadline can fire in the same loop iteration that delivered
        # the result, in which case the future holds a value nobody will
        # read; it is closed here so it cannot leak.
        if future.done() and not future.cancelled() and future.exception() is None:
            close_stray(future.result())
        raise
