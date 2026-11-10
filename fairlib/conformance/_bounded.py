# <NOT_REVIEWED>
# fairlib/conformance/_bounded.py
"""The bound every conformance suite puts around every touch of the subject.

A subject under test is untrusted code: a call may never return, and so may
a read of one of its declared attributes (a property that spins, a
synchronous socket). bounded_await bounds what is awaited; off_loop runs a
synchronous touch on its own daemon thread, in a copy of the caller's
context, so a touch that blocks stalls that thread and never the loop, and
the same bound fires. loop_cooperation is the one measure of whether a call
let the loop run.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import threading
import time
from typing import Any, Awaitable, Callable, Optional, TypeVar, cast

from fairlib.conformance._report import ConformanceFinding, failed, passed
from fairlib.core.errors import FairlibError
from fairlib.core.limits import exact_isinstance, exception_type_name

_T = TypeVar("_T")

# The longest the event loop may go without a turn during a call. A gap over
# it is a body that held the loop.
_LOOP_BUDGET_SECONDS = 0.15
_TICK_SECONDS = 0.005

# Raised by the subject on a touch's own thread, these say nothing about the
# caller: a real Ctrl-C arrives on the main thread. StopIteration also cannot
# be set on a future at all.
_INTERRUPTS = (KeyboardInterrupt, SystemExit, GeneratorExit, StopIteration)


class CallDeadlineError(FairlibError):
    """A call of the subject ran past timeout_seconds, and answered late or would not stop."""


class SubjectInterruptError(FairlibError):
    """The subject raised an interrupt during a touch, on the touch's own thread."""


def read_outcome(body: "asyncio.Future[Any]") -> None:
    """Mark what a body raised as read, so one left behind never warns at collection."""
    if not body.cancelled():
        body.exception()


async def _stop(body: "asyncio.Future[Any]", timeout_seconds: float) -> None:
    """Cancel body and give it timeout_seconds to stop; one still running is cancelled again."""
    body.cancel()
    try:
        await asyncio.wait({body}, timeout=timeout_seconds)
    finally:
        body.cancel()


async def bounded_await(awaitable: Awaitable[_T], timeout_seconds: float) -> _T:
    """Await a call of the subject under test within timeout_seconds (0 = unbounded).

    Past the bound the call is cancelled and gets as long again to stop. One that
    stops is a timeout; one still running gets a second cancel, is left behind, and is
    a CallDeadlineError. A body that swallows its cancellation and answers late is
    still over the deadline, and so is one that blocks past it, so the elapsed time is
    checked on a return and on a raise. Every conformance suite bounds its calls
    through here. A body that swallows every cancel in a loop still blocks asyncio.run
    at shutdown.
    """
    if timeout_seconds <= 0:
        return await awaitable
    started = time.perf_counter()
    body = asyncio.ensure_future(awaitable)
    body.add_done_callback(read_outcome)
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.wait({body})
    except asyncio.TimeoutError:
        await _stop(body, timeout_seconds)
        if not body.done():
            raise CallDeadlineError(
                f"the call's cleanup outlasted timeout_seconds={timeout_seconds}"
            ) from None
        if body.cancelled():
            raise
    except asyncio.CancelledError:
        await _stop(body, timeout_seconds)
        raise
    try:
        result = body.result()
    except asyncio.TimeoutError:
        raise
    except Exception as exc:
        elapsed = time.perf_counter() - started
        if elapsed > timeout_seconds:
            raise CallDeadlineError(
                f"the call raised {exception_type_name(exc)} after {elapsed:.3f}s, "
                f"over timeout_seconds={timeout_seconds}"
            ) from exc
        raise
    elapsed = time.perf_counter() - started
    if elapsed > timeout_seconds:
        raise CallDeadlineError(
            f"the call returned after {elapsed:.3f}s, "
            f"over timeout_seconds={timeout_seconds}"
        )
    return result


async def largest_loop_gap(awaited: Awaitable[object]) -> float:
    """Await a call and return the longest the event loop went without a turn, in seconds.

    A ticker records every gap between its turns; the wall from the start to
    its first turn and from its last turn to the end count too, so a body
    that blocks first or last is measured like one that blocks in between.
    The collector is paused across the window, so a full collection of a
    large heap is not read as the body holding the loop, and comes back on
    after it only if it was on. What the call raises propagates.
    """
    was_collecting = gc.isenabled()
    gc.disable()
    last = time.perf_counter()
    largest = 0.0

    async def ticker() -> None:
        nonlocal last, largest
        while True:
            await asyncio.sleep(_TICK_SECONDS)
            now = time.perf_counter()
            largest = max(largest, now - last)
            last = now

    try:
        task = asyncio.create_task(ticker())
        try:
            await awaited
            return max(largest, time.perf_counter() - last)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    finally:
        if was_collecting:
            gc.enable()


def loop_cooperation(check: str, caller: str, gap: float) -> ConformanceFinding:
    """The verdict on a call's largest_loop_gap: over the budget fails, anything else passes.

    A body that returns inside the budget without yielding passes too, since
    it cannot have stalled the loop beyond the budget. Either way the detail
    names the caller and the gap.
    """
    shown = f"{gap * 1000:.0f} ms"
    if gap > _LOOP_BUDGET_SECONDS:
        return failed(
            check,
            f"{caller} held the event loop for {shown}; hand blocking work to a thread",
        )
    return passed(check, f"the loop's largest gap was {shown}, during {caller}")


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
    interpreter exit waits on an abandoned touch. An interrupt the subject
    raises there comes back as a SubjectInterruptError naming it.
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
            if exact_isinstance(exc, _INTERRUPTS):
                error = SubjectInterruptError(
                    f"the subject raised {exception_type_name(exc)} during a touch"
                )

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
