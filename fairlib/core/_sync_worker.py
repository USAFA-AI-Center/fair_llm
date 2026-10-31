# <NOT_REVIEWED>
"""Running one coroutine to its end from synchronous code, on a worker thread when needed.

run_sync serves a synchronous entry whether or not an event loop is running on
the calling thread. Worker is the one-shot thread that holds its own loop, for a
caller that must stay on its own thread while the coroutine runs. Private to
fairlib: nothing here reaches the public surface.
"""

import asyncio
import contextvars
import threading
from typing import Any, Callable, Coroutine, Optional, TypeVar

T = TypeVar("T")

# The name of the one-shot thread a worker's call runs on.
WORKER_NAME = "fairlib-run-sync"
# How long an interrupted caller waits for its cancelled call to finish.
_REJOIN_SECONDS = 5.0


class Worker:
    """One coroutine run on a thread of its own, cancellable from the caller.

    The coroutine runs under asyncio.run inside the context the caller
    captured. Its task is registered under a lock, and a cancel request
    that arrives before the task exists is honoured when it starts, so the
    coroutine then never runs at all.
    """

    def __init__(
        self, context: contextvars.Context, coro: Coroutine[Any, Any, Any]
    ) -> None:
        self._context = context
        self._coro = coro
        self._lock = threading.Lock()
        self._cancel_requested = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional["asyncio.Task[Any]"] = None
        self._done = threading.Event()
        self._value: Any = None
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name=WORKER_NAME)

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: Optional[float]) -> bool:
        """Wait for the call to end; whether it ended within timeout."""
        if not self._done.wait(timeout):
            return False
        self._thread.join()
        return True

    def cancel(self) -> None:
        """Cancel the call: its task now, or the task as soon as it starts."""
        with self._lock:
            self._cancel_requested = True
            loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                # The loop already closed, so the call has ended.
                pass

    def outcome(self) -> Any:
        """The coroutine's value, or its exception raised unchanged."""
        if self._error is not None:
            raise self._error
        return self._value

    def _run(self) -> None:
        try:
            self._value = self._context.run(asyncio.run, self._main())
        except BaseException as exc:  # noqa: BLE001 - handed to the caller as is
            self._error = exc
        finally:
            self._done.set()

    async def _main(self) -> Any:
        with self._lock:
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
            cancelled = self._cancel_requested
        if cancelled:
            self._coro.close()
            raise asyncio.CancelledError()
        return await self._coro


def _join(worker: Worker) -> None:
    """Wait for the worker with no bound; the call carries its own deadline."""
    worker.join(None)


def abandon(worker: Worker) -> None:
    """Cancel the worker's call and wait a bounded time for it to finish."""
    worker.cancel()
    worker.join(_REJOIN_SECONDS)


def wait_for(worker: Worker) -> Any:
    """Wait for a started worker's call and return its value or raise its exception.

    An interrupt while it waits abandons the call, then is raised.
    """
    try:
        _join(worker)
    except BaseException:
        abandon(worker)
        raise
    return worker.outcome()


def run_sync(make_coro: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run the coroutine make_coro builds to its end and return its value.

    With no event loop running on the calling thread it runs there under
    asyncio.run. Inside a running loop it runs under asyncio.run on a
    one-shot worker thread while the caller waits; the coroutine is built
    on the caller's thread and runs in a copy of the caller's context. An
    exception of the coroutine reaches the caller unchanged. When the
    caller is interrupted while it waits (KeyboardInterrupt), the call is
    cancelled, which closes its request, and the worker is waited for a
    bounded time before the interrupt is raised. Under asyncio.run the
    first interrupt is the runner's cancel of its main task, which lands
    only when the call ends, since the loop's thread is waiting here; a
    second interrupt raises KeyboardInterrupt and cancels the call.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make_coro())
    context = contextvars.copy_context()
    worker = Worker(context, make_coro())
    worker.start()
    return wait_for(worker)
