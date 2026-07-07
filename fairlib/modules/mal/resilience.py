"""Wall-clock resilience for MAL adapter calls.

Sync adapter paths are bounded by their transport's native deadline
(OpenAI/Anthropic SDK timeout= kwarg, httpx/requests timeouts,
transformers max_time), because a thread-side wrapper cannot cancel a
running call. The Resilience class supplies the pieces that sit above
the transport: timeout validation and asyncio.wait_for
belt-and-suspenders on the async paths, with per-chunk liveness
deadlines for streams.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import AsyncIterator, Awaitable, Callable, Optional, Union

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.message import Message


class Resilience:
    """Per-adapter wall-clock guard for external provider calls.

    Each adapter constructs one instance with its provider name and the
    caller-supplied timeout; the instance owns validation and the async
    deadline mechanics, so adapter call sites need no per-call
    provider/timeout plumbing:

        self._resilience = Resilience(provider="openai", timeout=timeout)
        ...
        return await self._resilience.invoke_async(_call)

    Timeouts are off by default (timeout=None). Pass a positive number
    of seconds to opt in.
    """

    def __init__(self, provider: str, timeout: Optional[float] = None) -> None:
        self.provider = provider
        self.timeout = self.normalize_timeout(timeout)

    @staticmethod
    def normalize_timeout(value: Union[int, float, str, None]) -> Optional[float]:
        """Normalize a caller-supplied timeout to float seconds, or None.

        None (the default) means no wall-clock bound. Numeric strings
        are accepted so config-supplied values like "120" behave the
        same through every adapter. Zero, negative, NaN, and
        non-numeric values are rejected with a typed error instead of
        silently disabling (or zeroing) the bound at call time.
        """
        if value is None:
            return None
        try:
            seconds = float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"timeout must be a positive number of seconds or None, got {value!r}"
            ) from exc
        if math.isnan(seconds) or seconds <= 0:
            raise ConfigurationError(
                f"timeout must be a positive number of seconds or None, got {value!r}"
            )
        return seconds

    def _timeout_or_classify(
        self,
        exc: TimeoutError,
        *,
        elapsed: float,
        operation: str,
    ) -> DegradedResponse:
        """Build the typed signal for a TimeoutError caught under wait_for.

        On Python 3.11+ asyncio.TimeoutError IS the builtin
        TimeoutError, so a TimeoutError raised by the wrapped call
        itself is indistinguishable by type from the deadline firing.
        Elapsed time tells them apart: if the budget was plausibly
        consumed, report the wall-clock deadline; otherwise classify
        the call's own error on its own terms so a 2s upstream failure
        is not blamed on a 120s deadline.
        """
        if elapsed >= self.timeout * 0.9:
            return DegradedResponse.for_kind(
                DegradedResponse.Kind.TIMEOUT,
                f"{self.provider} {operation} exceeded {self.timeout}s wall-clock deadline",
                provider=self.provider,
            )
        return DegradedResponse.classify(exc, provider=self.provider)

    async def invoke_async(
        self,
        fn: Callable[[], Awaitable[Message]],
        *,
        operation: str = "ainvoke",
    ) -> Message:
        """Await fn() under an asyncio.wait_for wall-clock deadline.

        The transport underneath usually carries its own native
        timeout; this wrapper is the belt-and-suspenders bound for
        async paths. A deadline hit raises DegradedResponse(TIMEOUT);
        with timeout=None the call runs unbounded.
        """
        if self.timeout is None:
            return await fn()
        start = time.monotonic()
        try:
            return await asyncio.wait_for(fn(), timeout=self.timeout)
        except TimeoutError as exc:
            raise self._timeout_or_classify(
                exc,
                elapsed=time.monotonic() - start,
                operation=operation,
            ) from exc

    async def stream_async(
        self,
        fn: Callable[[], AsyncIterator[Message]],
        *,
        operation: str = "astream",
    ) -> AsyncIterator[Message]:
        """Yield chunks from fn() with a per-chunk liveness deadline.

        Each wait for the next chunk is bounded by the timeout; chunks
        are yielded as they arrive. There is deliberately no aggregate
        cap: a healthy generation that keeps producing may run longer
        than one timeout period, and chunks already yielded are never
        discarded. A stall between chunks raises
        DegradedResponse(TIMEOUT); with timeout=None the stream runs
        unbounded.
        """
        iterator = fn().__aiter__()
        while True:
            if self.timeout is None:
                try:
                    chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    return
            else:
                start = time.monotonic()
                try:
                    chunk = await asyncio.wait_for(iterator.__anext__(), timeout=self.timeout)
                except StopAsyncIteration:
                    return
                except TimeoutError as exc:
                    raise self._timeout_or_classify(
                        exc,
                        elapsed=time.monotonic() - start,
                        operation=operation,
                    ) from exc
            yield chunk
