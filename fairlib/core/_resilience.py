# <NOT_REVIEWED>
"""The deadline, the breaker and the retry rule ChatModel puts around an adapter.

An adapter writes none of it. Resilience validates the timeout, states what one call
has left of its deadline, owns the model's circuit breaker, which fails fast while a
provider is unhealthy, and decides whether a failure is resent. A synchronous
entry that runs the async path to its end on a loop of its own gets all of this too.
"""

from __future__ import annotations

import asyncio
import math
import time
from contextlib import aclosing
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Optional,
    TypeVar,
)

from fairlib.core._circuit_breaker import (
    BreakerState,
    CircuitBreakerRegistry,
    counts_against_breaker,
    maybe_record_breaker_failure,
)
from fairlib.core.config import settings
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.events import BreakerStateChangeEvent, FairlibEvent
from fairlib.core.limits import (
    clamp_retry_after_seconds,
    limit_float,
    optional_float,
    type_name,
)

T = TypeVar("T")


class GuardedCall:
    """What one model call has left of its deadline, and the resends it has made.

    The deadline is a moment. A whole call's is fixed when the call starts, so every
    attempt and every wait spends from it. A stream's moves a full timeout on at each
    wait for a chunk, so it bounds each chunk and each attempt. A deadline that has
    expired leaves no time for any wait, which is what makes its expiry final.
    """

    def __init__(self, seconds: Optional[float], *, per_wait: bool) -> None:
        self.seconds = seconds
        self.started = time.monotonic()
        self.resends = 0
        self._per_wait = per_wait
        self._ends = None if seconds is None else self.started + seconds

    def begin_wait(self) -> None:
        """Note that a wait starts; a stream's deadline moves on to a full timeout."""
        if self._per_wait and self.seconds is not None:
            self._ends = time.monotonic() + self.seconds

    def left(self) -> Optional[float]:
        """The seconds left, below zero once expired; None with no deadline."""
        return None if self._ends is None else self._ends - time.monotonic()


def checked_guard(timeout: Any, max_retries: object) -> Optional[float]:
    """Return the deadline in seconds, or refuse a bad timeout or max_retries.

    Raises:
        ConfigurationError: When timeout is not a positive finite number of seconds
            or None, or max_retries is not a non-negative int.
    """
    if type(max_retries) is not int or max_retries < 0:
        raise ConfigurationError(
            "max_retries must be a non-negative int, "
            f"got a value of type {type_name(max_retries)}"
        )
    if timeout is None:
        return None
    try:
        seconds = float(timeout)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigurationError(
            "timeout must be a positive finite number of seconds or None, "
            f"got a value of type {type_name(timeout)}"
        ) from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ConfigurationError(
            "timeout must be a positive finite number of seconds or None, "
            f"got {seconds!r}"
        )
    return seconds


class Resilience:
    """The wall-clock, availability and resend guard of one model's calls.

    Each ChatModel builds one from its provider tag, the timeout and max_retries that
    checked_guard passed, and an emit callable that delivers breaker events to the model's
    bound buses. The instance owns the async deadlines, the retry rule, and its own circuit
    breaker registry, built from the breaker settings. emit is required, so no breaker's
    changes go unstated.
    """

    def __init__(
        self,
        provider: str,
        timeout: Optional[float] = None,
        *,
        emit: Callable[[FairlibEvent], None],
        max_retries: int = 0,
    ) -> None:
        """
        Raises:
            ConfigurationError: When emit is not callable.
        """
        if not callable(emit):
            raise ConfigurationError(
                "Resilience requires emit, the callable that delivers its "
                f"breaker state changes; got {type_name(emit)}."
            )
        self.timeout = timeout
        self.provider = provider
        self.max_retries = max_retries
        # The breaker and backoff settings are read when the guard is built.
        self._backoff_seconds = settings.llm.retry_backoff_seconds
        self._breaker_registry = CircuitBreakerRegistry.from_settings(settings.breaker)

        def _listener(
            changed_provider: str,
            old_state: BreakerState,
            new_state: BreakerState,
            failure_count: int,
        ) -> None:
            emit(
                BreakerStateChangeEvent(
                    provider=changed_provider,
                    old_state=old_state.value,
                    new_state=new_state.value,
                    failure_count=failure_count,
                )
            )

        self._breaker_registry.add_state_change_listener(_listener)

    def _breaker_enabled(self) -> bool:
        return self._breaker_registry.enabled

    def circuit_open(self) -> bool:
        """Whether this provider's circuit breaker would refuse a call now.

        Read without side effects: no breaker is created, no state moves,
        and no half-open probe slot is taken. False when the breaker is
        disabled.
        """
        if not self._breaker_enabled():
            return False
        return self._breaker_registry.refuses(self.provider)

    def call(self, *, per_wait: bool) -> GuardedCall:
        """Start one call's clock: per_wait for a stream's, else the whole call's."""
        return GuardedCall(self.timeout, per_wait=per_wait)

    def resend_wait(
        self, failure: DegradedResponse, call: GuardedCall
    ) -> Optional[float]:
        """The seconds to wait before resending failure's call, or None when it is not.

        A wait returned counts one resend on call. It is resent when it is retryable,
        carries no usage, has attempts remaining, and its wait fits the time left. The
        wait is its retry_after when that is a finite number, no longer than
        limits.mal.max_retry_after_seconds when that is set, else the backoff, doubling
        per attempt.
        """
        if (
            not failure.retryable
            or failure.usage is not None
            or call.resends >= self.max_retries
        ):
            return None
        stated = optional_float(failure.retry_after)
        wait = (
            self._backoff_seconds * 2**call.resends
            if stated is None
            else clamp_retry_after_seconds(
                max(0.0, stated),
                limit_float("limits", "mal", "max_retry_after_seconds"),
            )
        )
        left = call.left()
        if left is not None and wait >= left:
            return None
        call.resends += 1
        return wait

    async def invoke_async(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        call: GuardedCall,
        operation: str = "ainvoke",
        counted: bool = True,
    ) -> T:
        """Await fn() under what call has left of its deadline.

        Under the breaker too unless counted is False, when fn neither takes a probe
        nor moves a state: a call with nothing to prove says nothing of the provider.
        """

        async def _guarded() -> T:
            if not counted:
                return await fn()
            return await self._breaker_registry.acall(self.provider, fn)

        call.begin_wait()
        limit = call.left()
        if limit is None:
            return await _guarded()
        try:
            return await asyncio.wait_for(_guarded(), timeout=limit)
        except TimeoutError as exc:
            dr = DegradedResponse.for_kind(
                DegradedResponse.Kind.TIMEOUT,
                f"{self.provider} {operation} exceeded {call.seconds}s "
                "wall-clock deadline",
                provider=self.provider,
            )
            if counted and self._breaker_enabled() and counts_against_breaker(dr):
                breaker = self._breaker_registry.get(self.provider)
                maybe_record_breaker_failure(breaker, self.provider, dr)
            raise dr from exc

    async def _next_chunk(
        self, iterator: AsyncGenerator[T, None], call: GuardedCall, operation: str
    ) -> T:
        """The iterator's next chunk, under what call has left of its deadline."""
        call.begin_wait()
        limit = call.left()
        if limit is None:
            return await iterator.__anext__()
        try:
            return await asyncio.wait_for(iterator.__anext__(), timeout=limit)
        except TimeoutError as exc:
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.TIMEOUT,
                f"{self.provider} {operation} exceeded {call.seconds}s "
                "wall-clock deadline",
                provider=self.provider,
            ) from exc

    async def stream_async(
        self,
        fn: Callable[[], AsyncGenerator[T, None]],
        *,
        call: GuardedCall,
        operation: str = "astream",
    ) -> AsyncGenerator[T, None]:
        """Yield fn()'s chunks under the breaker and what call has left of its deadline.

        fn's generator is closed on every path, so a caller that stops reading
        ends the provider's stream.
        """
        breaker = None
        if self._breaker_enabled():
            breaker = self._breaker_registry.get(self.provider)
            breaker.before_call(self.provider)

        try:
            async with aclosing(fn()) as iterator:
                while True:
                    try:
                        chunk = await self._next_chunk(iterator, call, operation)
                    except StopAsyncIteration:
                        if breaker is not None:
                            breaker.record_success(self.provider)
                        return
                    except DegradedResponse as exc:
                        if breaker is not None:
                            maybe_record_breaker_failure(breaker, self.provider, exc)
                        raise
                    yield chunk
        finally:
            if breaker is not None:
                breaker.release_abandoned_probe()
