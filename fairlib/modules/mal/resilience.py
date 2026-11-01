# <NOT_REVIEWED>
"""Wall-clock and availability guard for MAL adapter calls.

Sync adapter paths rely on their transport's own deadline (SDK timeout
kwargs, httpx timeouts, transformers max_time) because a wrapper thread
cannot cancel a running call; an adapter whose sync entries run its async
path to the end on an event loop of their own (run_sync) gets
the async deadline and breaker on them too. Resilience validates the
timeout, applies an asyncio.wait_for deadline to ainvoke and a per-chunk
deadline to astream, and owns an optional per-provider circuit breaker
that fails fast while a provider is unhealthy.
"""

from __future__ import annotations

import asyncio
import math
import time
from contextlib import aclosing
from typing import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Optional,
    TypeVar,
    Union,
)

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.events import BreakerStateChangeEvent, FairlibEvent
from fairlib.core.limits import type_name
from fairlib.core.log import get_logger
from fairlib.modules.mal.circuit_breaker import (
    CircuitBreakerRegistry,
    counts_against_breaker,
    maybe_record_breaker_failure,
)

T = TypeVar("T")

logger = get_logger(__name__)


def log_breaker_change(event: FairlibEvent) -> None:
    """The delivery of a guard whose adapter has no bus: its changes go to the log."""
    logger.info("%s", event)


def retyped(failure: DegradedResponse, kind: DegradedResponse.Kind) -> DegradedResponse:
    """The classified failure under the kind a provider's own wording states.

    A provider may send a bad key or an overlong prompt as a plain 400, whose status
    says less than its text; the provider's adapter knows that wording. The message
    is the classified one, followed by the kind the wording states.
    """
    return DegradedResponse.for_kind(
        kind,
        f"{failure} (read as {kind.value})",
        provider=failure.provider,
        raw_output=failure.raw_output,
        retry_after=failure.retry_after,
        status_code=failure.status_code,
    )


class Resilience:
    """Per-adapter wall-clock and availability guard for async provider calls.

    Each adapter constructs one instance with its provider name, timeout and
    a delivery: its own bound buses (AbstractChatModel._emit_event), or
    log_breaker_change when it has no bus. The instance owns timeout validation,
    the async deadlines, and its own circuit breaker registry, built from the
    breaker settings, whose state changes it publishes through emit for the
    adapter's life. emit is required, so no breaker's changes go unstated.
    """

    def __init__(
        self,
        provider: str,
        timeout: Optional[float] = None,
        *,
        emit: Callable[[FairlibEvent], None],
    ) -> None:
        """
        Raises:
            ConfigurationError: When emit is not callable, or timeout is not
                a positive number of seconds or None.
        """
        if not callable(emit):
            raise ConfigurationError(
                "Resilience requires emit, the callable that delivers its "
                f"breaker state changes; got {type_name(emit)}."
            )
        self.provider = provider
        self.timeout = self.normalize_timeout(timeout)
        # The breaker settings are read when the guard is built.
        from fairlib.core.config import settings

        self._breaker_registry = CircuitBreakerRegistry.from_settings(settings.breaker)

        def _listener(provider: str, old_state, new_state, failure_count: int) -> None:
            emit(
                BreakerStateChangeEvent(
                    provider=provider,
                    old_state=old_state.value,
                    new_state=new_state.value,
                    failure_count=failure_count,
                )
            )

        self._breaker_registry.add_state_change_listener(_listener)

    @staticmethod
    def normalize_timeout(value: Union[int, float, str, None]) -> Optional[float]:
        """Normalize a caller-supplied timeout to float seconds, or None."""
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

    def _timeout_or_classify(
        self,
        exc: TimeoutError,
        *,
        deadline: float,
        elapsed: float,
        operation: str,
    ) -> DegradedResponse:
        if elapsed >= deadline * 0.9:
            return DegradedResponse.for_kind(
                DegradedResponse.Kind.TIMEOUT,
                f"{self.provider} {operation} exceeded {deadline}s wall-clock deadline",
                provider=self.provider,
            )
        return DegradedResponse.classify(exc, provider=self.provider)

    async def invoke_async(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        operation: str = "ainvoke",
    ) -> T:
        """Await fn() under an asyncio.wait_for wall-clock deadline."""

        async def _guarded() -> T:
            return await self._breaker_registry.acall(self.provider, fn)

        deadline = self.timeout
        if deadline is None:
            return await _guarded()
        start = time.monotonic()
        try:
            return await asyncio.wait_for(_guarded(), timeout=deadline)
        except TimeoutError as exc:
            elapsed = time.monotonic() - start
            dr = self._timeout_or_classify(
                exc,
                deadline=deadline,
                elapsed=elapsed,
                operation=operation,
            )
            if self._breaker_enabled() and counts_against_breaker(dr):
                breaker = self._breaker_registry.get(self.provider)
                maybe_record_breaker_failure(breaker, self.provider, dr)
            raise dr from exc

    async def stream_async(
        self,
        fn: Callable[[], AsyncGenerator[T, None]],
        *,
        operation: str = "astream",
    ) -> AsyncGenerator[T, None]:
        """Yield chunks from fn() with a per-chunk liveness deadline.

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
                        deadline = self.timeout
                        if deadline is None:
                            try:
                                chunk = await iterator.__anext__()
                            except StopAsyncIteration:
                                if breaker is not None:
                                    breaker.record_success(self.provider)
                                return
                        else:
                            start = time.monotonic()
                            try:
                                chunk = await asyncio.wait_for(
                                    iterator.__anext__(), timeout=deadline
                                )
                            except StopAsyncIteration:
                                if breaker is not None:
                                    breaker.record_success(self.provider)
                                return
                            except TimeoutError as exc:
                                dr = self._timeout_or_classify(
                                    exc,
                                    deadline=deadline,
                                    elapsed=time.monotonic() - start,
                                    operation=operation,
                                )
                                raise dr from exc
                    except DegradedResponse as exc:
                        if breaker is not None:
                            maybe_record_breaker_failure(breaker, self.provider, exc)
                        raise
                    yield chunk
        finally:
            if breaker is not None:
                breaker.release_abandoned_probe()
