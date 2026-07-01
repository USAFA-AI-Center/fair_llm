"""Wall-clock resilience for MAL adapter calls.

Sync adapter paths are bounded by their transport's native deadline
(OpenAI/Anthropic SDK timeout= kwarg, httpx/requests timeouts,
transformers max_time), because a thread-side wrapper cannot cancel a
running call. The Resilience class supplies timeout validation,
asyncio.wait_for belt-and-suspenders on ainvoke/astream (with per-chunk
liveness deadlines for streams). Streams are exempt from whole-completion
post-processing by design: chunks are delivered as they arrive.

Degenerate-output recovery lives in planner parse-failure fallback (see
fairlib.modules.planning.parse_helpers) and is opt-in via the sanitizer
settings block.

The optional circuit breaker (OpenAI, Anthropic, Ollama adapters) fails
fast while a provider is unhealthy. HuggingFace and the load balancer do
not construct Resilience with breaker coverage for their sync-heavy paths.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import AsyncIterator, Awaitable, Callable, Optional, Union

from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.events import BreakerStateChangeEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.message import Message
from fairlib.modules.mal.circuit_breaker import (
    CircuitBreakerRegistry,
    build_breaker_registry,
    counts_against_breaker,
    maybe_record_breaker_failure,
)


class Resilience:
    """Per-adapter wall-clock and availability guard for async provider calls.

    Each adapter constructs one instance with its provider name and the
    caller-supplied timeout; the instance owns validation, the async
    deadline mechanics, and a dedicated circuit breaker registry.
    """

    def __init__(
        self,
        provider: str,
        timeout: Optional[float] = None,
        breaker: Optional[CircuitBreakerRegistry] = None,
    ) -> None:
        self.provider = provider
        self.timeout = self.normalize_timeout(timeout)
        self._breaker_registry = breaker if breaker is not None else build_breaker_registry()
        self._bound_buses: list[AbstractEventBus] = []

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Emit BreakerStateChangeEvent on the bus when breaker state changes."""
        if any(b is bus for b in self._bound_buses):
            return
        self._bound_buses.append(bus)

        def _listener(provider: str, old_state, new_state, failure_count: int) -> None:
            bus.emit(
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

    def _timeout_or_classify(
        self,
        exc: TimeoutError,
        *,
        elapsed: float,
        operation: str,
    ) -> DegradedResponse:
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
        """Await fn() under an asyncio.wait_for wall-clock deadline."""
        async def _guarded() -> Message:
            return await self._breaker_registry.acall(self.provider, fn)

        if self.timeout is None:
            return await _guarded()
        start = time.monotonic()
        try:
            return await asyncio.wait_for(_guarded(), timeout=self.timeout)
        except TimeoutError as exc:
            elapsed = time.monotonic() - start
            dr = self._timeout_or_classify(
                exc,
                elapsed=elapsed,
                operation=operation,
            )
            if self._breaker_enabled() and counts_against_breaker(dr):
                breaker = self._breaker_registry.get(self.provider)
                maybe_record_breaker_failure(breaker, self.provider, dr)
            raise dr from exc

    async def stream_async(
        self,
        fn: Callable[[], AsyncIterator[Message]],
        *,
        operation: str = "astream",
    ) -> AsyncIterator[Message]:
        """Yield chunks from fn() with a per-chunk liveness deadline."""
        breaker = None
        if self._breaker_enabled():
            breaker = self._breaker_registry.get(self.provider)
            breaker.before_call(self.provider)

        try:
            iterator = fn().__aiter__()
            while True:
                try:
                    if self.timeout is None:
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
                                iterator.__anext__(), timeout=self.timeout
                            )
                        except StopAsyncIteration:
                            if breaker is not None:
                                breaker.record_success(self.provider)
                            return
                        except TimeoutError as exc:
                            dr = self._timeout_or_classify(
                                exc,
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
