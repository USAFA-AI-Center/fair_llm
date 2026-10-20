# <NOT_REVIEWED>
"""Per-provider three-state circuit breaker for async MAL calls.

Guards ainvoke/astream paths only (via Resilience). HuggingFace local
inference and the load balancer retry loop do not use this module.
Each Resilience instance owns its own registry so adapters do not share
breaker state unless they share a Resilience instance.
"""

from __future__ import annotations

import threading
import time
import weakref
from dataclasses import dataclass, field
from enum import Enum
from typing import Awaitable, Callable, Dict, List, Optional, TypeVar

from fairlib.core.errors import DegradedResponse
from fairlib.core.limits import exact_isinstance
from fairlib.core.log import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

# Provider-health kinds that increment the rolling failure window.
_HEALTH_KINDS = frozenset(
    {
        DegradedResponse.Kind.CONNECTION,
        DegradedResponse.Kind.TIMEOUT,
        DegradedResponse.Kind.SERVER_ERROR,
        DegradedResponse.Kind.RATE_LIMIT,
    }
)

_all_registries: weakref.WeakSet[CircuitBreakerRegistry] = weakref.WeakSet()


def counts_against_breaker(exc: BaseException) -> bool:
    """Return True when exc is a provider-health failure worth counting."""
    if not exact_isinstance(exc, DegradedResponse):
        return False
    return exc.kind in _HEALTH_KINDS


def breaker_already_counted(exc: BaseException) -> bool:
    """Return True when this exception instance was already counted."""
    return getattr(exc, "_breaker_counted", False)


def mark_breaker_counted(exc: BaseException) -> None:
    """Stamp an exception so outer layers do not double-count it."""
    setattr(exc, "_breaker_counted", True)


def maybe_record_breaker_failure(
    breaker: "CircuitBreaker",
    provider: str,
    exc: BaseException,
) -> None:
    """Record a provider-health failure once per exception instance."""
    if counts_against_breaker(exc) and not breaker_already_counted(exc):
        breaker.record_failure(provider)
        mark_breaker_counted(exc)


class BreakerState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


StateChangeListener = Callable[[str, BreakerState, BreakerState, int], None]


@dataclass
class CircuitBreaker:
    """Rolling-window failure counter with open cooldown and half-open probe."""

    failure_threshold: int = 5
    window_seconds: float = 60.0
    cooldown_seconds: float = 30.0
    state: BreakerState = field(default=BreakerState.CLOSED, init=False, repr=False)
    _failure_times: List[float] = field(default_factory=list, init=False, repr=False)
    _opened_at: Optional[float] = field(default=None, init=False, repr=False)
    _probe_in_flight: bool = field(default=False, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _listeners_ref: List[StateChangeListener] = field(
        default_factory=list, init=False, repr=False
    )

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self._failure_times = [t for t in self._failure_times if t >= cutoff]

    def _transition_state_locked(
        self, provider: str, new_state: BreakerState
    ) -> Optional[tuple]:
        """Update state under lock; return listener args to dispatch after release."""
        if self.state == new_state:
            return None
        old_state = self.state
        self.state = new_state
        if not self._listeners_ref:
            return None
        return (
            list(self._listeners_ref),
            provider,
            old_state,
            new_state,
            len(self._failure_times),
        )

    @staticmethod
    def _dispatch_state_change(notification: Optional[tuple]) -> None:
        if notification is None:
            return
        listeners, provider, old_state, new_state, failure_count = notification
        for callback in listeners:
            try:
                callback(provider, old_state, new_state, failure_count)
            except Exception:
                logger.exception("breaker state-change listener failed")

    def _trip_open_locked(self, provider: str, now: float) -> Optional[tuple]:
        self._opened_at = now
        self._probe_in_flight = False
        return self._transition_state_locked(provider, BreakerState.OPEN)

    def _retry_after(self, now: float) -> float:
        if self._opened_at is None:
            return self.cooldown_seconds
        remaining = self.cooldown_seconds - (now - self._opened_at)
        return max(0.0, remaining)

    def refuses_calls(self) -> bool:
        """Whether before_call would refuse a call now, read without changing state.

        True while the breaker is open inside its cooldown, or half-open
        with its probe already in flight. An open breaker whose cooldown has
        elapsed would admit a probe, so it does not refuse; the state moves
        only when a call actually enters through before_call.
        """
        with self._lock:
            if self.state == BreakerState.OPEN:
                return self._retry_after(time.monotonic()) > 0
            if self.state == BreakerState.HALF_OPEN:
                return self._probe_in_flight
            return False

    def before_call(self, provider: str) -> None:
        notification = None
        with self._lock:
            now = time.monotonic()

            if self.state == BreakerState.OPEN:
                remaining = self._retry_after(now)
                if remaining <= 0:
                    notification = self._transition_state_locked(
                        provider, BreakerState.HALF_OPEN
                    )
                else:
                    raise DegradedResponse.for_kind(
                        DegradedResponse.Kind.CIRCUIT_OPEN,
                        f"Circuit breaker open for provider '{provider}'",
                        provider=provider,
                        retry_after=remaining,
                    )

            if self.state == BreakerState.HALF_OPEN:
                if self._probe_in_flight:
                    raise DegradedResponse.for_kind(
                        DegradedResponse.Kind.CIRCUIT_OPEN,
                        f"Circuit breaker half-open probe in flight for '{provider}'",
                        provider=provider,
                        retry_after=self.cooldown_seconds,
                    )
                self._probe_in_flight = True
        self._dispatch_state_change(notification)

    def record_success(self, provider: str) -> None:
        notification = None
        with self._lock:
            self._probe_in_flight = False
            if self.state == BreakerState.HALF_OPEN:
                self._opened_at = None
                self._failure_times.clear()
                notification = self._transition_state_locked(
                    provider, BreakerState.CLOSED
                )
        self._dispatch_state_change(notification)

    def record_failure(self, provider: str) -> None:
        notification = None
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            self._failure_times.append(now)
            self._probe_in_flight = False
            if self.state == BreakerState.HALF_OPEN:
                notification = self._trip_open_locked(provider, now)
            elif (
                self.state == BreakerState.CLOSED
                and len(self._failure_times) >= self.failure_threshold
            ):
                notification = self._trip_open_locked(provider, now)
        self._dispatch_state_change(notification)

    def release_abandoned_probe(self) -> None:
        """Drop a half-open probe slot when a call exits without a definitive outcome."""
        with self._lock:
            if self._probe_in_flight and self.state == BreakerState.HALF_OPEN:
                self._probe_in_flight = False


class CircuitBreakerRegistry:
    """Provider-keyed breaker instances for one Resilience guard."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        window_seconds: float = 60.0,
        cooldown_seconds: float = 30.0,
        enabled: bool = False,
        on_state_change: Optional[StateChangeListener] = None,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._window_seconds = window_seconds
        self._cooldown_seconds = cooldown_seconds
        self.enabled = enabled
        self._state_change_listeners: List[StateChangeListener] = []
        if on_state_change is not None:
            self._state_change_listeners.append(on_state_change)
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()
        _all_registries.add(self)

    @classmethod
    def from_settings(cls, settings) -> "CircuitBreakerRegistry":
        """Build a registry from BreakerSettings (config_schemas)."""
        return cls(
            failure_threshold=settings.failure_threshold,
            window_seconds=settings.window_seconds,
            cooldown_seconds=settings.cooldown_seconds,
            enabled=settings.enabled,
        )

    @classmethod
    def reset_all(cls) -> None:
        """Clear every registry created in this process (test isolation)."""
        for registry in _all_registries:
            registry.reset()

    def reset(self) -> None:
        with self._lock:
            self._breakers.clear()

    def get(self, provider: str) -> CircuitBreaker:
        with self._lock:
            if provider not in self._breakers:
                breaker = CircuitBreaker(
                    failure_threshold=self._failure_threshold,
                    window_seconds=self._window_seconds,
                    cooldown_seconds=self._cooldown_seconds,
                )
                breaker._listeners_ref = self._state_change_listeners
                self._breakers[provider] = breaker
            return self._breakers[provider]

    def state_of(self, provider: str) -> BreakerState:
        return self.get(provider).state

    def refuses(self, provider: str) -> bool:
        """Whether provider's breaker would refuse a call now.

        A read-only query: it creates no breaker for a provider not yet
        seen (which would not refuse) and moves no state.
        """
        with self._lock:
            breaker = self._breakers.get(provider)
        return breaker is not None and breaker.refuses_calls()

    def add_state_change_listener(self, listener: StateChangeListener) -> None:
        """Append a state-change callback; back-fill existing breakers."""
        with self._lock:
            self._state_change_listeners.append(listener)
            for breaker in self._breakers.values():
                breaker._listeners_ref = self._state_change_listeners

    async def acall(self, provider: str, fn: Callable[[], Awaitable[T]]) -> T:
        """Run fn under the provider breaker (async paths only)."""
        if not self.enabled:
            return await fn()

        breaker = self.get(provider)
        breaker.before_call(provider)
        try:
            try:
                result = await fn()
            except DegradedResponse as exc:
                maybe_record_breaker_failure(breaker, provider, exc)
                raise
            breaker.record_success(provider)
            return result
        finally:
            breaker.release_abandoned_probe()


def build_breaker_registry(settings=None) -> CircuitBreakerRegistry:
    """Construct a registry from fleet settings, or defaults when absent."""
    if settings is None:
        try:
            from fairlib.core.config import settings as app_settings

            settings = app_settings.breaker
        except (ImportError, FileNotFoundError, AttributeError):
            settings = None

    if settings is None:
        return CircuitBreakerRegistry()
    return CircuitBreakerRegistry.from_settings(settings)
