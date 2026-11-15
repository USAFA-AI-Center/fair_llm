# <REVIEWED_APPROVED>
# fairlib/core/event_bus.py
"""AgentEventBus: synchronous, exact-type dispatch, one bus per agent instance."""

import itertools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Generator, List, Optional, Tuple, TypeVar

from fairlib.core.errors import EventBusError
from fairlib.core.events import FairlibEvent, SubscriptionHandle
from fairlib.core.limits import checked, limit
from fairlib.core.log import get_logger

E = TypeVar("E", bound=FairlibEvent)

_logger = get_logger(__name__)


class AgentEventBus:
    """Per-agent typed event bus: the framework emits, consumers subscribe.

    Dispatch is synchronous in registration order, on the emitting thread. A
    subscriber that raises is logged at warning level, so a misbehaving
    consumer cannot break the framework loop and the later subscribers still
    run. Each handle subscribe returns is opaque to the caller.
    """

    def __init__(self) -> None:
        # One entry per subscription, in registration order. An event type of
        # None means every event. subscribe pairs each type with its callback
        # through its signature; the list cannot express that pairing, so a
        # stored callback accepts any event.
        self._subscriptions: List[
            Tuple[SubscriptionHandle, Optional[type], Callable[[Any], None]]
        ] = []
        self._handle_counter = itertools.count(1)

    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> SubscriptionHandle:
        """Register a callback to receive events of exactly event_type.

        Dispatch is by exact type, and every event subclasses FairlibEvent
        directly, so this misses nothing. FairlibEvent itself is refused, since
        no event has that exact type. A consumer of several event types
        subscribes to each, and a consumer of them all calls subscribe_all.

        Callbacks run synchronously on the framework's thread inside the
        agent loop. A callback that blocks (network I/O, a sleep, heavy CPU)
        stalls the loop and every other coroutine on it for that duration, so
        keep callbacks fast and offload blocking work to an executor or a
        separate task.

        Returns:
            An opaque SubscriptionHandle the caller can pass to unsubscribe.
            The handle's internal representation is not part of the public
            contract.

        Raises:
            EventBusError: When event_type is not a FairlibEvent subclass, or
                is FairlibEvent itself.
        """
        if not (isinstance(event_type, type) and issubclass(event_type, FairlibEvent)):
            raise EventBusError(
                f"event_type must be a FairlibEvent subclass; got {event_type!r}."
            )
        if event_type is FairlibEvent:
            raise EventBusError(
                "No event has the exact type FairlibEvent, so this subscription "
                "would receive nothing. Call subscribe_all for every event, or "
                "subscribe to each event type."
            )
        return self._add(event_type, callback, event_type.__name__)

    def subscribe_all(
        self, callback: Callable[[FairlibEvent], None]
    ) -> SubscriptionHandle:
        """Register a callback to receive every event, for a trace or a logger.

        Delivery matches subscribe: the same registration order across both
        kinds of subscription, the same isolation of an exception, and a handle
        unsubscribe takes. A subscribe for the same event delivers separately,
        so each subscription runs once per event.

        Returns:
            An opaque SubscriptionHandle the caller can pass to unsubscribe.
        """
        return self._add(None, callback, "every event")

    def _add(
        self, event_type: Optional[type], callback: Callable[[Any], None], label: str
    ) -> SubscriptionHandle:
        handle = SubscriptionHandle(next(self._handle_counter))
        self._subscriptions.append((handle, event_type, callback))
        # A subscriber count this high usually means a caller registers on
        # every request without unsubscribing. Warn once, on the crossing;
        # subscription is never capped. Off when the threshold is 0.
        threshold = limit("limits", "events", "subscriber_warn_threshold")
        if threshold and threshold == sum(
            1 for _, kind, _ in self._subscriptions if kind is event_type
        ):
            _logger.warning(
                "event-bus has %d subscribers for %s; this usually means a "
                "caller is not unsubscribing. Call unsubscribe() in a finally "
                "block.",
                threshold,
                label,
            )
        return handle

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        """Remove the subscription identified by handle.

        Idempotent: calling twice with the same handle, or with a handle that
        was never registered, is a no-op. Cleanup code in finally blocks does
        not need extra guards.
        """
        for i, (h, _, _) in enumerate(self._subscriptions):
            if h == handle:
                del self._subscriptions[i]
                return

    def emit(self, event: FairlibEvent) -> None:
        """Dispatch event to every subscriber of its exact type and of every event.

        Synchronous; returns after every subscriber has run (or raised and been
        caught). Subscribers run in registration order on the calling thread,
        so a slow subscriber blocks both the framework loop and every later
        subscriber for this event. An event with no subscribers is silent.

        Raises:
            EventBusError: When event is not a FairlibEvent.
        """
        if not isinstance(event, FairlibEvent):
            raise EventBusError(
                f"emit() requires a FairlibEvent instance; got {type(event).__name__}."
            )

        # Iterate over a snapshot so a subscriber that (un)subscribes during
        # dispatch cannot mutate the list in flight.
        for _handle, event_type, callback in list(self._subscriptions):
            if event_type is not None and event_type is not type(event):
                continue
            try:
                callback(event)
            except Exception:
                _logger.warning(
                    "event-bus subscriber raised on %s; continuing",
                    type(event).__name__,
                    exc_info=True,
                )


_RUN_BUS: ContextVar[Optional[AgentEventBus]] = ContextVar("run_bus", default=None)


@contextmanager
def run_bus_scope(bus: Optional[AgentEventBus]) -> Generator[None, None, None]:
    """Make bus the bus of the run around every model call made inside; None is none.

    A task started inside keeps it, and it is reset on every exit.

    Raises:
        ConfigurationError: When bus is neither None nor an AgentEventBus.
    """
    if bus is not None:
        checked(bus, AgentEventBus, "A run's events")
    token = _RUN_BUS.set(bus)
    try:
        yield
    finally:
        _RUN_BUS.reset(token)


def current_run_bus() -> Optional[AgentEventBus]:
    """The bus of the run the caller is in, or None outside every run with one."""
    return _RUN_BUS.get()
