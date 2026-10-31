# <NOT_REVIEWED>
"""Default AgentEventBus: synchronous, exact-type dispatch, one bus per agent instance."""

import itertools
from collections import defaultdict
from typing import Any, Callable, Dict, List, Tuple, TypeVar

from fairlib.core.errors import EventBusError
from fairlib.core.events import FairlibEvent, SubscriptionHandle
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import limit
from fairlib.core.log import get_logger

E = TypeVar("E", bound=FairlibEvent)

_logger = get_logger(__name__)


class AgentEventBus(AbstractEventBus):
    """Per-agent typed event bus.

    Subscribers are (handle, callback) pairs keyed by exact event type.
    Dispatch is synchronous in registration order, and a subscriber that
    raises is logged at warning level so the framework loop continues.
    """

    def __init__(self) -> None:
        # Each list holds the callbacks for its key's event type. subscribe
        # pairs the two through its signature; the mapping itself cannot
        # express that pairing, so a stored callback accepts any event.
        self._subscribers: Dict[
            type, List[Tuple[SubscriptionHandle, Callable[[Any], None]]]
        ] = defaultdict(list)
        self._handle_counter = itertools.count(1)

    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> SubscriptionHandle:
        if not (isinstance(event_type, type) and issubclass(event_type, FairlibEvent)):
            raise EventBusError(
                f"event_type must be a FairlibEvent subclass; got {event_type!r}."
            )
        handle = SubscriptionHandle(next(self._handle_counter))
        subs = self._subscribers[event_type]
        subs.append((handle, callback))
        # A subscriber count this high usually means a caller registers on
        # every request without unsubscribing. Warn once, on the crossing;
        # subscription is never capped. Off when the threshold is 0.
        threshold = limit("limits", "events", "subscriber_warn_threshold")
        if threshold and len(subs) == threshold:
            _logger.warning(
                "event-bus has %d subscribers for %s; this usually means a "
                "caller is not unsubscribing. Call unsubscribe() in a finally "
                "block.",
                threshold,
                event_type.__name__,
            )
        return handle

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        # Idempotent: an unknown or already-removed handle is a no-op.
        for event_type, subs in self._subscribers.items():
            for i, (h, _) in enumerate(subs):
                if h == handle:
                    del subs[i]
                    if not subs:
                        del self._subscribers[event_type]
                    return

    def emit(self, event: FairlibEvent) -> None:
        if not isinstance(event, FairlibEvent):
            raise EventBusError(
                f"emit() requires a FairlibEvent instance; got {type(event).__name__}."
            )

        subs = self._subscribers.get(type(event))
        if not subs:
            return

        # Iterate over a snapshot so a subscriber that (un)subscribes during
        # dispatch cannot mutate the list in flight.
        for _handle, callback in list(subs):
            try:
                callback(event)
            except Exception:
                _logger.warning(
                    "event-bus subscriber raised on %s; continuing",
                    type(event).__name__,
                    exc_info=True,
                )
