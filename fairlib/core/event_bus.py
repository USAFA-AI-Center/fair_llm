"""Default AgentEventBus implementation.

Sync, multi-subscriber, exact-type dispatch, subscriber-exception
isolation. Instance-scoped - each SimpleAgent has its own bus; there
is no module-global state. The cheetahclaws event-log reference
informed the design but its module-global state was rejected per the
"port designs, not code" rule (FAIR_LLM_ROADMAP.md section 0.5 / 5).
"""

import itertools
import logging
from collections import defaultdict
from typing import Callable, Dict, List, Tuple, TypeVar

from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus, SubscriptionHandle

E = TypeVar("E", bound=FairlibEvent)

_logger = logging.getLogger(__name__)

# Per-event-type subscriber count at which the bus logs a one-time
# warning. A subscriber count this high in a single bus almost always
# means a caller is registering on every request without a matching
# unsubscribe in a finally block - a leak that slows dispatch and grows
# memory without bound. The warning is advisory; subscription is not
# capped.
_SUBSCRIBER_WARN_THRESHOLD = 100


class AgentEventBus(AbstractEventBus):
    """Per-agent typed event bus.

    Maintains a registry of (handle, callback) pairs keyed by event
    type. Dispatch is synchronous and in registration order;
    subscriber exceptions are caught at warning level so the framework
    loop continues. Mutation of frozen event payloads from inside a
    subscriber raises FrozenInstanceError, which the bus catches and
    logs in the same path as any other subscriber exception.
    """

    def __init__(self) -> None:
        self._subscribers: Dict[
            type, List[Tuple[SubscriptionHandle, Callable[[FairlibEvent], None]]]
        ] = defaultdict(list)
        self._handle_counter = itertools.count(1)

    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> SubscriptionHandle:
        if not (isinstance(event_type, type) and issubclass(event_type, FairlibEvent)):
            raise TypeError(
                f"event_type must be a FairlibEvent subclass; got {event_type!r}."
            )
        handle = SubscriptionHandle(next(self._handle_counter))
        subs = self._subscribers[event_type]
        subs.append((handle, callback))
        # Fire exactly once, on the crossing, so a leaking caller gets a
        # single signal rather than a warning per registration.
        if len(subs) == _SUBSCRIBER_WARN_THRESHOLD:
            _logger.warning(
                "event-bus has %d subscribers for %s; this usually means a "
                "caller is not unsubscribing. Call unsubscribe() in a finally "
                "block.",
                _SUBSCRIBER_WARN_THRESHOLD,
                event_type.__name__,
            )
        return handle

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        # Idempotent: a handle that was never registered, or was already
        # removed, leaves the bus untouched. Cleanup code in finally
        # blocks does not need extra guards.
        for event_type, subs in self._subscribers.items():
            for i, (h, _) in enumerate(subs):
                if h == handle:
                    del subs[i]
                    # Drop the now-empty event-type entry so a long
                    # session that subscribes and unsubscribes many
                    # distinct event types does not retain empty lists.
                    # Safe to mutate the dict here: we return immediately
                    # and never resume the outer iteration.
                    if not subs:
                        del self._subscribers[event_type]
                    return

    def emit(self, event: FairlibEvent) -> None:
        if not isinstance(event, FairlibEvent):
            raise TypeError(
                f"emit() requires a FairlibEvent instance; got {type(event).__name__}."
            )

        # Exact-type dispatch. Subscribers to a parent class do not see
        # subclass events; consumers that want subclass events subscribe
        # to each leaf type explicitly. The predictability is the
        # contract: no surprise fires from inheritance.
        subs = self._subscribers.get(type(event))
        if not subs:
            return

        # Snapshot the subscriber list so a subscriber that unsubscribes
        # itself (or registers a new one) during dispatch does not
        # mutate the iteration in flight. Mid-emit subscription changes
        # take effect on the next emit.
        for _handle, callback in list(subs):
            try:
                callback(event)
            except Exception:
                # Subscriber exceptions never break the framework loop.
                _logger.warning(
                    "event-bus subscriber raised on %s; continuing",
                    type(event).__name__,
                    exc_info=True,
                )
