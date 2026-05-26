"""Default AgentEventBus implementation.

Sync, multi-subscriber, exact-type dispatch, subscriber-exception
isolation. Instance-scoped — each SimpleAgent has its own bus; there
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
        self._subscribers[event_type].append((handle, callback))
        return handle

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        # Idempotent: a handle that was never registered, or was already
        # removed, leaves the bus untouched. Cleanup code in finally
        # blocks does not need extra guards.
        for event_type, subs in self._subscribers.items():
            for i, (h, _) in enumerate(subs):
                if h == handle:
                    del subs[i]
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
                # Logged at WARNING with exc_info — same severity policy
                # as SummarizingMemory.on_summarize (v0.3.2) and
                # arun(on_response_repeat=) (v0.3.3).
                _logger.warning(
                    "event-bus subscriber raised on %s; continuing",
                    type(event).__name__,
                    exc_info=True,
                )
