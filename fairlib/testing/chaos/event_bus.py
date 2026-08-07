"""Event-bus helpers for chaos fault injection."""

from __future__ import annotations

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import FairlibEvent


class ChaosEventBus:
    """AgentEventBus wrapper that can drop the next emit on schedule."""

    def __init__(self, inner: AgentEventBus | None = None) -> None:
        self._inner = inner or AgentEventBus()
        self._drop_next = False
        self.dropped_events: list[FairlibEvent] = []

    @property
    def inner(self) -> AgentEventBus:
        return self._inner

    def subscribe(self, event_type, callback):
        return self._inner.subscribe(event_type, callback)

    def unsubscribe(self, handle) -> None:
        self._inner.unsubscribe(handle)

    def arm_drop_next_emit(self) -> None:
        """Suppress the next emit so subscribers never see it."""
        self._drop_next = True

    def emit(self, event: FairlibEvent) -> None:
        if self._drop_next:
            self._drop_next = False
            self.dropped_events.append(event)
            return
        self._inner.emit(event)
