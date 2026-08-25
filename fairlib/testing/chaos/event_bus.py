"""Event-bus helpers for chaos fault injection."""

from __future__ import annotations

from typing import Callable, TypeVar

from fairlib.core.errors import EventBusError
from fairlib.core.event_bus import AgentEventBus, SubscriptionHandle
from fairlib.core.events import FairlibEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.log import get_logger

E = TypeVar("E", bound=FairlibEvent)

_logger = get_logger(__name__)


class ChaosEventBus(AbstractEventBus):
    """Test-support bus wrapper that can drop the next emit on schedule.

    Drops defeat audit logging guarantees - use only in chaos/resilience tests.
    This bus can silently suppress audit events when armed.
    """

    def __init__(self, inner: AgentEventBus | None = None) -> None:
        self._inner = inner or AgentEventBus()
        self._drop_next = False
        self.dropped_events: list[FairlibEvent] = []
        _logger.warning(
            "ChaosEventBus constructed (test-support only; can defeat audit "
            "logging when armed to drop emits)."
        )

    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> SubscriptionHandle:
        return self._inner.subscribe(event_type, callback)

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        self._inner.unsubscribe(handle)

    def arm_drop_next_emit(self) -> None:
        """Suppress the next emit so subscribers never see it."""
        self._drop_next = True

    def emit(self, event: FairlibEvent) -> None:
        if not isinstance(event, FairlibEvent):
            if self._drop_next:
                self._drop_next = False
            raise EventBusError(
                f"emit() requires a FairlibEvent instance; got {type(event).__name__}."
            )
        if self._drop_next:
            self._drop_next = False
            self.dropped_events.append(event)
            _logger.warning(
                "ChaosEventBus dropped %s (test-support only; audit subscribers "
                "will not see this event).",
                type(event).__name__,
            )
            return
        self._inner.emit(event)
