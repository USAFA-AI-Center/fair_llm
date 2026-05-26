"""Abstract contract for the agent event bus.

The bus is the typed observability substrate for SimpleAgent and the
broader framework. Consumers subscribe to specific event types and
receive synchronous callbacks when those events fire. The framework
emits; consumers subscribe. Direct cross-layer calls for observability
are forbidden — every signal the framework wants consumers to see flows
through this surface, mirroring the design rule in CLAUDE.md
("cross-cutting concerns wire through events, not direct calls into
other layers").
"""

import abc
from typing import Callable, TypeVar

from fairlib.core.events import FairlibEvent

E = TypeVar("E", bound=FairlibEvent)


class AbstractEventBus(abc.ABC):
    """Contract for the multi-subscriber typed event bus.

    Implementations dispatch events synchronously in subscriber-
    registration order, isolate subscriber exceptions so a misbehaving
    consumer cannot break the framework loop, and treat each handle
    returned from subscribe as opaque to the caller.
    """

    @abc.abstractmethod
    def subscribe(
        self, event_type: type[E], callback: Callable[[E], None]
    ) -> "SubscriptionHandle":
        """Register a callback to receive events of exactly event_type.

        Dispatch is by exact type, not isinstance. A subscriber to a
        parent event class does not receive subclass events. Consumers
        wanting to handle multiple event types subscribe to each.

        Returns:
            An opaque SubscriptionHandle the caller can pass to
            unsubscribe(). The handle's internal representation is not
            part of the public contract.
        """
        ...

    @abc.abstractmethod
    def unsubscribe(self, handle: "SubscriptionHandle") -> None:
        """Remove the subscription identified by handle.

        Idempotent: calling twice with the same handle, or with a handle
        that was never registered, is a no-op. Cleanup code in finally
        blocks does not need extra guards.
        """
        ...

    @abc.abstractmethod
    def emit(self, event: FairlibEvent) -> None:
        """Dispatch event to all subscribers registered for its type.

        Synchronous; returns after every subscriber has run (or raised
        and been caught). A bus with no subscribers for event's type is
        silent — emit is a no-op, not an error. Emitting a value that
        is not a FairlibEvent raises TypeError.
        """
        ...


class SubscriptionHandle:
    """Opaque token returned from AbstractEventBus.subscribe.

    Treat as opaque — do not rely on its internal representation,
    equality semantics, or printable form beyond inequality with
    handles from other subscriptions. The concrete bus implementation
    owns the representation.
    """

    __slots__ = ("_id",)

    def __init__(self, id_: int) -> None:
        self._id = id_

    def __repr__(self) -> str:
        return f"SubscriptionHandle({self._id})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SubscriptionHandle):
            return NotImplemented
        return self._id == other._id

    def __hash__(self) -> int:
        return hash(self._id)
