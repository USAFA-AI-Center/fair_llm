# <NOT_REVIEWED>
"""Tests for the typed event bus on SimpleAgent (v0.3.4).

The bus is the single observability substrate for SimpleAgent. Consumers
subscribe to specific event types; the framework dispatches synchronously
in registration order; subscriber exceptions are caught and logged so a
misbehaving consumer cannot break the agent loop.

These tests pin the contract end-to-end without needing a real agent:
the bus is constructible on its own and exercised directly.
"""

import dataclasses
import logging
from typing import List

import pytest

from fairlib import AgentEventBus, EventBusError, FairlibError, FairlibEvent

_SUBSCRIBER_WARN_THRESHOLD = 100


@pytest.fixture(autouse=True)
def _warn_threshold(restore_settings_singleton):
    """The warning is off by default; these tests turn it on at 100."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.events.subscriber_warn_threshold = (
        _SUBSCRIBER_WARN_THRESHOLD
    )


from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.message import Message


@dataclasses.dataclass(frozen=True)
class _SampleEvent(FairlibEvent):
    payload: str


@dataclasses.dataclass(frozen=True)
class _OtherEvent(FairlibEvent):
    n: int


class TestAbstractEventBusContract:
    """The ABC defines subscribe / unsubscribe / emit. AgentEventBus must
    implement it. Concrete classes never appear in another module's
    signature - the ABC is the type others depend on, per the CLAUDE.md
    interface-driven design rule.
    """

    def test_agent_event_bus_implements_abstract(self):
        bus = AgentEventBus()
        assert isinstance(bus, AbstractEventBus)

    def test_abstract_requires_subscribe_emit_unsubscribe(self):
        # A subclass missing any of the three abstract methods cannot
        # be instantiated.
        class Incomplete(AbstractEventBus):
            pass

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]


class TestSubscribeAndEmit:
    def test_subscribed_callback_receives_event(self):
        bus = AgentEventBus()
        received: List[_SampleEvent] = []
        bus.subscribe(_SampleEvent, received.append)

        event = _SampleEvent(payload="hello")
        bus.emit(event)

        assert received == [event]

    def test_emit_with_no_subscribers_is_noop(self):
        bus = AgentEventBus()
        # No exception, no error - emit on a bus with nothing subscribed
        # to the event type is silent. The framework emits regardless of
        # whether consumers are listening.
        bus.emit(_SampleEvent(payload="ignored"))

    def test_subscribers_only_receive_their_event_type(self):
        bus = AgentEventBus()
        sample_received: List[_SampleEvent] = []
        other_received: List[_OtherEvent] = []
        bus.subscribe(_SampleEvent, sample_received.append)
        bus.subscribe(_OtherEvent, other_received.append)

        bus.emit(_SampleEvent(payload="s"))
        bus.emit(_OtherEvent(n=1))
        bus.emit(_SampleEvent(payload="s2"))

        assert len(sample_received) == 2
        assert sample_received[0].payload == "s"
        assert sample_received[1].payload == "s2"
        assert len(other_received) == 1
        assert other_received[0].n == 1

    def test_exact_type_dispatch_not_subclass(self):
        """A subscriber to _SampleEvent does NOT receive events of a
        subclass. Dispatch is by exact type. Consumers wanting subclass
        events subscribe to each leaf type explicitly. Keeps the contract
        predictable - no surprise fires from inheritance.
        """

        @dataclasses.dataclass(frozen=True)
        class _SampleSubclass(_SampleEvent):
            extra: str = "x"

        bus = AgentEventBus()
        sample_received: List[_SampleEvent] = []
        bus.subscribe(_SampleEvent, sample_received.append)

        bus.emit(_SampleSubclass(payload="p", extra="x"))

        assert sample_received == []


class TestMultipleSubscribers:
    def test_multiple_subscribers_all_receive(self):
        bus = AgentEventBus()
        a_received: List[_SampleEvent] = []
        b_received: List[_SampleEvent] = []
        c_received: List[_SampleEvent] = []
        bus.subscribe(_SampleEvent, a_received.append)
        bus.subscribe(_SampleEvent, b_received.append)
        bus.subscribe(_SampleEvent, c_received.append)

        event = _SampleEvent(payload="x")
        bus.emit(event)

        assert a_received == [event]
        assert b_received == [event]
        assert c_received == [event]

    def test_dispatch_is_in_registration_order(self):
        """Subscriber order is the order of registration. This is the
        contract - consumers can rely on later-registered subscribers
        seeing the same event state earlier subscribers saw (since events
        are frozen, that's by construction; the ordering matters for any
        consumer-side ordering assumptions, e.g., logger before metric).
        """
        bus = AgentEventBus()
        call_order: List[str] = []
        bus.subscribe(_SampleEvent, lambda e: call_order.append("first"))
        bus.subscribe(_SampleEvent, lambda e: call_order.append("second"))
        bus.subscribe(_SampleEvent, lambda e: call_order.append("third"))

        bus.emit(_SampleEvent(payload="x"))

        assert call_order == ["first", "second", "third"]


class TestSubscriberIsolation:
    """A misbehaving subscriber must never break the agent loop. The
    contract is: catch, log at warning with exc_info, continue to the
    next subscriber. The event bus is now the sole subscription surface
    for MemorySummarizedEvent and ResponseRepeatEvent.
    """

    def test_raising_subscriber_does_not_break_emit(self, caplog):
        bus = AgentEventBus()
        received_before: List[_SampleEvent] = []
        received_after: List[_SampleEvent] = []

        def hostile(event):
            raise RuntimeError("subscriber exploded")

        bus.subscribe(_SampleEvent, received_before.append)
        bus.subscribe(_SampleEvent, hostile)
        bus.subscribe(_SampleEvent, received_after.append)

        event = _SampleEvent(payload="x")
        with caplog.at_level(logging.WARNING):
            bus.emit(event)

        # Both well-behaved subscribers received the event despite the
        # hostile one in the middle.
        assert received_before == [event]
        assert received_after == [event]
        # The exception was logged with traceback.
        relevant = [r for r in caplog.records if r.exc_info is not None]
        assert relevant, "subscriber failure should be logged with exc_info"

    def test_emit_continues_after_frozen_mutation_attempt(self, caplog):
        """A subscriber attempting to mutate a frozen event raises;
        the bus catches that just like any other subscriber exception.
        Later subscribers still receive the original event."""
        bus = AgentEventBus()
        seen_payloads: List[str] = []

        def mutating_subscriber(event):
            seen_payloads.append(event.payload)
            event.payload = "TAMPERED"  # type: ignore[misc]

        def later_subscriber(event):
            seen_payloads.append(event.payload)

        bus.subscribe(_SampleEvent, mutating_subscriber)
        bus.subscribe(_SampleEvent, later_subscriber)

        with caplog.at_level(logging.WARNING):
            bus.emit(_SampleEvent(payload="original"))

        # Mutating subscriber saw "original"; later subscriber also saw
        # "original" - the frozen-event guarantee held across both.
        assert seen_payloads == ["original", "original"]


class TestUnsubscribe:
    def test_unsubscribe_stops_delivery(self):
        bus = AgentEventBus()
        received: List[_SampleEvent] = []
        handle = bus.subscribe(_SampleEvent, received.append)

        bus.emit(_SampleEvent(payload="first"))
        bus.unsubscribe(handle)
        bus.emit(_SampleEvent(payload="second"))

        assert len(received) == 1
        assert received[0].payload == "first"

    def test_unsubscribe_only_removes_named_handle(self):
        bus = AgentEventBus()
        a_received: List[_SampleEvent] = []
        b_received: List[_SampleEvent] = []
        handle_a = bus.subscribe(_SampleEvent, a_received.append)
        bus.subscribe(_SampleEvent, b_received.append)

        bus.unsubscribe(handle_a)
        bus.emit(_SampleEvent(payload="x"))

        assert a_received == []
        assert len(b_received) == 1

    def test_unsubscribe_unknown_handle_is_idempotent(self):
        """Calling unsubscribe twice with the same handle, or on a
        handle that was never registered, does not raise. Idempotent
        cleanup is the contract - teardown code that runs in finally
        blocks should not need extra guards.
        """
        bus = AgentEventBus()
        handle = bus.subscribe(_SampleEvent, lambda e: None)
        bus.unsubscribe(handle)
        # Second call: no-op, no error.
        bus.unsubscribe(handle)


class TestSubscriptionHandleOpacity:
    """Handles are opaque tokens. Tests that depend on a specific handle
    type (int, dataclass, etc.) are forbidden - the framework should be
    free to change the representation in a patch bump.
    """

    def test_handles_are_distinct_per_subscription(self):
        bus = AgentEventBus()
        h1 = bus.subscribe(_SampleEvent, lambda e: None)
        h2 = bus.subscribe(_SampleEvent, lambda e: None)
        h3 = bus.subscribe(_OtherEvent, lambda e: None)
        assert h1 != h2
        assert h2 != h3
        assert h1 != h3


class TestBusIsInstanceScoped:
    """Each AgentEventBus is independent. Two buses do not share
    subscribers - there is no global event registry. This matches the
    fairlib design rule that cross-cutting concerns wire through events
    on per-agent instances, never module-global state.
    """

    def test_two_buses_have_independent_subscribers(self):
        bus_a = AgentEventBus()
        bus_b = AgentEventBus()
        a_received: List[_SampleEvent] = []
        b_received: List[_SampleEvent] = []
        bus_a.subscribe(_SampleEvent, a_received.append)
        bus_b.subscribe(_SampleEvent, b_received.append)

        bus_a.emit(_SampleEvent(payload="for_a"))

        assert len(a_received) == 1
        assert a_received[0].payload == "for_a"
        assert b_received == []


class TestEmitOnlyAcceptsFairlibEvents:
    """The bus is typed to FairlibEvent payloads. Emitting an arbitrary
    object is a wiring bug in the caller; it raises EventBusError so the
    misuse stays inside the FairlibError taxonomy.
    """

    def test_emit_non_fairlib_event_raises_event_bus_error(self):
        bus = AgentEventBus()
        with pytest.raises(EventBusError):
            bus.emit("not an event")  # type: ignore[arg-type]
        with pytest.raises(EventBusError):
            bus.emit(42)  # type: ignore[arg-type]
        with pytest.raises(EventBusError):
            bus.emit(Message(role="user", content="not an event either"))  # type: ignore[arg-type]

    def test_subscribe_non_event_type_raises_event_bus_error(self):
        bus = AgentEventBus()
        with pytest.raises(EventBusError):
            bus.subscribe(str, lambda e: None)  # type: ignore[arg-type]
        with pytest.raises(EventBusError):
            bus.subscribe(_SampleEvent(payload="instance, not type"), lambda e: None)  # type: ignore[arg-type]

    def test_event_bus_error_is_fairlib_error(self):
        # Bus misuse is catchable through the framework's one base class.
        assert issubclass(EventBusError, FairlibError)


class TestExistingEventsAreFairlibEvents:
    """The v0.3.2 MemorySummarizedEvent and v0.3.3 ResponseRepeatEvent
    must inherit from FairlibEvent so they can flow through the bus.
    This is the widening that makes the bus the sole subscription
    surface for both events in v0.3.4.
    """

    def test_memory_summarized_event_inherits_fairlib_event(self):
        assert issubclass(MemorySummarizedEvent, FairlibEvent)

    def test_response_repeat_event_inherits_fairlib_event(self):
        from fairlib.core.events import ResponseRepeatEvent

        assert issubclass(ResponseRepeatEvent, FairlibEvent)

    def test_existing_event_fields_preserved(self):
        """The widening adds inheritance, not fields. Backwards
        compatibility is verified by constructing the events with their
        v0.3.2/v0.3.3 fields and confirming each value round-trips.
        """
        event = MemorySummarizedEvent(
            dropped=(),
            kept=(),
            summary=Message(role="system", content="s"),
            reason=SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED,
        )
        assert event.dropped == ()
        assert event.summary.content == "s"
        assert event.reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED


class TestPublicAPIExports:
    def test_fairlib_event_exported_at_top_level(self):
        from fairlib import FairlibEvent as Exported

        assert Exported is FairlibEvent

    def test_agent_event_bus_exported(self):
        from fairlib import AgentEventBus as Exported

        assert Exported is AgentEventBus

    def test_abstract_event_bus_exported(self):
        from fairlib import AbstractEventBus as Exported

        assert Exported is AbstractEventBus


class TestSubscriberHygiene:
    """Hardening behaviors from the 0.3.4 pre-release review: emptied
    event-type keys are dropped on unsubscribe so a long session does not
    retain empty lists, and the bus warns once when one event type
    accumulates many subscribers (the signature of a caller that never
    unsubscribes).
    """

    def test_unsubscribe_drops_emptied_event_type_key(self):
        bus = AgentEventBus()
        handle = bus.subscribe(_SampleEvent, lambda e: None)
        assert _SampleEvent in bus._subscribers

        bus.unsubscribe(handle)

        # The now-empty list is removed, not retained as an empty entry.
        assert _SampleEvent not in bus._subscribers

    def test_unsubscribe_keeps_event_type_with_remaining_subscribers(self):
        bus = AgentEventBus()
        h1 = bus.subscribe(_SampleEvent, lambda e: None)
        bus.subscribe(_SampleEvent, lambda e: None)

        bus.unsubscribe(h1)

        # One subscriber remains, so the key stays with that subscriber.
        assert _SampleEvent in bus._subscribers
        assert len(bus._subscribers[_SampleEvent]) == 1

    def test_warns_once_at_subscriber_threshold(self, caplog):
        bus = AgentEventBus()
        with caplog.at_level(logging.WARNING):
            for _ in range(_SUBSCRIBER_WARN_THRESHOLD):
                bus.subscribe(_SampleEvent, lambda e: None)

        warnings = [r for r in caplog.records if "subscribers for" in r.getMessage()]
        # Edge-triggered: exactly one warning on the crossing, naming the type.
        assert len(warnings) == 1
        assert _SampleEvent.__name__ in warnings[0].getMessage()

    def test_no_warning_below_subscriber_threshold(self, caplog):
        bus = AgentEventBus()
        with caplog.at_level(logging.WARNING):
            for _ in range(_SUBSCRIBER_WARN_THRESHOLD - 1):
                bus.subscribe(_SampleEvent, lambda e: None)

        warnings = [r for r in caplog.records if "subscribers for" in r.getMessage()]
        assert warnings == []
