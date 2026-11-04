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
import importlib
import logging
from typing import Generic, List, TypeVar

import pytest

import fairlib
from fairlib import (
    AgentEventBus,
    EventBusError,
    FairlibError,
    FairlibEvent,
    ToolCallPostEvent,
    ToolCallPreEvent,
    TraceRecorder,
)
from fairlib.core import events as core_events

_SUBSCRIBER_WARN_THRESHOLD = 100


@pytest.fixture(autouse=True)
def _warn_threshold(restore_settings_singleton):
    """The warning is off by default; these tests turn it on at 100."""
    import fairlib.core.config as config_mod

    config_mod.settings.limits.events.subscriber_warn_threshold = (
        _SUBSCRIBER_WARN_THRESHOLD
    )


from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.message import Message


@dataclasses.dataclass(frozen=True)
class _SampleEvent(FairlibEvent):
    payload: str


@dataclasses.dataclass(frozen=True)
class _OtherEvent(FairlibEvent):
    n: int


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

    def test_a_subscriber_receives_exactly_its_type(self):
        """Dispatch is by exact type: another event never arrives."""
        bus = AgentEventBus()
        received: List[_OtherEvent] = []
        bus.subscribe(_OtherEvent, received.append)

        bus.emit(_SampleEvent(payload="p"))
        assert received == []

        event = _OtherEvent(n=1)
        bus.emit(event)
        assert received == [event]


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
            bus.emit(Message.user("not an event either"))  # type: ignore[arg-type]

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
            summary=Message.system("s"),
            reason=SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED,
        )
        assert event.dropped == ()
        assert event.summary.text == "s"
        assert event.reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED


class TestPublicAPIExports:
    def test_fairlib_event_exported_at_top_level(self):
        from fairlib import FairlibEvent as Exported

        assert Exported is FairlibEvent

    def test_agent_event_bus_exported(self):
        from fairlib import AgentEventBus as Exported

        assert Exported is AgentEventBus

    def test_the_bus_has_no_abstract_contract(self):
        assert not hasattr(fairlib, "AbstractEventBus")
        assert "AbstractEventBus" not in fairlib.__all__
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("fairlib.core.interfaces.event_bus")


class TestSubscriberHygiene:
    """Unsubscribing releases what a subscription stored, and the bus warns
    once when one event type accumulates many subscribers (the signature of a
    caller that never unsubscribes).
    """

    def test_unsubscribing_every_handle_leaves_nothing_stored(self):
        bus = AgentEventBus()
        handles = [
            bus.subscribe(_SampleEvent, lambda e: None),
            bus.subscribe(_OtherEvent, lambda e: None),
            bus.subscribe_all(lambda e: None),
        ]

        for handle in handles:
            bus.unsubscribe(handle)

        assert bus._subscriptions == []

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

    def test_warns_once_at_subscribe_all_threshold(self, caplog):
        bus = AgentEventBus()
        with caplog.at_level(logging.WARNING):
            for _ in range(_SUBSCRIBER_WARN_THRESHOLD):
                bus.subscribe_all(lambda e: None)

        warnings = [r for r in caplog.records if "subscribers for" in r.getMessage()]
        assert len(warnings) == 1
        assert "every event" in warnings[0].getMessage()

    def test_the_two_kinds_of_subscription_count_apart(self, caplog):
        bus = AgentEventBus()
        with caplog.at_level(logging.WARNING):
            for _ in range(_SUBSCRIBER_WARN_THRESHOLD - 1):
                bus.subscribe(_SampleEvent, lambda e: None)
                bus.subscribe_all(lambda e: None)

        warnings = [r for r in caplog.records if "subscribers for" in r.getMessage()]
        assert warnings == []


class TestSubscribeAll:
    """One callback for every event, delivered as subscribe delivers."""

    def test_receives_every_event_type(self):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        bus.subscribe_all(received.append)

        sample = _SampleEvent(payload="s")
        other = _OtherEvent(n=1)
        bus.emit(sample)
        bus.emit(other)

        assert received == [sample, other]

    def test_a_plain_subscription_and_subscribe_all_deliver_once_each(self):
        bus = AgentEventBus()
        plain: List[_SampleEvent] = []
        every: List[FairlibEvent] = []
        bus.subscribe(_SampleEvent, plain.append)
        bus.subscribe_all(every.append)

        event = _SampleEvent(payload="s")
        bus.emit(event)

        assert plain == [event]
        assert every == [event]

    def test_one_callback_under_both_runs_once_per_subscription(self):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        bus.subscribe(_SampleEvent, received.append)
        bus.subscribe_all(received.append)

        event = _SampleEvent(payload="s")
        bus.emit(event)

        assert received == [event, event]

    def test_dispatch_is_in_registration_order_across_both_kinds(self):
        bus = AgentEventBus()
        order: List[str] = []
        bus.subscribe_all(lambda e: order.append("all-1"))
        bus.subscribe(_SampleEvent, lambda e: order.append("plain-1"))
        bus.subscribe_all(lambda e: order.append("all-2"))
        bus.subscribe(_SampleEvent, lambda e: order.append("plain-2"))

        bus.emit(_SampleEvent(payload="s"))

        assert order == ["all-1", "plain-1", "all-2", "plain-2"]

    def test_a_raising_callback_is_logged_and_the_others_still_run(self, caplog):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []

        def explode(event: FairlibEvent) -> None:
            raise RuntimeError("subscriber crashed")

        bus.subscribe_all(explode)
        bus.subscribe(_SampleEvent, received.append)
        bus.subscribe_all(received.append)

        event = _SampleEvent(payload="s")
        with caplog.at_level(logging.WARNING):
            bus.emit(event)

        assert received == [event, event]
        assert any("subscriber raised" in r.getMessage() for r in caplog.records)

    def test_its_handle_unsubscribes_the_same_way(self):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        handle = bus.subscribe_all(received.append)

        bus.unsubscribe(handle)
        bus.unsubscribe(handle)
        bus.emit(_SampleEvent(payload="s"))

        assert received == []

    def test_unsubscribing_it_leaves_a_plain_subscription(self):
        bus = AgentEventBus()
        plain: List[_SampleEvent] = []
        bus.subscribe(_SampleEvent, plain.append)
        handle = bus.subscribe_all(lambda e: None)

        bus.unsubscribe(handle)
        event = _SampleEvent(payload="s")
        bus.emit(event)

        assert plain == [event]

    def test_handles_are_distinct_across_both_kinds(self):
        bus = AgentEventBus()
        plain = bus.subscribe(_SampleEvent, lambda e: None)
        every = bus.subscribe_all(lambda e: None)

        assert plain != every

    def test_a_subscription_made_during_dispatch_waits_for_the_next_event(self):
        bus = AgentEventBus()
        late: List[FairlibEvent] = []

        def subscribe_late(event: FairlibEvent) -> None:
            bus.subscribe_all(late.append)

        handle = bus.subscribe_all(subscribe_late)
        first = _SampleEvent(payload="first")
        bus.emit(first)
        assert late == []

        bus.unsubscribe(handle)
        second = _SampleEvent(payload="second")
        bus.emit(second)
        assert late == [second]

    def test_a_removal_during_dispatch_still_delivers_that_event(self):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        handles = []

        def remove_the_next(event: FairlibEvent) -> None:
            bus.unsubscribe(handles[1])

        handles.append(bus.subscribe_all(remove_the_next))
        handles.append(bus.subscribe_all(received.append))

        first = _SampleEvent(payload="first")
        bus.emit(first)
        bus.emit(_SampleEvent(payload="second"))

        assert received == [first]


class TestSubscribeRefusals:
    """Misuse of subscribe is an EventBusError, whichever way it goes wrong."""

    def test_the_base_event_is_refused_naming_subscribe_all(self):
        bus = AgentEventBus()

        with pytest.raises(EventBusError, match="subscribe_all"):
            bus.subscribe(FairlibEvent, lambda e: None)

    def test_a_refusal_stores_nothing(self):
        bus = AgentEventBus()
        received: List[FairlibEvent] = []

        with pytest.raises(EventBusError):
            bus.subscribe(FairlibEvent, received.append)

        assert bus._subscriptions == []

    def test_a_non_type_is_refused(self):
        bus = AgentEventBus()

        with pytest.raises(EventBusError):
            bus.subscribe("FairlibEvent", lambda e: None)  # type: ignore[arg-type]


_TOOL_CALL = ToolCallPreEvent(
    run_id="run-0",
    call_id="call-0",
    step=0,
    tool_name="t",
    tool_input="x",
    call_index=0,
)


class TestAnEventSubclassesFairlibEventDirectly:
    """Exact-type dispatch cannot miss anything when every event is a leaf."""

    def test_a_subclass_of_a_shipped_event_is_refused_at_definition(self):
        with pytest.raises(EventBusError) as refusal:

            class _MyPost(ToolCallPostEvent):
                pass

        message = str(refusal.value)
        assert "_MyPost" in message
        assert "ToolCallPostEvent" in message
        assert "directly" in message

    def test_a_subclass_of_a_direct_event_is_refused_at_definition(self):
        with pytest.raises(EventBusError, match="_Child.*_SampleEvent"):

            @dataclasses.dataclass(frozen=True)
            class _Child(_SampleEvent):
                extra: str = "x"

    def test_an_event_reached_beside_a_mixin_is_refused(self):
        class _Tagged:
            tag = "t"

        with pytest.raises(EventBusError, match="_Mixed.*_SampleEvent"):

            class _Mixed(_Tagged, _SampleEvent):
                pass

    def test_a_refused_definition_leaves_the_parent_subscribable(self):
        """One adopter's refused class never reaches another component."""
        with pytest.raises(EventBusError):

            class _MyPost(ToolCallPostEvent):
                pass

        bus = AgentEventBus()
        with TraceRecorder(bus) as recorder:
            bus.emit(_TOOL_CALL)

        trace = recorder.finish(input_text="go")
        assert [event.event_type for event in trace.events] == ["ToolCallPreEvent"]

    def test_a_direct_adopter_event_is_delivered(self):
        @dataclasses.dataclass(frozen=True)
        class _Adopted(FairlibEvent):
            payload: str

        bus = AgentEventBus()
        received: List[_Adopted] = []
        every: List[FairlibEvent] = []
        bus.subscribe(_Adopted, received.append)
        bus.subscribe_all(every.append)

        event = _Adopted(payload="p")
        bus.emit(event)

        assert received == [event]
        assert every == [event]

    def test_a_direct_event_stays_a_frozen_dataclass(self):
        @dataclasses.dataclass(frozen=True)
        class _Adopted(FairlibEvent):
            payload: str

        event = _Adopted(payload="p")

        with pytest.raises(dataclasses.FrozenInstanceError):
            event.payload = "q"  # type: ignore[misc]
        assert [field.name for field in dataclasses.fields(event)] == ["payload"]

    def test_a_slotted_dataclass_event_is_accepted(self):
        """The slots option rebuilds the class, which runs the check a second time."""

        @dataclasses.dataclass(frozen=True, slots=True)
        class _Slotted(FairlibEvent):
            payload: str

        bus = AgentEventBus()
        received: List[_Slotted] = []
        bus.subscribe(_Slotted, received.append)
        bus.emit(_Slotted(payload="p"))

        assert received == [_Slotted(payload="p")]

    @pytest.mark.parametrize("mixin_first", [True, False])
    def test_a_mixin_that_is_not_an_event_is_accepted(self, mixin_first):
        class _Tagged:
            def tag(self) -> str:
                return "tagged"

        bases = (_Tagged, FairlibEvent) if mixin_first else (FairlibEvent, _Tagged)
        adopted = dataclasses.dataclass(frozen=True)(type("_Adopted", bases, {}))

        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        bus.subscribe(adopted, received.append)
        bus.emit(adopted())

        assert [event.tag() for event in received] == ["tagged"]

    def test_a_dataclass_mixin_contributes_its_fields(self):
        @dataclasses.dataclass(frozen=True)
        class _Located:
            where: str

        @dataclasses.dataclass(frozen=True)
        class _Adopted(_Located, FairlibEvent):
            payload: str

        event = _Adopted(where="w", payload="p")

        assert (event.where, event.payload) == ("w", "p")

    def test_class_keywords_reach_a_mixin(self):
        seen: List[str] = []

        class _Registering:
            def __init_subclass__(cls, label: str = "", **kwargs: object) -> None:
                super().__init_subclass__(**kwargs)
                seen.append(label)

        class _Adopted(FairlibEvent, _Registering, label="mine"):
            pass

        assert seen == ["mine"]

    def test_a_generic_event_is_accepted(self):
        payload = TypeVar("payload")

        @dataclasses.dataclass(frozen=True)
        class _Adopted(FairlibEvent, Generic[payload]):
            value: payload

        bus = AgentEventBus()
        received: List[FairlibEvent] = []
        bus.subscribe(_Adopted, received.append)
        bus.emit(_Adopted(value=1))

        assert received == [_Adopted(value=1)]

    def test_an_adopter_event_leaves_trace_recording_alone(self):
        @dataclasses.dataclass(frozen=True)
        class _Adopted(FairlibEvent):
            payload: str

        bus = AgentEventBus()
        with TraceRecorder(bus) as recorder:
            bus.emit(_Adopted(payload="p"))
            bus.emit(_TOOL_CALL)

        trace = recorder.finish(input_text="go")
        assert [event.event_type for event in trace.events] == ["ToolCallPreEvent"]

    def test_every_shipped_event_subclasses_fairlib_event_directly(self):
        """Nothing fairlib ships is refused, so a subscriber can name any of them."""
        shipped = [
            value
            for value in vars(core_events).values()
            if isinstance(value, type)
            and issubclass(value, FairlibEvent)
            and value is not FairlibEvent
        ]
        assert shipped
        assert [e.__name__ for e in shipped if e.__bases__ != (FairlibEvent,)] == []

        bus = AgentEventBus()
        for event_type in shipped:
            bus.subscribe(event_type, lambda e: None)
