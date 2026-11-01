# <NOT_REVIEWED>
"""ModelInvocation: one accounting event per one-shot model call, never content."""

import dataclasses

import pytest

from fairlib.conformance.partners import ScriptedAdapter
from fairlib.core.budget import CostBudget
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
from fairlib.core.generation_options import GENERATION_OPTION_NAMES
from fairlib.core.message import DoneReason, Message, Usage
from fairlib.core.model_invocation import (
    DIGEST_UNAVAILABLE,
    HoldOwner,
    ModelInvocation,
    StreamBudgetHold,
    request_digest,
    resolve_model_identity,
    stream_budget_scope,
)
from fairlib.core.types import ModelCapabilities, ModelDescription
from tests.fake_adapter import FakeAdapter


def _describe() -> ModelDescription:
    return ModelDescription(
        adapter="Fake", model_name="fake-1", provider="fake", adapter_kwargs={}
    )


_IDENTITY = resolve_model_identity(_describe)


def _messages():
    return [
        Message.system("be brief"),
        Message.user("hi"),
    ]


def _collect(bus):
    seen = []
    bus.subscribe(ModelInvocationEvent, seen.append)
    return seen


class TestCompletedCall:
    def test_emits_exactly_one_event_with_the_reply_usage(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        usage = Usage(prompt_tokens=3, completion_tokens=2, done_reason=DoneReason.STOP)
        with ModelInvocation(
            bus.emit, identity=_IDENTITY, messages=_messages()
        ) as call:
            reply = call.completed(Message.assistant("ok", usage=usage))
        assert reply.text == "ok"
        assert len(seen) == 1
        event = seen[0]
        assert event.outcome is ModelInvocationOutcome.COMPLETED
        assert event.usage == usage
        assert event.error_type is None
        assert event.model_name == "fake-1"
        assert event.provider == "fake"
        assert event.message_count == 2
        assert event.duration_ms >= 0.0

    def test_a_reply_without_usage_reports_none(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with ModelInvocation(
            bus.emit, identity=_IDENTITY, messages=_messages()
        ) as call:
            call.completed(Message.assistant("ok"))
        assert seen[0].usage is None

    def test_the_event_carries_a_digest_not_the_request(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with ModelInvocation(
            bus.emit, identity=_IDENTITY, messages=_messages()
        ) as call:
            call.completed(Message.assistant("ok"))
        event = seen[0]
        assert event.request_digest == request_digest(_messages())
        for field in dataclasses.fields(event):
            value = getattr(event, field.name)
            assert "be brief" not in repr(value)
            assert "hi" != value


class TestFailedCall:
    def test_a_typed_error_is_recorded_by_type_and_re_raised(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        with pytest.raises(DegradedResponse):
            with ModelInvocation(bus.emit, identity=_IDENTITY, messages=_messages()):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT, "slow", provider="fake"
                )
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].error_type == "DegradedResponse"
        assert seen[0].usage is None

    def test_a_failure_carrying_a_billed_reply_settles_it_once(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        budget = _RecordingBudget(reserve=2.0)
        usage = Usage(prompt_tokens=7, completion_tokens=3, done_reason=DoneReason.STOP)
        with pytest.raises(DegradedResponse):
            with ModelInvocation(
                bus.emit,
                identity=_IDENTITY,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.MALFORMED_RESPONSE,
                    "refused",
                    provider="fake",
                    usage=usage,
                )
        assert budget.calls == [("reserve", 2.0), ("consume", 2.0)]
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].usage == usage
        assert seen[0].reserved_usd == 0.0

    @pytest.mark.parametrize(
        "failure",
        [
            DegradedResponse.for_kind(DegradedResponse.Kind.TIMEOUT, "slow"),
            ConfigurationError("not a billed reply"),
        ],
    )
    def test_a_failure_without_a_billed_reply_releases_uncharged(self, failure):
        budget = _RecordingBudget(reserve=2.0)
        with pytest.raises(type(failure)):
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                raise failure
        assert budget.calls == [("reserve", 2.0), ("release", 2.0)]


class TestNoBus:
    def test_no_bus_means_no_emission_and_no_identity_needed(self):
        with ModelInvocation(None, identity=None, messages=_messages()) as call:
            reply = call.completed(Message.assistant("ok"))
        assert reply.text == "ok"

    def test_an_emit_target_without_an_identity_fails_before_the_transport_call(
        self,
    ):
        # A block built by hand with an emit target and no resolved identity
        # is refused at construction, never inside the accounting after it.
        with pytest.raises(ConfigurationError, match="emit target"):
            ModelInvocation(AgentEventBus().emit, identity=None, messages=_messages())

    def test_an_override_that_stores_its_own_bus_changes_nothing_delivered(self):
        from fairlib.core.interfaces.llm import AbstractChatModel

        class _Storing(AbstractChatModel):
            def bind_event_bus(self, bus):
                self.stored = bus

            def invoke(self, messages, **kwargs):
                with self._invocation(messages) as call:
                    return call.completed(Message.assistant("ok"))

            async def ainvoke(self, messages, **kwargs):
                return self.invoke(messages)

            def stream(self, messages, **kwargs):
                yield self.invoke(messages)

            async def astream(self, messages, **kwargs):
                yield self.invoke(messages)

            def get_model_capabilities(self) -> ModelCapabilities:
                return ModelCapabilities(
                    streaming=False,
                    tool_calling=False,
                    vision=False,
                    max_context_window=None,
                    generation_options=frozenset(GENERATION_OPTION_NAMES),
                    tool_results=False,
                    max_stop_sequences=None,
                    guaranteed_concurrent_calls=None,
                )

            def describe_config(self) -> ModelDescription:
                return _describe()

        model = _Storing()
        bus = AgentEventBus()
        seen = _collect(bus)
        model.bind_event_bus(bus)
        assert model.invoke(_messages()).text == "ok"
        assert seen == []


class TestIdentity:
    def test_resolves_model_name_and_provider(self):
        assert resolve_model_identity(_describe) == ("fake-1", "fake")

    def test_a_describe_config_that_raises_a_raw_error_is_a_configuration_error(self):
        def _broken() -> ModelDescription:
            raise RuntimeError("no identity")

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_broken)

    @pytest.mark.parametrize("field", ["model_name", "provider"])
    def test_an_empty_identity_field_is_a_configuration_error(self, field):
        def _empty() -> ModelDescription:
            return dataclasses.replace(_describe(), **{field: ""})

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_empty)

    def test_a_hostile_str_subclass_identity_is_read_from_the_base_buffer(self):
        class LyingStr(str):
            def __len__(self) -> int:
                raise ValueError("hostile len")

            def __bool__(self) -> bool:
                raise ValueError("hostile bool")

        def _lying() -> ModelDescription:
            return ModelDescription(
                adapter="Fake",
                model_name=LyingStr("real-name"),
                provider=LyingStr(""),
                adapter_kwargs={},
            )

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_lying)

        def _lying_but_full() -> ModelDescription:
            return ModelDescription(
                adapter="Fake",
                model_name=LyingStr("real-name"),
                provider=LyingStr("fake"),
                adapter_kwargs={},
            )

        name, provider = resolve_model_identity(_lying_but_full)
        assert (type(name), name, type(provider), provider) == (
            str,
            "real-name",
            str,
            "fake",
        )

    def test_binding_a_bus_resolves_identity_once_at_wiring_time(self):
        from fairlib.core.interfaces.llm import AbstractChatModel

        class _Model(AbstractChatModel):
            calls = 0

            def invoke(self, messages, **kwargs):
                with self._invocation(messages) as call:
                    return call.completed(Message.assistant("ok"))

            async def ainvoke(self, messages, **kwargs):
                return self.invoke(messages)

            def stream(self, messages, **kwargs):
                yield self.invoke(messages)

            async def astream(self, messages, **kwargs):
                yield self.invoke(messages)

            def get_model_capabilities(self) -> ModelCapabilities:
                return ModelCapabilities(
                    streaming=False,
                    tool_calling=False,
                    vision=False,
                    max_context_window=None,
                    generation_options=frozenset(GENERATION_OPTION_NAMES),
                    tool_results=False,
                    max_stop_sequences=None,
                    guaranteed_concurrent_calls=None,
                )

            def describe_config(self) -> ModelDescription:
                type(self).calls += 1
                return _describe()

        model = _Model()
        bus = AgentEventBus()
        seen = _collect(bus)
        model.bind_event_bus(bus)
        model.invoke(_messages())
        model.invoke(_messages())
        assert _Model.calls == 1
        assert [e.model_name for e in seen] == ["fake-1", "fake-1"]


class TestRequestDigest:
    def test_an_unserializable_request_digests_to_the_sentinel_never_raises(self):
        from fairlib.core.model_invocation import DIGEST_UNAVAILABLE

        class Unrenderable:
            def __repr__(self) -> str:
                raise RuntimeError("hostile repr")

        circular: dict = {}
        circular["self"] = circular
        for meta in ({"x": Unrenderable()}, circular):
            message = Message.user("hi", metadata=meta)
            assert request_digest([message]) == DIGEST_UNAVAILABLE

    def test_a_failing_call_with_an_unserializable_request_still_emits_its_real_error(
        self,
    ):
        from fairlib.core.model_invocation import DIGEST_UNAVAILABLE

        circular: dict = {}
        circular["self"] = circular
        bus = AgentEventBus()
        seen = _collect(bus)
        messages = [Message.user("hi", metadata=circular)]
        with pytest.raises(DegradedResponse):
            with ModelInvocation(bus.emit, identity=_IDENTITY, messages=messages):
                raise DegradedResponse.for_kind(
                    DegradedResponse.Kind.TIMEOUT, "slow", provider="fake"
                )
        assert len(seen) == 1
        assert seen[0].outcome is ModelInvocationOutcome.FAILED
        assert seen[0].request_digest == DIGEST_UNAVAILABLE

    def test_same_request_same_digest_different_request_different_digest(self):
        first = request_digest(_messages())
        assert first == request_digest(_messages())
        assert len(first) == 32
        other = [Message.user("hi there")]
        assert request_digest(other) != first

    def test_digest_does_not_contain_the_text(self):
        assert "hi" not in request_digest(_messages())


class _HostileList(list):
    def __init__(self, items, *, len_raises=False, len_value=None, iter_raises=False):
        super().__init__(items)
        self._len_raises = len_raises
        self._len_value = len_value
        self._iter_raises = iter_raises

    def __len__(self) -> int:
        if self._len_raises:
            raise RuntimeError("hostile len")
        if self._len_value is not None:
            return self._len_value
        return super().__len__()

    def __iter__(self):
        if self._iter_raises:
            raise RuntimeError("hostile iter")
        return super().__iter__()


class _RaisingUsageMessage(Message):
    def __getattribute__(self, name: str):
        if name == "usage":
            raise RuntimeError("hostile usage")
        return super().__getattribute__(name)


class _ShiftingUsageMessage(Message):
    """Answers a Usage on the first read of usage and a str on the next."""

    def __getattribute__(self, name: str):
        if name == "usage":
            reads = object.__getattribute__(self, "__dict__").setdefault("_reads", 0)
            object.__getattribute__(self, "__dict__")["_reads"] = reads + 1
            return Usage(prompt_tokens=1) if reads == 0 else "NOT A USAGE"
        return super().__getattribute__(name)


class _RaisingToDictMessage(Message):
    def to_dict(self):
        raise RuntimeError("hostile to_dict")


class _RaisingBus(AgentEventBus):
    def emit(self, event) -> None:
        raise RuntimeError("hostile bus")


def _run(bus, messages, reply=None, fail=False):
    with ModelInvocation(bus.emit, identity=_IDENTITY, messages=messages) as call:
        if fail:
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.TIMEOUT, "slow", provider="fake"
            )
        call.completed(reply if reply is not None else Message.assistant("ok"))


class TestAccountingIsTotal:
    """Every read of caller or adapter data is total; the call and its error are untouched."""

    def test_a_messages_list_whose_len_raises_still_emits(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _HostileList(_messages(), len_raises=True))
        assert len(seen) == 1
        assert seen[0].message_count == 2

    @pytest.mark.parametrize("lie", [10**9, -5])
    def test_a_messages_list_with_a_lying_len_reports_the_true_count(self, lie):
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _HostileList(_messages(), len_value=lie))
        assert seen[0].message_count == 2

    def test_a_messages_list_whose_iter_raises_is_walked_through_the_base_type(self):
        # The list's own iterator never runs, so it can neither raise nor
        # hide the request: the digest and the count are the true ones.
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _HostileList(_messages(), iter_raises=True))
        assert seen[0].request_digest == request_digest(_messages())
        assert seen[0].message_count == 2

    def test_a_non_list_request_that_cannot_be_walked_digests_to_the_sentinel(self):
        from fairlib.core.model_invocation import DIGEST_UNAVAILABLE

        class _Unwalkable:
            def __iter__(self):
                raise RuntimeError("hostile iter")

        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _Unwalkable())
        assert seen[0].request_digest == DIGEST_UNAVAILABLE
        assert seen[0].message_count == 0

    def test_a_reply_whose_usage_raises_reports_no_usage(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _messages(), reply=_RaisingUsageMessage.assistant("x"))
        assert seen[0].outcome is ModelInvocationOutcome.COMPLETED
        assert seen[0].usage is None

    def test_a_reply_whose_usage_shifts_between_reads_cannot_put_a_non_usage_on_the_event(
        self,
    ):
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, _messages(), reply=_ShiftingUsageMessage.assistant("x"))
        assert seen[0].usage is None or isinstance(seen[0].usage, Usage)
        assert not isinstance(seen[0].usage, str)

    def test_a_reply_whose_to_dict_raises_does_not_fail_the_call(self):
        bus = AgentEventBus()
        seen = _collect(bus)
        _run(bus, [_RaisingToDictMessage.user("hi")])
        assert len(seen) == 1

    def test_a_bus_whose_emit_raises_does_not_fail_the_call(self):
        _run(_RaisingBus(), _messages())

    @pytest.mark.parametrize(
        "messages, bus",
        [
            (
                _HostileList([Message.user("hi")], len_raises=True),
                AgentEventBus(),
            ),
            (
                _HostileList([Message.user("hi")], iter_raises=True),
                AgentEventBus(),
            ),
            ([_RaisingToDictMessage.user("hi")], AgentEventBus()),
            ([Message.user("hi")], _RaisingBus()),
        ],
    )
    def test_accounting_never_replaces_the_in_flight_error(self, messages, bus):
        with pytest.raises(DegradedResponse) as raised:
            _run(bus, messages, fail=True)
        assert raised.value.__context__ is None

    def test_a_bus_without_an_identity_is_refused_at_construction(self):
        with pytest.raises(ConfigurationError):
            ModelInvocation(AgentEventBus().emit, identity=None, messages=_messages())

    def test_no_bus_touches_nothing(self):
        class _Untouchable(list):
            def __iter__(self):
                raise AssertionError("must not iterate without a bus")

            def __len__(self) -> int:
                raise AssertionError("must not measure without a bus")

        with ModelInvocation(None, identity=None, messages=_Untouchable([])) as call:
            call.completed(_RaisingUsageMessage.assistant("ok"))


class TestIdentityBoundary:
    def test_a_description_whose_field_read_raises_is_a_configuration_error(self):
        class _Explosive(ModelDescription):
            def __getattribute__(self, name: str):
                if name in ("model_name", "provider"):
                    raise RuntimeError("hostile field")
                return super().__getattribute__(name)

        def _describe_explosive() -> ModelDescription:
            return _Explosive(
                adapter="Fake", model_name="m", provider="p", adapter_kwargs={}
            )

        with pytest.raises(ConfigurationError):
            resolve_model_identity(_describe_explosive)

    def test_a_model_whose_describe_config_attribute_raises_is_a_configuration_error(
        self,
    ):
        from fairlib.core.interfaces.llm import AbstractChatModel

        class _NoDescribe(AbstractChatModel):
            def __getattribute__(self, name: str):
                if name == "describe_config":
                    raise RuntimeError("hostile attribute")
                return super().__getattribute__(name)

            def invoke(self, messages, **kwargs):
                return Message.assistant("ok")

            async def ainvoke(self, messages, **kwargs):
                return self.invoke(messages)

            def stream(self, messages, **kwargs):
                yield self.invoke(messages)

            async def astream(self, messages, **kwargs):
                yield self.invoke(messages)

            def get_model_capabilities(self) -> ModelCapabilities:
                return ModelCapabilities(
                    streaming=False,
                    tool_calling=False,
                    vision=False,
                    max_context_window=None,
                    generation_options=frozenset(GENERATION_OPTION_NAMES),
                    tool_results=False,
                    max_stop_sequences=None,
                    guaranteed_concurrent_calls=None,
                )

            def describe_config(self) -> ModelDescription:
                return _describe()

        with pytest.raises(ConfigurationError):
            _NoDescribe().bind_event_bus(AgentEventBus())


def test_an_enum_in_metadata_digests_as_its_value():
    with_member = Message.user("hi", metadata={"reason": DoneReason.LENGTH})
    with_value = Message.user("hi", metadata={"reason": "length"})
    assert request_digest([with_member]) == request_digest([with_value])


class _RecordingBudget(CostBudget):
    """Records reserve, release and consume calls; reserves a fixed amount."""

    def __init__(self, reserve: float) -> None:
        super().__init__()
        self.reserve = reserve
        self.calls = []

    def reserve_before_model(self, llm, messages):
        self.calls.append(("reserve", self.reserve))
        return self.reserve

    def release_reservation(self, amount):
        self.calls.append(("release", amount))

    def consume_reservation(self, amount, usage):
        self.calls.append(("consume", amount))


def _held(budget, amount=2.0):
    return StreamBudgetHold(budget, amount, request_digest(_messages()))


class TestStreamBudgetHold:
    def test_the_first_claim_for_its_request_takes_the_amount(self):
        budget = object()
        hold = _held(budget)
        digest = request_digest(_messages())
        assert hold.claim(budget, digest) == 2.0
        assert hold.claimed is True
        assert hold.claim(budget, digest) is None
        assert hold.take() == 0.0

    def test_a_claim_on_another_budget_leaves_the_hold_alone(self):
        hold = _held(object())
        assert hold.claim(object(), request_digest(_messages())) is None
        assert hold.claimed is False
        assert hold.take() == 2.0

    def test_a_claim_for_another_request_leaves_the_hold_alone(self):
        budget = object()
        hold = _held(budget)
        other = request_digest([Message.user("something else")])
        assert hold.claim(budget, other) is None
        assert hold.claimed is False
        assert hold.take() == 2.0

    def test_an_unavailable_digest_never_claims(self):
        budget = object()
        hold = StreamBudgetHold(budget, 2.0, DIGEST_UNAVAILABLE)
        assert hold.claim(budget, DIGEST_UNAVAILABLE) is None
        assert hold.claimed is False

    def test_a_claim_after_take_finds_a_retired_hold(self):
        budget = object()
        hold = _held(budget)
        assert hold.take() == 2.0
        assert hold.owner is HoldOwner.RETIRED
        # The stream took its reservation back, so the call opened after it
        # reserves and is gated for itself rather than adopting nothing.
        assert hold.claim(budget, request_digest(_messages())) is None
        assert hold.claimed is False
        assert hold.owner is HoldOwner.RETIRED

    def test_a_zero_priced_reservation_is_still_the_streams_to_hand_over(self):
        budget = object()
        hold = StreamBudgetHold(budget, 0.0, request_digest(_messages()))
        assert hold.owner is HoldOwner.STREAM
        # Zero is an amount, not a refusal: the stream gated this request at
        # its own reserve and the claimant adopts that decision.
        assert hold.claim(budget, request_digest(_messages())) == 0.0
        assert hold.claimed is True
        assert hold.owner is HoldOwner.INVOCATION

    def test_a_take_after_a_claim_leaves_the_claimant_owning_the_call(self):
        budget = object()
        hold = _held(budget)
        assert hold.claim(budget, request_digest(_messages())) == 2.0
        assert hold.take() == 0.0
        assert hold.owner is HoldOwner.INVOCATION
        assert hold.claimed is True

    def test_a_second_take_yields_nothing(self):
        hold = _held(object())
        assert hold.take() == 2.0
        assert hold.take() == 0.0
        assert hold.owner is HoldOwner.RETIRED

    def test_a_retired_hold_never_claims_for_another_budget_or_request(self):
        budget = object()
        hold = _held(budget)
        hold.take()
        other = request_digest([Message.user("something else")])
        assert hold.claim(object(), request_digest(_messages())) is None
        assert hold.claim(budget, other) is None
        assert hold.claim(budget, DIGEST_UNAVAILABLE) is None
        assert hold.claimed is False

    def test_an_invocation_for_the_held_request_adopts_the_reservation(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = _held(budget)
        with stream_budget_scope(hold):
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        # No release frees the room and no second reservation is taken.
        assert budget.calls == [("consume", 2.0)]
        assert hold.claimed is True

    def test_an_invocation_with_a_bus_adopts_through_its_own_digest(self):
        budget = _RecordingBudget(reserve=1.0)
        with stream_budget_scope(_held(budget)):
            with ModelInvocation(
                AgentEventBus().emit,
                identity=_IDENTITY,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        assert budget.calls == [("consume", 2.0)]

    def test_an_invocation_for_another_request_reserves_for_itself(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = _held(budget)
        side = [Message.user("bookkeeping")]
        with stream_budget_scope(hold):
            with ModelInvocation(
                None,
                identity=None,
                messages=side,
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        assert budget.calls == [("reserve", 1.0), ("consume", 1.0)]
        assert hold.claimed is False
        assert hold.take() == 2.0

    def test_an_invocation_adopts_a_zero_priced_stream_reservation(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = StreamBudgetHold(budget, 0.0, request_digest(_messages()))
        with stream_budget_scope(hold):
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        # The stream already gated this request; the claimant neither
        # reserves nor is gated a second time.
        assert budget.calls == []
        assert hold.claimed is True

    def test_an_invocation_after_the_stream_took_its_hold_reserves_and_is_gated(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = _held(budget)
        with stream_budget_scope(hold):
            # The stream has taken its hold back when a late claimant comes.
            hold.take()
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        assert budget.calls == [("reserve", 1.0), ("consume", 1.0)]
        assert hold.claimed is False

    def test_a_zero_priced_hold_the_stream_took_back_still_gates_the_call(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = StreamBudgetHold(budget, 0.0, request_digest(_messages()))
        with stream_budget_scope(hold):
            hold.take()
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        # Nothing about a zero amount says the room is still held.
        assert budget.calls == [("reserve", 1.0), ("consume", 1.0)]
        assert hold.claimed is False

    def test_a_second_invocation_for_the_held_request_reserves_for_itself(self):
        budget = _RecordingBudget(reserve=1.0)
        hold = _held(budget)
        with stream_budget_scope(hold):
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
            with ModelInvocation(
                None,
                identity=None,
                messages=_messages(),
                budget=budget,
                llm=ChatModel(ScriptedAdapter([])),
            ):
                pass
        assert budget.calls == [("consume", 2.0), ("reserve", 1.0), ("consume", 1.0)]

    def test_the_scope_ends_with_its_with_block(self):
        budget = _RecordingBudget(reserve=1.0)
        with stream_budget_scope(_held(budget)):
            pass
        with ModelInvocation(
            None,
            identity=None,
            messages=_messages(),
            budget=budget,
            llm=ChatModel(ScriptedAdapter([])),
        ):
            pass
        assert budget.calls == [("reserve", 1.0), ("consume", 1.0)]


@pytest.mark.parametrize(
    "answer",
    ["1.0", True, float("inf"), float("nan"), object()],
    ids=["str", "bool", "inf", "nan", "object"],
)
def test_a_reservation_that_is_not_a_finite_number_is_refused(answer):
    """A budget that cannot say what it reserved stops the call; it is never read as zero."""
    budget = _RecordingBudget(reserve=answer)
    with pytest.raises(ConfigurationError, match="reserve_before_model"):
        with ModelInvocation(
            None,
            identity=None,
            messages=_messages(),
            budget=budget,
            llm=ChatModel(ScriptedAdapter([])),
        ):
            pass
    assert budget.calls == [("reserve", answer)]


@pytest.mark.parametrize(
    "answer", [None, 0, 0.0, -2.5], ids=["none", "0", "0.0", "neg"]
)
def test_a_reservation_of_nothing_reserves_nothing(answer):
    budget = _RecordingBudget(reserve=answer)
    with ModelInvocation(
        None,
        identity=None,
        messages=_messages(),
        budget=budget,
        llm=ChatModel(ScriptedAdapter([])),
    ):
        pass
    assert budget.calls == [("reserve", answer)]


class _RefusesTruthiness:
    """An answer whose own truth test cannot be asked."""

    def __bool__(self) -> bool:
        raise RuntimeError("truth test refused")


class _ClaimsToBeNothing:
    """An answer that is not a number and reports itself as false."""

    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize(
    "answer",
    [_RefusesTruthiness(), _ClaimsToBeNothing(), "", [], False],
    ids=["truth-test-raises", "claims-false", "empty-str", "empty-list", "false"],
)
def test_a_reservation_is_read_by_its_type_never_by_its_own_truth_test(answer):
    """Only None and a real zero reserve nothing; a falsy non-number is refused."""
    budget = _RecordingBudget(reserve=answer)
    with pytest.raises(ConfigurationError, match="reserve_before_model"):
        with ModelInvocation(
            None,
            identity=None,
            messages=_messages(),
            budget=budget,
            llm=ChatModel(ScriptedAdapter([])),
        ):
            pass


class _LiesInFloat(int):
    def __float__(self) -> float:
        return -999.0


class _ComparisonRefused(float):
    def __gt__(self, other: object) -> bool:
        raise RuntimeError("comparison refused")

    __lt__ = __ge__ = __le__ = __gt__


@pytest.mark.parametrize(
    ("answer", "expected"),
    [(_LiesInFloat(3), 3.0), (_ComparisonRefused(2.5), 2.5)],
    ids=["int-subclass-lies-in-float", "float-subclass-refuses-comparison"],
)
def test_a_subclass_reservation_is_held_as_the_plain_float_it_stores(answer, expected):
    """The amount fairlib holds and hands back is an exact float of the real value."""
    budget = _RecordingBudget(reserve=answer)
    with ModelInvocation(
        None,
        identity=None,
        messages=_messages(),
        budget=budget,
        llm=ChatModel(ScriptedAdapter([])),
    ):
        pass
    kind, amount = budget.calls[-1]
    assert kind == "consume"
    assert type(amount) is float
    assert amount == expected


class TestFanOut:
    """bind_event_bus adds a bus; unbind_event_bus removes one binding."""

    def _call(self, model):
        import asyncio

        asyncio.run(model.ainvoke(_messages()))

    def test_two_buses_each_hear_every_event_once(self):
        model = ChatModel(FakeAdapter("ok"))
        first, second = AgentEventBus(), AgentEventBus()
        seen_first, seen_second = _collect(first), _collect(second)
        model.bind_event_bus(first)
        model.bind_event_bus(second)
        self._call(model)
        assert (len(seen_first), len(seen_second)) == (1, 1)

    def test_a_bus_bound_twice_stays_bound_after_one_unbind_and_hears_once(self):
        model = ChatModel(FakeAdapter("ok"))
        bus = AgentEventBus()
        seen = _collect(bus)
        model.bind_event_bus(bus)
        model.bind_event_bus(bus)
        model.unbind_event_bus(bus)
        self._call(model)
        assert len(seen) == 1
        model.unbind_event_bus(bus)
        self._call(model)
        assert len(seen) == 1
        assert not model._observed()

    def test_unbinding_a_bus_never_bound_does_nothing(self):
        model = ChatModel(FakeAdapter("ok"))
        bus = AgentEventBus()
        seen = _collect(bus)
        model.bind_event_bus(bus)
        model.unbind_event_bus(AgentEventBus())
        self._call(model)
        assert len(seen) == 1

    def test_unbinding_the_last_bus_keeps_the_resolved_identity(self):
        model = ChatModel(FakeAdapter("ok"))
        bus = AgentEventBus()
        model.bind_event_bus(bus)
        identity = model._invocation_identity
        model.unbind_event_bus(bus)
        assert model._invocation_identity == identity

    def test_a_raising_bus_does_not_keep_the_event_from_the_others(self, caplog):
        model = ChatModel(FakeAdapter("ok"))

        class _Raising(AgentEventBus):
            def emit(self, event):
                raise RuntimeError("subscriber crashed")

        healthy = AgentEventBus()
        seen = _collect(healthy)
        model.bind_event_bus(_Raising())
        model.bind_event_bus(healthy)
        with caplog.at_level("WARNING"):
            self._call(model)
        assert len(seen) == 1
        assert "was not delivered" in caplog.text

    @pytest.mark.parametrize(
        "bus", [object(), "bus", type("_EmitNotCallable", (), {"emit": 3})()]
    )
    def test_a_bus_without_a_callable_emit_is_refused_at_binding(self, bus):
        from fairlib.core.errors import ConfigurationError

        model = ChatModel(FakeAdapter("ok"))
        with pytest.raises(ConfigurationError, match="needs a callable emit"):
            model.bind_event_bus(bus)
        assert not model._observed()

    def test_binds_and_unbinds_from_many_threads_keep_every_count(self):
        import threading

        model = ChatModel(FakeAdapter("ok"))
        bus = AgentEventBus()
        start = threading.Barrier(8)

        def churn():
            start.wait()
            for _ in range(200):
                model.bind_event_bus(bus)
                model.unbind_event_bus(bus)

        threads = [threading.Thread(target=churn) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not model._observed()
        model.bind_event_bus(bus)
        seen = _collect(bus)
        self._call(model)
        assert len(seen) == 1


class _Interrupt(BaseException):
    """A BaseException the fail-soft settle does not catch."""


class _InterruptingBudget(CostBudget):
    def consume_reservation(self, reserved_usd, usage) -> None:
        raise _Interrupt("settle interrupted")


def test_a_sync_exit_whose_accounting_raises_still_publishes_its_event():
    bus = AgentEventBus()
    seen = _collect(bus)

    class _Estimator(FakeAdapter):
        def estimate_token_count(self, text: str) -> int:
            return 4

    from fairlib.core.budget import CostRates

    budget = _InterruptingBudget(
        session_usd_ceiling=10.0, rates=CostRates(usd_per_prompt_token=0.001)
    )
    with pytest.raises(_Interrupt):
        with ModelInvocation(
            bus.emit,
            identity=_IDENTITY,
            messages=_messages(),
            budget=budget,
            llm=ChatModel(_Estimator()),
        ) as call:
            call.completed(Message.assistant("ok"))
    assert len(seen) == 1
    assert seen[0].outcome is ModelInvocationOutcome.COMPLETED
