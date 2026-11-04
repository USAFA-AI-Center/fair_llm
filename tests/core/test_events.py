# <NOT_REVIEWED>
"""Tests for fairlib.core.events — the typed event payloads.

The MemorySummarizedEvent dataclass is the canonical observability hook for
SummarizingMemory. The full event-bus on SimpleAgent routes this
same payload through a generic subscription API.
"""

import dataclasses

import pytest

from fairlib.core.events import (
    MemorySummarizedEvent,
    ResponseRepeatEvent,
    ScheduledGroup,
    SummarizationReason,
    ToolBatchScheduledEvent,
    Verdict,
)
from fairlib.core.message import (
    Message,
    TextBlock,
)
from fairlib.core.types import SideEffect


def _msg(role="user", content="x", importance="normal"):
    return Message(role=role, content=(TextBlock(content),), importance=importance)


class TestToolBatchScheduledEvent:
    """ToolBatchScheduledEvent makes the batch scheduling decision observable."""

    def test_construction_carries_groups(self):
        event = ToolBatchScheduledEvent(
            batch_size=3,
            max_parallel_tools=8,
            groups=(
                ScheduledGroup(
                    side_effect=SideEffect.READ_ONLY,
                    parallel=True,
                    tool_names=("a", "b"),
                ),
                ScheduledGroup(
                    side_effect=SideEffect.MUTATING,
                    parallel=False,
                    tool_names=("c",),
                ),
            ),
        )
        assert event.batch_size == 3
        assert event.groups[0].parallel is True
        assert event.groups[1].tool_names == ("c",)

    def test_event_is_frozen(self):
        event = ToolBatchScheduledEvent(batch_size=0, max_parallel_tools=1, groups=())
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.batch_size = 5  # type: ignore[misc]

    def test_group_is_frozen(self):
        group = ScheduledGroup(
            side_effect=SideEffect.READ_ONLY, parallel=True, tool_names=("a",)
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            group.parallel = False  # type: ignore[misc]


class TestMemorySummarizedEventConstruction:
    """B1: dataclass constructs with required fields."""

    def test_minimal_construction(self):
        event = MemorySummarizedEvent(
            dropped=(_msg(content="dropped-1"),),
            kept=(_msg(content="kept-1"),),
            summary=Message.system("summary text"),
        )
        assert len(event.dropped) == 1
        assert len(event.kept) == 1
        assert event.summary.text == "summary text"

    def test_default_reason_is_max_history_length_exceeded(self):
        event = MemorySummarizedEvent(
            dropped=(),
            kept=(),
            summary=Message.system("s"),
        )
        assert event.reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED

    def test_explicit_reason_is_preserved(self):
        event = MemorySummarizedEvent(
            dropped=(),
            kept=(),
            summary=Message.system("s"),
            reason=SummarizationReason.ADAPTER_FAILURE_FALLBACK,
        )
        assert event.reason is SummarizationReason.ADAPTER_FAILURE_FALLBACK


class TestMemorySummarizedEventImmutability:
    """B2: the event is frozen so subscribers cannot mutate shared state."""

    def test_event_is_frozen(self):
        event = MemorySummarizedEvent(
            dropped=(_msg(),),
            kept=(_msg(),),
            summary=Message.system("s"),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.reason = "tampered"  # type: ignore[misc]

    def test_dropped_is_tuple_not_list(self):
        # tuples are immutable — subscribers cannot append to or reorder
        # the dropped/kept slices a memory implementation handed them.
        event = MemorySummarizedEvent(
            dropped=(_msg(),),
            kept=(),
            summary=Message.system("s"),
        )
        assert isinstance(event.dropped, tuple)

    def test_kept_is_tuple_not_list(self):
        event = MemorySummarizedEvent(
            dropped=(),
            kept=(_msg(),),
            summary=Message.system("s"),
        )
        assert isinstance(event.kept, tuple)


class TestMemorySummarizedEventPayload:
    """B3: dropped/kept hold Message instances; summary is a Message."""

    def test_payload_contents_round_trip(self):
        d1 = _msg(content="dropped-1")
        d2 = _msg(content="dropped-2")
        k1 = _msg(content="kept-1")
        s = Message.system("summary of d1 and d2")

        event = MemorySummarizedEvent(
            dropped=(d1, d2),
            kept=(k1,),
            summary=s,
        )

        assert event.dropped == (d1, d2)
        assert event.kept == (k1,)
        assert event.summary is s

    def test_dropped_can_be_empty(self):
        # Edge case: a future memory implementation might fire the event
        # to signal compression even when nothing was structurally dropped
        # (e.g., a placeholder summary on adapter failure).
        event = MemorySummarizedEvent(
            dropped=(),
            kept=(_msg(),),
            summary=Message.system("<summary unavailable>"),
            reason=SummarizationReason.ADAPTER_FAILURE_FALLBACK,
        )
        assert event.dropped == ()


class TestMemorySummarizedEventPublicAPI:
    """B4: the event is exported from fairlib top-level for ergonomic import.

    The pattern matches how the typed errors (FairlibError, AdapterError, etc.)
    are exposed — the addition has to be reflected in fairlib/__init__.py
    __all__ and the eager-import block.
    """

    def test_event_importable_from_fairlib_top_level(self):
        from fairlib import MemorySummarizedEvent as Exported

        assert Exported is MemorySummarizedEvent


class TestVerdictConstruction:
    """V1: Verdict is constructed via factory classmethods.

    Direct construction is supported but the factories are the recommended
    consumer surface — they read like prose at the call site and document
    the contract.
    """

    def test_approve_factory(self):
        v = Verdict.approve()
        assert v.approved is True
        assert v.feedback == ""

    def test_reject_factory_with_feedback(self):
        v = Verdict.reject("contains the answer literally")
        assert v.approved is False
        assert v.feedback == "contains the answer literally"

    def test_reject_factory_with_no_feedback_is_allowed(self):
        # User decision Q1: empty feedback is allowed; providing one is
        # recommended but not required.
        v = Verdict.reject()
        assert v.approved is False
        assert v.feedback == ""

    def test_reject_factory_with_explicit_empty_string_is_allowed(self):
        v = Verdict.reject("")
        assert v.approved is False
        assert v.feedback == ""

    def test_direct_constructor_is_available(self):
        v = Verdict(approved=True, feedback="")
        assert v.approved is True


class TestVerdictImmutability:
    """V2: Verdict is frozen — once a validator returns one, no caller can
    flip approved or rewrite feedback through that instance.
    """

    def test_verdict_is_frozen(self):
        v = Verdict.approve()
        with pytest.raises(dataclasses.FrozenInstanceError):
            v.approved = False  # type: ignore[misc]

    def test_feedback_is_frozen(self):
        v = Verdict.reject("bad")
        with pytest.raises(dataclasses.FrozenInstanceError):
            v.feedback = "different"  # type: ignore[misc]


class TestVerdictEqualityAndMatch:
    """V3: equality is by value (free from @dataclass) and the dataclass
    is shaped so Python's match-statement can pattern-match it.
    """

    def test_equal_verdicts_compare_equal(self):
        assert Verdict.approve() == Verdict.approve()
        assert Verdict.reject("x") == Verdict.reject("x")

    def test_different_feedback_compares_unequal(self):
        assert Verdict.reject("x") != Verdict.reject("y")

    def test_approve_and_reject_compare_unequal(self):
        assert Verdict.approve() != Verdict.reject("")

    def test_match_statement_matches_on_attribute(self):
        # Python's `match` matches dataclass attributes by name; the
        # boolean discriminator gives consumer code a readable shape:
        #     match validator_result:
        #         case Verdict(approved=True): ...
        #         case Verdict(approved=False, feedback=fb): ...
        v = Verdict.reject("contains the answer")
        match v:
            case Verdict(approved=False, feedback=fb):
                assert fb == "contains the answer"
            case _:
                pytest.fail("match statement did not bind feedback")


class TestVerdictPublicAPI:
    """V4: Verdict is exported at the fairlib top level."""

    def test_verdict_importable_from_fairlib_top_level(self):
        from fairlib import Verdict as Exported

        assert Exported is Verdict


class TestResponseRepeatEventConstruction:
    """R1: ResponseRepeatEvent constructs with required fields."""

    def test_minimal_construction(self):
        event = ResponseRepeatEvent(
            previous="response one",
            current="response one nearly",
            similarity=0.97,
            threshold=0.95,
            attempt=2,
        )
        assert event.previous == "response one"
        assert event.current == "response one nearly"
        assert event.similarity == 0.97
        assert event.threshold == 0.95
        assert event.attempt == 2


class TestResponseRepeatEventImmutability:
    """R2: frozen so a subscriber cannot mutate fields and corrupt later
    reads of the same captured event.
    """

    def test_event_is_frozen(self):
        event = ResponseRepeatEvent(
            previous="a",
            current="a",
            similarity=1.0,
            threshold=0.95,
            attempt=2,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.previous = "TAMPERED"  # type: ignore[misc]


class TestResponseRepeatEventPublicAPI:
    """R3: exported from fairlib top-level."""

    def test_response_repeat_event_importable_from_fairlib_top_level(self):
        from fairlib import ResponseRepeatEvent as Exported

        assert Exported is ResponseRepeatEvent


class TestToolCallEventStepAndCallIndex:
    """step is the agent loop step on every emission (None on a
    direct executor drive) and call_index is the position within the turn's
    batch. call_index is required so no emitter can silently omit it.
    """

    def test_pre_event_requires_call_index(self):
        from fairlib.core.events import ToolCallPreEvent

        with pytest.raises(TypeError):
            ToolCallPreEvent(
                run_id="run-0", call_id="call-0", step=0, tool_name="t", tool_input="x"
            )

    def test_post_event_requires_call_index(self):
        from fairlib.core.events import ToolCallPostEvent

        with pytest.raises(TypeError):
            ToolCallPostEvent(
                run_id="run-0",
                call_id="call-0",
                step=0,
                tool_name="t",
                tool_input="x",
                succeeded=True,
                observation="obs",
            )

    def test_step_accepts_none_for_direct_drives(self):
        from fairlib.core.events import ToolCallPostEvent, ToolCallPreEvent
        from fairlib.core.types import TextResult

        pre = ToolCallPreEvent(
            run_id="run-0",
            call_id="call-0",
            step=None,
            tool_name="t",
            tool_input="x",
            call_index=2,
        )
        post = ToolCallPostEvent(
            run_id="run-0",
            call_id="call-0",
            step=None,
            tool_name="t",
            tool_input="x",
            succeeded=True,
            observation="obs",
            call_index=2,
            output=TextResult(result="obs"),
        )
        assert pre.step is None and pre.call_index == 2
        assert post.step is None and post.call_index == 2
        assert post.error is None

    def test_batch_scheduled_event_step_defaults_to_none(self):
        event = ToolBatchScheduledEvent(
            batch_size=1,
            max_parallel_tools=8,
            groups=(
                ScheduledGroup(
                    side_effect=SideEffect.READ_ONLY,
                    parallel=False,
                    tool_names=("t",),
                ),
            ),
        )
        assert event.step is None


class TestModelInvocationEventConstruction:
    def test_fields(self):
        from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome
        from fairlib.core.message import Usage

        event = ModelInvocationEvent(
            model_name="m",
            provider="p",
            duration_ms=1.5,
            outcome=ModelInvocationOutcome.FAILED,
            request_digest="00" * 16,
            message_count=1,
            usage=None,
            error_type="DegradedResponse",
        )
        assert event.outcome is ModelInvocationOutcome.FAILED
        assert event.error_type == "DegradedResponse"
        assert event.usage is None
        assert (
            ModelInvocationEvent(
                model_name="m",
                provider="p",
                duration_ms=0.0,
                outcome=ModelInvocationOutcome.COMPLETED,
                request_digest="00" * 16,
                message_count=1,
                usage=Usage(prompt_tokens=1),
            ).usage.prompt_tokens
            == 1
        )


class TestModelInvocationEventImmutability:
    def test_frozen(self):
        from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome

        event = ModelInvocationEvent(
            model_name="m",
            provider="p",
            duration_ms=1.5,
            outcome=ModelInvocationOutcome.COMPLETED,
            request_digest="00" * 16,
            message_count=1,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.model_name = "TAMPERED"


class TestModelInvocationEventPublicAPI:
    def test_exported_from_the_package(self):
        """The event and its outcome enum are eager exports in fairlib.__all__."""
        from fairlib import ModelInvocationEvent as Exported
        from fairlib import ModelInvocationOutcome as ExportedOutcome
        from fairlib.core.events import ModelInvocationEvent, ModelInvocationOutcome

        assert Exported is ModelInvocationEvent
        assert ExportedOutcome is ModelInvocationOutcome


class TestModelStreamEndEventUsage:
    def test_usage_defaults_to_none_and_carries_a_record(self):
        from fairlib.core.events import (
            ModelStreamEndEvent,
            StreamFinishReason,
            StreamSource,
        )
        from fairlib.core.message import Usage

        bare = ModelStreamEndEvent(
            stream_id=1,
            source=StreamSource.PLANNER,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=1,
            total_chars=3,
        )
        assert bare.usage is None
        full = ModelStreamEndEvent(
            stream_id=1,
            source=StreamSource.PLANNER,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=1,
            total_chars=3,
            usage=Usage(completion_tokens=2),
        )
        assert full.usage.completion_tokens == 2


def _bounded_run_event(**overrides):
    from fairlib.core.events import BoundedRunEvent
    from fairlib.core.sandbox import ComputeBounds, IsolationLevel

    fields = {
        "entry_point": "fairlib.modules.security.sandbox_selftest:echo",
        "required": IsolationLevel.BOUNDED,
        "achieved": IsolationLevel.BOUNDED,
        "bounds": ComputeBounds(wall_seconds=10),
        "outcome": BoundedRunEvent.Outcome.COMPLETED,
        "duration_seconds": 0.5,
    }
    fields.update(overrides)
    produced = (BoundedRunEvent.Outcome.COMPLETED, BoundedRunEvent.Outcome.RAISED)
    if "achieved" not in overrides and fields["outcome"] not in produced:
        # A run that produced no result names no achieved level.
        fields["achieved"] = None
    return BoundedRunEvent(**fields)


class TestBoundedRunEvent:
    def test_is_a_frozen_fairlib_event(self):
        from fairlib.core.events import BoundedRunEvent, FairlibEvent

        event = _bounded_run_event()
        assert isinstance(event, FairlibEvent)
        assert dataclasses.is_dataclass(BoundedRunEvent)
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.entry_point = "TAMPERED"

    def test_outcome_is_a_nested_plain_enum(self):
        import enum

        from fairlib.core.events import BoundedRunEvent

        outcome = BoundedRunEvent.Outcome
        assert issubclass(outcome, enum.Enum)
        assert not issubclass(outcome, str)
        assert {member.name: member.value for member in outcome} == {
            "COMPLETED": "completed",
            "RAISED": "raised",
            "BOUND_TRIPPED": "bound_tripped",
            "REFUSED": "refused",
            "FAILED": "failed",
        }
        assert [item.name for item in dataclasses.fields(BoundedRunEvent)] == [
            "entry_point",
            "required",
            "achieved",
            "bounds",
            "outcome",
            "duration_seconds",
            "bound",
            "tool_name",
        ]

    def test_bound_defaults_to_none_and_names_a_tripped_bound(self):
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import Bound, ComputeBounds, IsolationLevel

        assert _bounded_run_event().bound is None
        tripped = _bounded_run_event(
            outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED,
            bound=Bound.WALL,
            duration_seconds=10.2,
        )
        assert tripped.outcome is BoundedRunEvent.Outcome.BOUND_TRIPPED
        assert tripped.bound is Bound.WALL
        assert tripped.required is IsolationLevel.BOUNDED
        assert tripped.bounds == ComputeBounds(wall_seconds=10)
        assert tripped.duration_seconds == 10.2

    def test_a_tripped_outcome_without_its_bound_is_refused(self):
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.events import BoundedRunEvent

        with pytest.raises(ConfigurationError, match="BOUND_TRIPPED"):
            _bounded_run_event(outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED)

    @pytest.mark.parametrize("outcome", ["COMPLETED", "RAISED", "REFUSED", "FAILED"])
    def test_a_bound_on_any_other_outcome_is_refused(self, outcome):
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import Bound

        with pytest.raises(ConfigurationError, match="only BOUND_TRIPPED"):
            _bounded_run_event(
                outcome=BoundedRunEvent.Outcome[outcome], bound=Bound.MEMORY
            )

    def test_the_matching_pairs_construct(self):
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import Bound

        tripped = _bounded_run_event(
            outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED, bound=Bound.CPU
        )
        assert tripped.bound is Bound.CPU
        completed = _bounded_run_event(outcome=BoundedRunEvent.Outcome.COMPLETED)
        assert completed.bound is None

    def test_exported_from_the_package(self):
        import fairlib
        import fairlib.core.events as events_mod
        from fairlib import BoundedRunEvent as Exported

        assert Exported is events_mod.BoundedRunEvent
        assert "BoundedRunEvent" in fairlib.__all__
        assert "BoundedRunEvent" in events_mod.__all__

    def test_reaches_a_bus_subscriber(self):
        from fairlib.core.event_bus import AgentEventBus
        from fairlib.core.events import BoundedRunEvent

        seen = []
        bus = AgentEventBus()
        bus.subscribe(BoundedRunEvent, seen.append)
        event = _bounded_run_event()
        bus.emit(event)
        assert seen == [event]


class TestBoundedRunEventToolName:
    def _event(self, **overrides):
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import ComputeBounds, IsolationLevel

        fields = dict(
            entry_point="pkg.mod:fn",
            required=IsolationLevel.BOUNDED,
            achieved=IsolationLevel.BOUNDED,
            bounds=ComputeBounds(),
            outcome=BoundedRunEvent.Outcome.COMPLETED,
            duration_seconds=0.1,
        )
        fields.update(overrides)
        return BoundedRunEvent(**fields)

    def test_tool_name_defaults_to_none(self) -> None:
        assert self._event().tool_name is None

    def test_tool_name_carries_the_dispatching_tool(self) -> None:
        assert self._event(tool_name="calculus").tool_name == "calculus"

    @pytest.mark.parametrize("bad", [3, b"t", ["t"]])
    def test_a_tool_name_that_is_not_text_is_refused(self, bad: object) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="tool_name"):
            self._event(tool_name=bad)


class TestBoundedRunEventLevels:
    """The event names the level the run required and the level the child reached."""

    def test_the_required_and_achieved_levels_are_carried(self) -> None:
        from fairlib.core.sandbox import IsolationLevel

        event = _bounded_run_event(
            required=IsolationLevel.BOUNDED, achieved=IsolationLevel.ISOLATED
        )
        assert event.required is IsolationLevel.BOUNDED
        assert event.achieved is IsolationLevel.ISOLATED

    @pytest.mark.parametrize("outcome", ["BOUND_TRIPPED", "REFUSED", "FAILED"])
    def test_a_run_without_a_handshake_carries_no_achieved_level(
        self, outcome: str
    ) -> None:
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import Bound

        bound = Bound.WALL if outcome == "BOUND_TRIPPED" else None
        event = _bounded_run_event(
            outcome=BoundedRunEvent.Outcome[outcome], achieved=None, bound=bound
        )
        assert event.achieved is None

    @pytest.mark.parametrize("outcome", ["COMPLETED", "RAISED"])
    def test_a_run_that_reached_its_entry_point_names_its_achieved_level(
        self, outcome: str
    ) -> None:
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.events import BoundedRunEvent

        with pytest.raises(ConfigurationError, match="achieved"):
            _bounded_run_event(outcome=BoundedRunEvent.Outcome[outcome], achieved=None)

    @pytest.mark.parametrize("outcome", ["BOUND_TRIPPED", "REFUSED", "FAILED"])
    def test_a_run_without_a_result_is_refused_an_achieved_level(
        self, outcome: str
    ) -> None:
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.events import BoundedRunEvent
        from fairlib.core.sandbox import Bound, IsolationLevel

        bound = Bound.WALL if outcome == "BOUND_TRIPPED" else None
        with pytest.raises(ConfigurationError, match="no achieved level"):
            _bounded_run_event(
                outcome=BoundedRunEvent.Outcome[outcome],
                achieved=IsolationLevel.BOUNDED,
                bound=bound,
            )

    @pytest.mark.parametrize("outcome", ["completed", None, 1])
    def test_an_outcome_that_is_not_an_outcome_member_is_refused(
        self, outcome: object
    ) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="outcome"):
            _bounded_run_event(outcome=outcome)

    @pytest.mark.parametrize("bounds", [None, {"wall_seconds": 10}, 10])
    def test_bounds_that_are_not_compute_bounds_are_refused(
        self, bounds: object
    ) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ComputeBounds"):
            _bounded_run_event(bounds=bounds)

    def test_an_achieved_level_that_does_not_satisfy_the_required_one_is_refused(
        self,
    ) -> None:
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.sandbox import IsolationLevel

        with pytest.raises(ConfigurationError, match="satisfy"):
            _bounded_run_event(
                required=IsolationLevel.ISOLATED, achieved=IsolationLevel.BOUNDED
            )

    @pytest.mark.parametrize("field", ["required", "achieved"])
    @pytest.mark.parametrize("bad", ["bounded", 1])
    def test_a_level_that_is_not_an_isolation_level_is_refused(
        self, field: str, bad: object
    ) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match=field):
            _bounded_run_event(**{field: bad})

    def test_required_is_never_optional(self) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="required"):
            _bounded_run_event(required=None)


def test_every_event_class_is_in_the_events_module_all() -> None:
    """events.__all__ names every FairlibEvent subclass the module defines."""
    import inspect

    import fairlib.core.events as events_mod

    defined = {
        name
        for name, value in vars(events_mod).items()
        if inspect.isclass(value)
        and issubclass(value, events_mod.FairlibEvent)
        and value.__module__ == events_mod.__name__
    }
    assert "ToolCallRetryEvent" in defined
    assert defined - set(events_mod.__all__) == set()


class TestModelRequestEvent:
    """The request's provider-side role sequence, published before it is sent."""

    def test_construction_defaults_and_immutability(self) -> None:
        from fairlib.core.events import ModelRequestEvent

        event = ModelRequestEvent(
            model_name="m",
            provider="p",
            request_digest="abc",
            roles=("system", "user"),
        )
        assert event.rendered is None
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.roles = ("user",)  # type: ignore[misc]

    def test_is_exported_from_events_and_fairlib(self) -> None:
        import fairlib
        import fairlib.core.events as events_mod

        assert "ModelRequestEvent" in events_mod.__all__
        assert "ModelRequestEvent" in fairlib.__all__
        assert fairlib.ModelRequestEvent is events_mod.ModelRequestEvent

    def test_rendered_prompt_cap_defaults_to_unlimited(self) -> None:
        from fairlib.core.config_schemas import MalLimits

        assert MalLimits().max_rendered_prompt_chars == 0


class TestChatTemplateFallbackEvent:
    """The plain-transcript fallback of a local model, observable and typed."""

    def test_construction_and_immutability(self) -> None:
        from fairlib.core.events import (
            ChatTemplateFallbackEvent,
            ChatTemplateFallbackReason,
        )

        event = ChatTemplateFallbackEvent(
            model_name="m",
            provider="huggingface",
            request_digest="abc",
            reason=ChatTemplateFallbackReason.NO_CHAT_TEMPLATE,
        )
        assert event.reason.value == "no_chat_template"
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.reason = None  # type: ignore[misc,assignment]

    def test_the_reason_is_a_closed_enum_of_one_member(self) -> None:
        from fairlib.core.events import ChatTemplateFallbackReason

        assert [m.name for m in ChatTemplateFallbackReason] == ["NO_CHAT_TEMPLATE"]

    def test_both_are_exported_from_events_and_fairlib(self) -> None:
        import fairlib
        import fairlib.core.events as events_mod

        for name in ("ChatTemplateFallbackEvent", "ChatTemplateFallbackReason"):
            assert name in events_mod.__all__
            assert name in fairlib.__all__
            assert getattr(fairlib, name) is getattr(events_mod, name)

    def test_the_run_trace_records_it(self) -> None:
        from fairlib.core.events import ChatTemplateFallbackEvent
        from fairlib.core.trace import _TRACE_EVENT_TYPES

        assert ChatTemplateFallbackEvent in _TRACE_EVENT_TYPES


class TestStreamEventIdentityFields:
    def test_the_identity_fields_are_appended_and_default_to_none(self) -> None:
        from fairlib.core.events import (
            ModelStreamEndEvent,
            ModelStreamStartEvent,
            StreamFinishReason,
            StreamSource,
        )

        start = ModelStreamStartEvent(stream_id=1, source=StreamSource.PLANNER)
        end = ModelStreamEndEvent(
            stream_id=1,
            source=StreamSource.PLANNER,
            finish_reason=StreamFinishReason.COMPLETED,
            chunk_count=0,
            total_chars=0,
        )
        for event in (start, end):
            assert (event.model_name, event.provider, event.request_digest) == (
                None,
                None,
                None,
            )
        names = [f.name for f in dataclasses.fields(ModelStreamEndEvent)]
        assert names[-3:] == ["model_name", "provider", "request_digest"]


class TestToolCallPostEventOutput:
    """The post event carries the call's typed output, paired with succeeded."""

    def _post(self, **overrides):
        from fairlib.core.events import ToolCallPostEvent

        fields = dict(
            run_id="run-0",
            call_id="call-0",
            step=0,
            tool_name="t",
            tool_input="x",
            succeeded=True,
            observation="obs",
            call_index=0,
        )
        fields.update(overrides)
        return ToolCallPostEvent(**fields)

    def test_a_succeeded_event_carries_its_tool_output(self) -> None:
        from fairlib.core.types import TextResult

        output = TextResult(result="obs")
        assert self._post(output=output).output is output

    def test_a_failed_event_defaults_to_no_output(self) -> None:
        assert self._post(succeeded=False).output is None

    def test_a_succeeded_event_without_an_output_is_refused(self) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="succeeded"):
            self._post()

    def test_a_failed_event_with_an_output_is_refused(self) -> None:
        from fairlib.core.errors import ConfigurationError
        from fairlib.core.types import TextResult

        with pytest.raises(ConfigurationError, match="failed"):
            self._post(succeeded=False, output=TextResult(result="obs"))

    @pytest.mark.parametrize("value", ["obs", {"result": "obs"}, Message.user("x")])
    def test_an_output_that_is_not_a_tool_output_is_refused(self, value) -> None:
        from fairlib.core.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ToolOutput"):
            self._post(output=value)

    def test_the_output_is_the_last_field(self) -> None:
        from fairlib.core.events import ToolCallPostEvent

        names = [f.name for f in dataclasses.fields(ToolCallPostEvent)]
        assert names[-1] == "output"


@pytest.mark.parametrize(
    "name", ["ActionVerificationEvent", "ObservationWithheldEvent"]
)
def test_a_screened_calls_event_names_it_by_a_required_str_id(name: str) -> None:
    """Every call the agent screens holds an id, so these events require one."""
    import typing

    from fairlib.core import events

    event_type = getattr(events, name)
    (field,) = [f for f in dataclasses.fields(event_type) if f.name == "call_id"]
    assert typing.get_type_hints(event_type)["call_id"] is str
    assert field.default is dataclasses.MISSING


@pytest.mark.parametrize(
    "name", ["ToolCallPreEvent", "ToolCallPostEvent", "ToolCallRetryEvent"]
)
def test_a_tool_event_names_its_run_and_its_call_by_required_str_ids(
    name: str,
) -> None:
    """A subscriber on a shared bus joins pre, retry and post on these two ids."""
    import typing

    from fairlib.core import events

    event_type = getattr(events, name)
    hints = typing.get_type_hints(event_type)
    by_name = {f.name: f for f in dataclasses.fields(event_type)}
    for field_name in ("run_id", "call_id"):
        assert hints[field_name] is str
        assert by_name[field_name].default is dataclasses.MISSING
