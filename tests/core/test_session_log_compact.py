# tests/core/test_session_log_compact.py
"""SessionLog.compact: one change a Compactor asks for, recorded as one Range, or nothing."""

import asyncio
import time
from dataclasses import fields, replace
from typing import Callable, List, Optional

import pytest

import fairlib
from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core import events as core_events
from fairlib.core import session_log as session_log_module
from fairlib.core.errors import ConfigurationError, PositionConflict
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    CompactionFailedEvent,
    FairlibEvent,
    MemorySummarizedEvent,
)
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import Message, Provenance, ToolCallBlock, ToolResultBlock
from fairlib.core.session_log import SessionLog, TranscriptView, ViewGroup
from fairlib.core.session_records import Commit, Compaction, Range
from fairlib.core.trace import _TRACE_EVENT_TYPES
from fairlib.core.types import Taint
from tests.core.log_view import BLOCKS, observation_of, step_of


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _call(call_id: str) -> Message:
    return Message("assistant", (ToolCallBlock(call_id, "f", {}),))


def _step(call_id: str) -> Commit:
    return step_of("", call_id)


def _observation(call_id: str, taint: Taint = Taint.CLEAN) -> Commit:
    return observation_of(call_id, taint=taint)


def _correction(text: str) -> Commit:
    return Commit("correction", Message.user(text, provenance=Provenance.CORRECTION))


def _summary(text: str = "summary") -> Message:
    return Message.assistant(text, provenance=Provenance.SUMMARY)


class _Fixed(Compactor):
    """Returns what decide makes of the view, under the id it was given."""

    def __init__(
        self,
        decide: Callable[[TranscriptView], Optional[Compaction]],
        name: str = "fixed",
    ) -> None:
        self._decide = decide
        self._name = name

    @property
    def id(self) -> str:
        return self._name

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        return self._decide(view)


def _span(start: int, stop: int, *messages: Message, cause: str = "compaction"):
    return _Fixed(lambda view: Compaction(start, stop, messages, cause))  # pyright: ignore[reportArgumentType]


async def _bound_log() -> tuple:
    log = SessionLog()
    bus = AgentEventBus()
    seen: List[FairlibEvent] = []
    bus.subscribe_all(seen.append)
    log.bind_event_bus(bus)
    return log, seen


async def _three_steps(log: SessionLog) -> None:
    """A request, then three settled steps: four groups, the first the request."""
    await log.append([_user("question")])
    for call_id in ("c1", "c2", "c3"):
        await log.append([_step(call_id), _observation(call_id)])


async def _bound_store_log(store: MinimalSessionStore) -> tuple:
    log = await SessionLog.open(store, "s")
    bus = AgentEventBus()
    seen: List[FairlibEvent] = []
    bus.subscribe_all(seen.append)
    log.bind_event_bus(bus)
    return log, seen


def _failures(seen: List[FairlibEvent]) -> List[CompactionFailedEvent]:
    return [event for event in seen if isinstance(event, CompactionFailedEvent)]


class TestTheContract:
    def test_id_and_compact_are_abstract_and_bind_event_bus_is_optional(self) -> None:
        assert Compactor.__abstractmethods__ == frozenset({"id", "compact"})
        assert asyncio.iscoroutinefunction(Compactor.compact)
        assert _span(0, 0).bind_event_bus(AgentEventBus()) is None

    def test_compact_on_the_log_is_async(self) -> None:
        assert asyncio.iscoroutinefunction(SessionLog.compact)

    def test_a_compaction_holds_a_span_of_groups_and_its_replacement(self) -> None:
        message = Message.user("x")
        compaction = Compaction(1, 3, [message])  # pyright: ignore[reportArgumentType]
        assert compaction.messages == (message,)
        assert compaction.messages[0] is message
        assert compaction.cause == "compaction"

    @pytest.mark.parametrize(
        "start, stop, messages, cause",
        [
            (-1, 2, (), "compaction"),
            (2, 1, (), "compaction"),
            (0, True, (), "compaction"),
            (0, 1, ("text",), "compaction"),
            (0, 1, "text", "compaction"),
            (0, 1, (), "summarized"),
        ],
    )
    def test_a_compaction_refuses_what_is_not_a_span_or_messages(
        self, start: object, stop: object, messages: object, cause: object
    ) -> None:
        with pytest.raises(ConfigurationError):
            Compaction(start, stop, messages, cause)  # pyright: ignore[reportArgumentType]

    def test_a_compaction_refuses_the_retired_re_ground_cause(self) -> None:
        with pytest.raises(ConfigurationError, match="cause"):
            Compaction(0, 1, (), "re-ground")  # pyright: ignore[reportArgumentType]

    def test_the_names_are_exported_from_the_root(self) -> None:
        assert fairlib.Compactor is Compactor
        assert fairlib.Compaction is Compaction
        assert fairlib.ViewGroup is ViewGroup
        assert fairlib.CompactionFailedEvent is CompactionFailedEvent
        assert "SummarizationReason" not in fairlib.__all__
        assert not hasattr(core_events, "SummarizationReason")

    def test_the_summary_event_names_the_compactor_and_the_change(self) -> None:
        assert [field.name for field in fields(MemorySummarizedEvent)] == [
            "compactor_id",
            "cause",
            "dropped",
            "messages",
        ]
        assert [field.name for field in fields(CompactionFailedEvent)] == [
            "compactor_id",
            "error_type",
            "reason",
        ]

    def test_both_compaction_events_are_traced(self) -> None:
        assert MemorySummarizedEvent in _TRACE_EVENT_TYPES
        assert CompactionFailedEvent in _TRACE_EVENT_TYPES


class TestTheGroups:
    @pytest.mark.asyncio
    async def test_an_empty_view_has_no_groups(self) -> None:
        assert TranscriptView(SessionLog(), BLOCKS).groups == ()

    @pytest.mark.asyncio
    async def test_each_group_holds_its_messages_and_the_request_is_marked(
        self,
    ) -> None:
        log = SessionLog()
        await _three_steps(log)
        groups = TranscriptView(log, BLOCKS).groups
        assert [len(group.messages) for group in groups] == [1, 2, 2, 2]
        assert [group.request for group in groups] == [True, False, False, False]
        assert all(isinstance(group.messages, tuple) for group in groups)
        assert [m for group in groups for m in group.messages] == list(
            TranscriptView(log, BLOCKS).messages
        )

    @pytest.mark.asyncio
    async def test_a_group_holding_a_pinned_message_is_marked(self) -> None:
        log = SessionLog()
        pinned = Message.user("keep me", importance="pinned")
        await log.append([Commit("user", pinned), _user("question")])
        assert [group.pinned for group in TranscriptView(log, BLOCKS).groups] == [
            True,
            False,
        ]

    @pytest.mark.asyncio
    async def test_a_loop_guard_note_joins_the_step_it_follows(self) -> None:
        log = SessionLog()
        await log.append([_user("question")])
        await log.append([_step("c1"), _observation("c1"), _correction("repeated")])
        groups = TranscriptView(log, BLOCKS).groups
        assert [len(group.messages) for group in groups] == [1, 3]
        assert groups[1].messages[-1].text == "repeated"

    @pytest.mark.asyncio
    async def test_a_note_introducing_a_request_joins_its_group(self) -> None:
        log = SessionLog()
        await log.append([_user("first")])
        await log.append([_step("c1"), _observation("c1")])
        await log.append([_correction("the last request went unanswered"), _user("q")])
        groups = TranscriptView(log, BLOCKS).groups
        assert [m.text for m in groups[-1].messages] == [
            "the last request went unanswered",
            "q",
        ]
        assert groups[-1].request

    @pytest.mark.asyncio
    async def test_a_note_ending_an_append_does_not_join_the_next_request(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("first")])
        await log.append([_step("c1"), _observation("c1"), _correction("repeated")])
        await log.append([_user("second")])
        groups = TranscriptView(log, BLOCKS).groups
        assert [len(group.messages) for group in groups] == [1, 3, 1]

    @pytest.mark.asyncio
    async def test_a_literal_tool_turn_with_no_provenance_reads_as_an_observation(
        self,
    ) -> None:
        """A role "tool" turn whose call is not in the view is left out of it."""
        log = SessionLog()
        await log.append([_user("question")])
        stray = Message.tool_result("gone", "result of a call the view lost")
        await log.append([Range(1, 1, "compaction", (stray,))])
        assert [m.text for m in TranscriptView(log, BLOCKS).messages] == ["question"]

    @pytest.mark.asyncio
    async def test_a_literal_tool_turn_answering_the_step_before_joins_it(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("question")])
        literal = (_call("c9"), Message.tool_result("c9", "nine"))
        await log.append([Range(1, 1, "compaction", literal)])
        groups = TranscriptView(log, BLOCKS).groups
        assert [len(group.messages) for group in groups] == [1, 2]


class TestARecordedCompaction:
    @pytest.mark.asyncio
    async def test_one_range_named_by_the_compactor_replaces_the_span(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        summary = _summary()
        compactor = _Fixed(lambda view: Compaction(1, 3, (summary,)), "squash")
        before = log.position
        entry = await log.compact(compactor, TranscriptView(log, BLOCKS))
        assert isinstance(entry, Range)
        assert log.position == before + 1
        assert log.records[-1] is entry
        assert entry.compactor_id == "squash"
        assert entry.cause == "compaction"
        view = TranscriptView(log, BLOCKS)
        assert [m.text for m in view.messages] == [
            "question",
            "summary",
            "",
            "result of c3",
        ]
        assert not _failures(seen)

    @pytest.mark.asyncio
    async def test_the_summary_event_follows_the_range_on_the_bound_bus(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        dropped = [
            m for g in TranscriptView(log, BLOCKS).groups[1:3] for m in g.messages
        ]
        entry = await log.compact(_span(1, 3, _summary()), TranscriptView(log, BLOCKS))
        assert seen[-2] is entry
        event = seen[-1]
        assert isinstance(event, MemorySummarizedEvent)
        assert event.compactor_id == "fixed"
        assert event.cause == "compaction"
        assert list(event.dropped) == dropped
        assert [m.text for m in event.messages] == ["summary"]

    @pytest.mark.asyncio
    async def test_a_trim_names_its_cause_and_reads_no_replacement(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        entry = await log.compact(
            _span(1, 2, cause="trim"), TranscriptView(log, BLOCKS)
        )
        assert entry is not None and entry.cause == "trim"
        assert entry.messages == ()
        event = seen[-1]
        assert isinstance(event, MemorySummarizedEvent)
        assert event.cause == "trim" and event.messages == ()
        assert len(event.dropped) == 2

    @pytest.mark.asyncio
    async def test_none_records_nothing_and_publishes_nothing(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        before, published = log.records, len(seen)
        assert (
            await log.compact(_Fixed(lambda view: None), TranscriptView(log, BLOCKS))
            is None
        )
        assert log.records == before
        assert len(seen) == published

    @pytest.mark.asyncio
    async def test_a_compaction_that_changes_nothing_records_nothing(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        before, published = log.records, len(seen)

        def same(view: TranscriptView) -> Compaction:
            return Compaction(1, 2, view.groups[1].messages)

        assert await log.compact(_Fixed(same), TranscriptView(log, BLOCKS)) is None
        assert await log.compact(_span(2, 2), TranscriptView(log, BLOCKS)) is None
        assert log.records == before
        assert len(seen) == published

    @pytest.mark.asyncio
    async def test_a_log_no_agent_holds_compacts_and_publishes_nothing(self) -> None:
        log = SessionLog()
        await _three_steps(log)
        assert await log.compact(_span(1, 2), TranscriptView(log, BLOCKS)) is not None

    @pytest.mark.asyncio
    async def test_a_summary_keeps_the_strongest_taint_it_replaced(self) -> None:
        log = SessionLog()
        await log.append([_user("question")])
        await log.append([_step("c1"), _observation("c1", Taint.UNTRUSTED)])
        await log.append([_step("c2"), _observation("c2")])
        entry = await log.compact(_span(1, 2, _summary()), TranscriptView(log, BLOCKS))
        assert entry is not None and entry.taint is Taint.UNTRUSTED
        assert TranscriptView(log, BLOCKS).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_group_sharing_a_position_with_the_span_is_kept_whole(
        self,
    ) -> None:
        """Two groups one Range left at one position: covering one writes the other again."""
        log = SessionLog()
        await log.append([_user("question")])
        pair = (_summary("first"), Message.user("second"))
        await log.append([Range(1, 1, "compaction", pair)])
        await log.append([_step("c1"), _observation("c1")])
        groups = TranscriptView(log, BLOCKS).groups
        assert [m.text for m in groups[1].messages] == ["first"]
        await log.compact(_span(1, 2), TranscriptView(log, BLOCKS))
        assert [m.text for m in TranscriptView(log, BLOCKS).messages] == [
            "question",
            "second",
            "",
            "result of c1",
        ]

    @pytest.mark.asyncio
    async def test_carrying_the_request_as_the_same_objects_is_recorded(self) -> None:
        log, seen = await _bound_log()
        await log.append([_user("old")])
        await log.append([_step("c1"), _observation("c1")])
        await log.append([_user("question")])
        await log.append([_step("c2"), _observation("c2")])

        def around(view: TranscriptView) -> Compaction:
            return Compaction(0, 3, (_summary(), *view.groups[2].messages))

        assert (
            await log.compact(_Fixed(around), TranscriptView(log, BLOCKS)) is not None
        )
        assert [m.text for m in TranscriptView(log, BLOCKS).messages][:2] == [
            "summary",
            "question",
        ]
        assert TranscriptView(log, BLOCKS).groups[1].request
        assert not _failures(seen)

    @pytest.mark.asyncio
    async def test_the_request_and_a_pin_left_out_read_whole_after_the_replacement(
        self,
    ) -> None:
        log, seen = await _bound_log()
        await log.append([Commit("user", Message.user("pin", importance="pinned"))])
        await _three_steps(log)
        pin, request = (
            group.messages for group in TranscriptView(log, BLOCKS).groups[:2]
        )

        assert await log.compact(_span(0, 3, _summary()), TranscriptView(log, BLOCKS))
        assert not _failures(seen)
        reads = TranscriptView(log, BLOCKS).messages
        assert [m.text for m in reads[:3]] == ["summary", "pin", "question"]
        assert reads[1:3] == (*pin, *request)
        assert TranscriptView(log, BLOCKS).groups[2].request
        summarized = [e for e in seen if isinstance(e, MemorySummarizedEvent)]
        assert [m.text for m in summarized[0].dropped] == ["", "result of c1"]

    @pytest.mark.asyncio
    async def test_a_trim_over_the_request_alone_changes_nothing(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        before, published = log.records, len(seen)
        assert (
            await log.compact(_span(0, 1, cause="trim"), TranscriptView(log, BLOCKS))
            is None
        )
        assert log.records == before
        assert len(seen) == published

    @pytest.mark.asyncio
    async def test_the_request_carried_as_a_copy_is_kept_after_the_copy(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)

        def copied(view: TranscriptView) -> Compaction:
            request = view.groups[0].messages[0]
            return Compaction(0, 2, (replace(request), _summary()))

        assert (
            await log.compact(_Fixed(copied), TranscriptView(log, BLOCKS)) is not None
        )
        texts = [m.text for m in TranscriptView(log, BLOCKS).messages]
        assert texts[:3] == ["question", "summary", "question"]
        assert not _failures(seen)

    @pytest.mark.asyncio
    async def test_a_group_carried_in_part_reads_whole_once_after_the_replacement(
        self,
    ) -> None:
        log, seen = await _bound_log()
        await log.append([_user("question")])
        pinned_call = replace(_call("c1"), importance="pinned")
        result = replace(
            Message.tool_result("c1", "result of c1"), provenance=Provenance.OBSERVATION
        )
        end = log.position
        await log.append([Range(end, end, "compaction", (pinned_call, result))])
        await log.append([_step("c2"), _observation("c2")])
        group = TranscriptView(log, BLOCKS).groups[1]
        assert group.pinned

        def part(view: TranscriptView) -> Compaction:
            return Compaction(1, 2, (_summary(), view.groups[1].messages[0]))

        assert await log.compact(_Fixed(part), TranscriptView(log, BLOCKS)) is not None
        reads = TranscriptView(log, BLOCKS).messages
        assert reads[1].text == "summary"
        assert reads[2:4] == group.messages
        assert len(reads) == 6
        assert not _failures(seen)


class TestAFailedCompaction:
    async def _refused(
        self, log: SessionLog, seen: List[FairlibEvent], compactor: Compactor
    ) -> CompactionFailedEvent:
        before = log.records
        assert await log.compact(compactor, TranscriptView(log, BLOCKS)) is None
        assert log.records == before
        failures = _failures(seen)
        assert len(failures) == 1
        assert failures[0].compactor_id == compactor.id
        assert not any(isinstance(event, MemorySummarizedEvent) for event in seen)
        return failures[0]

    @pytest.mark.asyncio
    async def test_a_raise_records_nothing_and_names_the_error(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)

        def boom(view: TranscriptView) -> Compaction:
            raise ValueError("the summarizer was down")

        failure = await self._refused(log, seen, _Fixed(boom))
        assert failure.error_type == "ValueError"
        assert failure.reason == "the summarizer was down"

    @pytest.mark.asyncio
    async def test_an_error_whose_text_raises_is_still_named(self) -> None:
        class Hostile(Exception):
            def __str__(self) -> str:
                raise RuntimeError("no text")

        log, seen = await _bound_log()
        await _three_steps(log)

        def boom(view: TranscriptView) -> Compaction:
            raise Hostile()

        failure = await self._refused(log, seen, _Fixed(boom))
        assert failure.error_type == "Hostile"
        assert isinstance(failure.reason, str)

    @pytest.mark.asyncio
    async def test_a_sync_compact_records_nothing(self) -> None:
        class Sync(Compactor):
            @property
            def id(self) -> str:
                return "sync"

            def compact(self, view):  # pyright: ignore[reportIncompatibleMethodOverride]
                return Compaction(1, 2)

        log, seen = await _bound_log()
        await _three_steps(log)
        await self._refused(log, seen, Sync())

    @pytest.mark.asyncio
    async def test_what_is_not_a_compaction_records_nothing(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        failure = await self._refused(log, seen, _Fixed(lambda view: (1, 2)))  # pyright: ignore[reportArgumentType]
        assert failure.error_type == "ConfigurationError"

    @pytest.mark.asyncio
    async def test_a_span_past_the_view_records_nothing(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        failure = await self._refused(log, seen, _span(2, 9))
        assert failure.error_type == "ConfigurationError"

    @pytest.mark.asyncio
    async def test_a_pinned_group_carried_as_the_same_objects_is_recorded(
        self,
    ) -> None:
        log, seen = await _bound_log()
        await log.append([Commit("user", Message.user("pin", importance="pinned"))])
        await _three_steps(log)

        def keep_pin(view: TranscriptView) -> Compaction:
            return Compaction(0, 1, (*view.groups[0].messages, _summary()))

        assert (
            await log.compact(_Fixed(keep_pin), TranscriptView(log, BLOCKS)) is not None
        )
        assert not _failures(seen)
        assert TranscriptView(log, BLOCKS).messages[0].text == "pin"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stray",
        [
            Message.tool_result("c1", "a tool turn"),
            Message("user", (ToolResultBlock("c1", None, "a result block"),)),
        ],
    )
    async def test_an_observation_with_no_provenance_records_nothing(
        self, stray: Message
    ) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        failure = await self._refused(log, seen, _span(1, 2, _summary(), stray))
        assert "provenance" in failure.reason

    @pytest.mark.asyncio
    async def test_a_context_message_among_the_messages_records_nothing(
        self,
    ) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        context = Message.user("file text", provenance=Provenance.CONTEXT)
        failure = await self._refused(log, seen, _span(1, 2, _summary(), context))
        assert failure.error_type == "ConfigurationError"
        assert "Provenance.CONTEXT" in failure.reason

    @pytest.mark.asyncio
    async def test_a_log_that_moved_during_compact_records_nothing_more(self) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)

        class Writer(Compactor):
            @property
            def id(self) -> str:
                return "writer"

            async def compact(self, view: TranscriptView) -> Compaction:
                await log.append([_user("late")])
                return Compaction(1, 2)

        before = log.position
        assert await log.compact(Writer(), TranscriptView(log, BLOCKS)) is None
        assert log.position == before + 1
        assert not any(isinstance(record, Range) for record in log.records)
        failures = _failures(seen)
        assert [failure.error_type for failure in failures] == ["PositionConflict"]

    @pytest.mark.asyncio
    async def test_a_range_over_an_unfinished_step_records_nothing(self) -> None:
        log, seen = await _bound_log()
        await log.append([_user("question")])
        await log.append([_step("c1")])
        await log.append([_correction("a note after the step")])

        def over(view: TranscriptView) -> Compaction:
            return Compaction(0, 1, (*view.groups[0].messages, _summary()))

        failure = await self._refused(log, seen, _Fixed(over))
        assert "unfinished" in failure.reason

    @pytest.mark.asyncio
    async def test_a_cancel_during_compact_records_and_publishes_nothing(
        self,
    ) -> None:
        log, seen = await _bound_log()
        await _three_steps(log)
        started = asyncio.Event()

        class Slow(Compactor):
            @property
            def id(self) -> str:
                return "slow"

            async def compact(self, view: TranscriptView) -> Compaction:
                started.set()
                await asyncio.sleep(30)
                return Compaction(1, 2)

        before, published = log.records, len(seen)
        task = asyncio.ensure_future(log.compact(Slow(), TranscriptView(log, BLOCKS)))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert log.records == before
        assert len(seen) == published

    @pytest.mark.asyncio
    async def test_a_store_refusal_is_published_then_raised(self) -> None:
        class Refusing(MinimalSessionStore):
            async def append(self, session_id, records, *, expected_position):
                if any(isinstance(record, Range) for record in records):
                    raise ConfigurationError("the store is read-only")
                await super().append(
                    session_id, records, expected_position=expected_position
                )

        log, seen = await _bound_store_log(Refusing())
        await _three_steps(log)
        before = log.records
        with pytest.raises(ConfigurationError, match="read-only"):
            await log.compact(_span(1, 2, cause="trim"), TranscriptView(log, BLOCKS))
        assert log.records == before
        failures = _failures(seen)
        assert [(f.error_type, f.reason) for f in failures] == [
            ("ConfigurationError", "the store is read-only")
        ]
        assert not any(isinstance(event, MemorySummarizedEvent) for event in seen)

    @pytest.mark.asyncio
    async def test_a_store_conflict_is_published_and_records_nothing(self) -> None:
        class Conflicting(MinimalSessionStore):
            async def append(self, session_id, records, *, expected_position):
                if any(isinstance(record, Range) for record in records):
                    raise PositionConflict(
                        session_id, expected_position, expected_position + 1
                    )
                await super().append(
                    session_id, records, expected_position=expected_position
                )

        log, seen = await _bound_store_log(Conflicting())
        await _three_steps(log)
        before = log.records
        assert (
            await log.compact(_span(1, 2, cause="trim"), TranscriptView(log, BLOCKS))
            is None
        )
        assert log.records == before
        assert [f.error_type for f in _failures(seen)] == ["PositionConflict"]

    @pytest.mark.asyncio
    async def test_a_cancel_announces_only_the_range_the_store_wrote(self) -> None:
        writing, release = asyncio.Event(), asyncio.Event()

        class Gated(MinimalSessionStore):
            async def append(self, session_id, records, *, expected_position):
                if any(isinstance(record, Range) for record in records):
                    writing.set()
                    await asyncio.wait_for(release.wait(), 5)
                await super().append(
                    session_id, records, expected_position=expected_position
                )

        log, seen = await _bound_store_log(Gated())
        await _three_steps(log)
        task = asyncio.ensure_future(
            log.compact(_span(1, 2, cause="trim"), TranscriptView(log, BLOCKS))
        )
        await asyncio.wait_for(writing.wait(), 5)
        await log.append([_user("a later turn")])
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert not any(isinstance(record, Range) for record in log.records)
        assert not any(isinstance(event, MemorySummarizedEvent) for event in seen)

    @pytest.mark.asyncio
    async def test_a_cancel_after_the_store_wrote_announces_the_range(self) -> None:
        writing, release = asyncio.Event(), asyncio.Event()

        class Gated(MinimalSessionStore):
            async def append(self, session_id, records, *, expected_position):
                await super().append(
                    session_id, records, expected_position=expected_position
                )
                if any(isinstance(record, Range) for record in records):
                    writing.set()
                    await asyncio.wait_for(release.wait(), 5)

        log, seen = await _bound_store_log(Gated())
        await _three_steps(log)
        task = asyncio.ensure_future(
            log.compact(_span(1, 2, cause="trim"), TranscriptView(log, BLOCKS))
        )
        await asyncio.wait_for(writing.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert isinstance(log.records[-1], Range)
        assert sum(isinstance(event, MemorySummarizedEvent) for event in seen) == 1


class TestWhatCompactRefusesToRun:
    @pytest.mark.asyncio
    async def test_a_compactor_that_is_not_one_is_refused(self) -> None:
        log = SessionLog()
        with pytest.raises(ConfigurationError, match="Compactor"):
            await log.compact(object(), TranscriptView(log, BLOCKS))  # pyright: ignore[reportArgumentType]

    @pytest.mark.asyncio
    async def test_a_view_of_another_log_is_refused(self) -> None:
        log = SessionLog()
        with pytest.raises(ConfigurationError, match="view"):
            await log.compact(_span(0, 0), TranscriptView(SessionLog(), BLOCKS))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["", 7, None])
    async def test_a_compactor_with_no_usable_id_is_refused(self, name: object) -> None:
        log = SessionLog()
        with pytest.raises(ConfigurationError, match="id"):
            await log.compact(
                _Fixed(lambda view: None, name),  # pyright: ignore[reportArgumentType]
                TranscriptView(log, BLOCKS),
            )


class _KeepRecent(Compactor):
    """Trims every group but the request and the newest keep."""

    @property
    def id(self) -> str:
        return "keep-recent"

    def __init__(self, keep: int) -> None:
        self.keep = keep

    async def compact(self, view: TranscriptView) -> Optional[Compaction]:
        groups = view.groups
        old = [i for i, g in enumerate(groups[: -self.keep]) if not g.request]
        if not old:
            return None
        return Compaction(old[0], old[-1] + 1, cause="trim")


async def _trimmed_steps(log: SessionLog, steps: int, keep: int = 3) -> None:
    compactor = _KeepRecent(keep)
    await log.append([_user("question")])
    for index in range(steps):
        call_id = f"c{index}"
        await log.append([_step(call_id), _observation(call_id)])
        await log.compact(compactor, TranscriptView(log, BLOCKS))


class TestTheFold:
    @pytest.mark.asyncio
    async def test_a_later_range_reaching_back_replaces_the_earlier_in_effect(
        self,
    ) -> None:
        log = SessionLog()
        await _trimmed_steps(log, 40)
        ranges = session_log_module._scope_of(log.records).ranges
        assert len(ranges) == 1
        assert [m.text for m in TranscriptView(log, BLOCKS).messages][0] == "question"
        assert len(TranscriptView(log, BLOCKS).groups) == 4

    @pytest.mark.asyncio
    async def test_a_trim_keeps_the_taint_of_the_ranges_it_reaches_back_over(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("question")])
        await log.append([_step("c0"), _observation("c0", Taint.UNTRUSTED)])
        for index in range(1, 6):
            call_id = f"c{index}"
            await log.append([_step(call_id), _observation(call_id)])
            await log.compact(_KeepRecent(2), TranscriptView(log, BLOCKS))
        assert TranscriptView(log, BLOCKS).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_reads_at_one_position_fold_once(self, monkeypatch) -> None:
        log = SessionLog()
        await _three_steps(log)
        calls: List[int] = []
        real = session_log_module._fold_all

        def counting(scope, planner):
            calls.append(len(scope.items))
            return real(scope, planner)

        monkeypatch.setattr(session_log_module, "_fold_all", counting)
        view = TranscriptView(log, BLOCKS)
        view.messages, view.groups, view.taint, view.messages
        assert len(calls) == 1
        await log.append([_user("again")])
        assert [m.text for m in view.messages][-1] == "again"
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_a_purge_reads_the_view_again(self) -> None:
        log = SessionLog()
        await _trimmed_steps(log, 6)
        before = TranscriptView(log, BLOCKS).messages
        await log.purge()
        assert TranscriptView(log, BLOCKS).messages == before
        assert TranscriptView(log, BLOCKS).groups == tuple(
            ViewGroup(group.messages, group.request, group.pinned)
            for group in TranscriptView(log, BLOCKS).groups
        )

    @pytest.mark.asyncio
    async def test_a_rewind_reads_the_view_at_its_position(self) -> None:
        log = SessionLog()
        await _three_steps(log)
        position = log.position
        texts = [m.text for m in TranscriptView(log, BLOCKS).messages]
        await log.compact(_span(1, 3, _summary()), TranscriptView(log, BLOCKS))
        await log.rewind(position)
        assert [m.text for m in TranscriptView(log, BLOCKS).messages] == texts

    @pytest.mark.serial
    @pytest.mark.asyncio
    async def test_a_step_at_two_thousand_trimmed_steps_stays_within_its_bound(
        self,
    ) -> None:
        """A trimmed step's compaction and read stay within a bound after 2,000 trims.

        One Range stays in effect however many trims the log holds. A step
        measured about 9 ms after 2,000 on the host this bound was set on, so
        the bound holds about twenty-five times that.
        """
        log = SessionLog()
        await _trimmed_steps(log, 2000)
        compactor = _KeepRecent(3)
        started = time.perf_counter()
        for index in range(20):
            call_id = f"late{index}"
            await log.append([_step(call_id), _observation(call_id)])
            await log.compact(compactor, TranscriptView(log, BLOCKS))
            TranscriptView(log, BLOCKS).messages
        per_step = (time.perf_counter() - started) / 20
        assert per_step < 0.25
        assert len(session_log_module._scope_of(log.records).ranges) == 1
