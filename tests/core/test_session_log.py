# <NOT_REVIEWED>
"""The session log: one writer, a pure fold, and the view it folds to."""

import ast
import inspect
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Sequence

import pytest

import fairlib
import fairlib.core.session_log
import fairlib.core.session_records
from fairlib.core.errors import ConfigurationError, InvalidAgentInputError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import FairlibEvent
from fairlib.core.message import Message, Provenance, ToolCallBlock
from fairlib.core.session_log import CallState, SessionLog, TranscriptView, TurnFold
from fairlib.core.session_records import (
    SESSION_RECORD_TYPES,
    Answered,
    Commit,
    InputRequest,
    InputResponse,
    Pending,
    PendingCall,
    Range,
    Reset,
    Rewound,
    RunState,
    Status,
    record_from_dict,
)
from fairlib.core.types import SessionStatus, Taint
from fairlib.modules.memory.base import WorkingMemory


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _step(text: str, *call_ids: str) -> Commit:
    return Commit("step", Message.assistant(text), call_ids=call_ids)


def _observation(call_id: str, text: str = "") -> Commit:
    return Commit(
        "observation",
        Message.user(text or f"result of {call_id}", provenance=Provenance.OBSERVATION),
        call_ids=(call_id,),
    )


def _turn_holding(*call_ids: str) -> Message:
    calls = tuple(ToolCallBlock(call_id, "f", {}) for call_id in call_ids)
    return Message("assistant", calls)


def _result_of(call_id: str) -> Message:
    result = Message.tool_result(call_id, f"result of {call_id}")
    return replace(result, provenance=Provenance.OBSERVATION)


def _pending(*calls: PendingCall) -> Pending:
    return Pending(RunState(run_id="run-1"), calls)


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log).messages]


async def _append_each(log: SessionLog, records: Sequence[Any]) -> None:
    for record in records:
        await log.append([record])


class TestWriting:
    @pytest.mark.asyncio
    async def test_a_log_mints_its_id(self) -> None:
        first, second = SessionLog(), SessionLog()
        assert first.session_id
        assert first.session_id != second.session_id

    def test_append_rewind_and_reset_are_async(self) -> None:
        for member in (SessionLog.append, SessionLog.rewind, SessionLog.reset):
            assert inspect.iscoroutinefunction(member)

    @pytest.mark.asyncio
    async def test_append_stamps_session_position_and_version(self) -> None:
        log = SessionLog()
        assert log.position == 0
        await log.append([_user("a"), _user("b")])
        await log.append([_user("c")])
        assert [r.position for r in log.records] == [0, 1, 2]
        assert {r.session_id for r in log.records} == {log.session_id}
        assert {r.format_version for r in log.records} == {1}
        assert log.position == 3

    @pytest.mark.asyncio
    async def test_the_last_record_of_an_append_is_the_boundary(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _user("b"), _user("c")])
        await log.append([_user("d")])
        assert [r.boundary for r in log.records] == [False, False, True, True]

    @pytest.mark.asyncio
    async def test_an_empty_append_writes_nothing(self) -> None:
        log = SessionLog()
        await log.append([])
        assert log.records == ()
        assert log.position == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", ["text", 3, _user("single"), None, {"a": 1}])
    async def test_append_takes_a_list_or_tuple(self, bad: Any) -> None:
        log = SessionLog()
        with pytest.raises(InvalidAgentInputError, match="list or tuple"):
            await log.append(bad)

    @pytest.mark.asyncio
    async def test_append_refuses_what_is_not_a_record_and_writes_nothing(self) -> None:
        log = SessionLog()
        with pytest.raises(InvalidAgentInputError, match="not a session record"):
            await log.append([_user("kept out"), Message.user("not a record")])
        assert log.records == ()

    @pytest.mark.asyncio
    async def test_records_cannot_be_changed_through_the_read(self) -> None:
        """Only append writes a record: the read is a tuple of frozen records."""
        log = SessionLog()
        await log.append([_user("a")])
        assert isinstance(log.records, tuple)

    @pytest.mark.asyncio
    async def test_rewind_and_reset_write_only_through_append(
        self, monkeypatch
    ) -> None:
        """Every change to the view goes through the one write."""
        log = SessionLog()
        await log.append([_user("a")])
        seen: List[Any] = []
        original = SessionLog.append

        async def spy(self: SessionLog, records: Any) -> None:
            seen.extend(records)
            await original(self, records)

        monkeypatch.setattr(SessionLog, "append", spy)
        await log.rewind(0)
        await log.reset()
        assert [type(record) for record in seen] == [Rewound, Reset]

    def test_only_one_method_writes_to_the_record_list(self) -> None:
        source = Path(inspect.getsourcefile(SessionLog)).read_text(encoding="utf-8")
        tree = ast.parse(source)
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "SessionLog"
        )
        writers = {
            method.name
            for method in cls.body
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "_records"
            and node.func.attr
            in {"append", "extend", "insert", "pop", "remove", "clear", "sort"}
        }
        assert writers == {"_write", "_drop"}


class TestPurity:
    @pytest.mark.asyncio
    async def test_a_read_changes_nothing(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        before = log.records
        view = TranscriptView(log)
        first, second = view.messages, view.messages
        assert first == second
        assert log.records == before
        assert log.position == 3

    @pytest.mark.asyncio
    async def test_the_same_records_fold_to_the_same_view(self) -> None:
        records = [
            _user("a"),
            _step("s", "c1"),
            _observation("c1"),
            Status(SessionStatus.COMPLETED),
            _user("b"),
        ]
        first, second = SessionLog(), SessionLog()
        await first.append(records)
        await _append_each(second, records)
        assert _texts(first) == _texts(second)

    @pytest.mark.asyncio
    async def test_a_record_read_back_from_json_folds_the_same(self) -> None:
        """What the fold reads is exactly what a store could hold."""
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        await log.append([Range(0, 1, "trim", messages=(Message.user("kept"),))])
        documents = json.loads(json.dumps([r.to_dict() for r in log.records]))
        back = tuple(record_from_dict(document) for document in documents)
        assert back == log.records
        replay = SessionLog()
        await replay.append(list(back))
        assert TranscriptView(replay).messages == TranscriptView(log).messages

    def test_the_fold_reads_no_model(self) -> None:
        """The view is a sync read over records, and the module knows no higher layer."""
        assert not inspect.iscoroutinefunction(
            inspect.getattr_static(TranscriptView, "messages").fget
        )
        assert not inspect.iscoroutinefunction(
            inspect.getattr_static(SessionLog, "turn").fget
        )
        tree = ast.parse(Path(inspect.getsourcefile(SessionLog)).read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module is not None
                assert node.module.startswith(("fairlib.core", "dataclasses", "typing"))

    @pytest.mark.asyncio
    async def test_a_view_is_never_the_stored_list(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        assert isinstance(TranscriptView(log).messages, tuple)

    @pytest.mark.asyncio
    async def test_a_view_follows_its_log(self) -> None:
        log = SessionLog()
        view = TranscriptView(log)
        assert view.messages == ()
        await log.append([_user("a")])
        assert [m.text for m in view.messages] == ["a"]
        await log.append([_user("b")])
        assert [m.text for m in view.messages] == ["a", "b"]


class TestRewind:
    @pytest.mark.asyncio
    async def test_a_boundary_returns_the_view_there(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        before = TranscriptView(log).messages
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.rewind(mark)
        assert TranscriptView(log).messages == before

    @pytest.mark.asyncio
    async def test_position_zero_is_always_a_boundary(self) -> None:
        log = SessionLog()
        await log.rewind(0)
        await log.append([_user("a")])
        await log.rewind(0)
        assert _texts(log) == []

    @pytest.mark.asyncio
    async def test_a_position_inside_an_append_is_refused_and_writes_nothing(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        before = log.records
        for inside in (1, 2):
            with pytest.raises(InvalidAgentInputError, match="boundary"):
                await log.rewind(inside)
        assert log.records == before

    @pytest.mark.asyncio
    @pytest.mark.parametrize("position", [99, 2])
    async def test_a_position_past_the_log_is_refused(self, position: int) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await log.rewind(position)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("position", ["0", None, True, 1.0, [0]])
    async def test_a_position_that_is_not_one_is_refused_typed(
        self, position: Any
    ) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(ConfigurationError):
            await log.rewind(position)

    @pytest.mark.asyncio
    async def test_a_direct_append_of_a_rewound_is_held_to_the_same_rule(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _user("b")])
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await log.append([Rewound(1)])

    @pytest.mark.asyncio
    async def test_a_rewind_keeps_every_earlier_record(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        await log.rewind(1)
        assert len(log.records) == 3
        assert isinstance(log.records[-1], Rewound)
        assert log.position == 3

    @pytest.mark.asyncio
    async def test_a_new_append_after_a_rewind_builds_on_the_view_there(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append([_user("dropped")])
        await log.rewind(mark)
        await log.append([_user("b")])
        assert _texts(log) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_rewinding_past_a_rewind_returns_the_view_of_that_moment(
        self,
    ) -> None:
        """A position held before an earlier rewind still names the view it was read at."""
        log = SessionLog()
        await log.append([_user("a")])
        first = log.position
        await log.append([_user("b")])
        second = log.position
        await log.rewind(first)
        await log.append([_user("c")])
        assert _texts(log) == ["a", "c"]
        await log.rewind(second)
        assert _texts(log) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_a_bookmark_read_after_a_rewind_stands(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        await log.rewind(1)
        mark = log.position
        await log.append([_user("c")])
        await log.rewind(mark)
        assert _texts(log) == ["a"]

    @pytest.mark.asyncio
    async def test_rewinding_to_where_a_log_stands_changes_no_view(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.rewind(log.position)
        assert _texts(log) == ["a"]

    @pytest.mark.asyncio
    async def test_many_rewinds_to_where_the_log_stands_read_without_recursion(
        self,
    ) -> None:
        """Each target holds the same one record, so this proves depth and not cost."""
        log = SessionLog()
        await log.append([_user("a")])
        for _ in range(3000):
            await log.rewind(log.position)
        assert _texts(log) == ["a"]

    @pytest.mark.asyncio
    async def test_rewinds_to_distinct_targets_each_read_the_view_there(self) -> None:
        """Every target keeps its own scope, back through the log and forward again."""
        log = SessionLog()
        marks = []
        for index in range(30):
            await log.append([_user(f"t{index}")])
            marks.append((log.position, _texts(log)))
        for mark, view in [*reversed(marks), *marks]:
            await log.rewind(mark)
            assert _texts(log) == view

    @pytest.mark.asyncio
    async def test_exactly_the_boundaries_of_the_records_can_be_rewound_to(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a"), _user("b")])
        await log.append([_user("c")])
        await log.append([])
        await log.append([_user("d"), _user("e"), _user("f")])
        await log.reset()
        before = log.records
        for position in range(log.position + 1):
            if position == 0 or before[position - 1].boundary:
                await log.rewind(position)
            else:
                with pytest.raises(InvalidAgentInputError, match="boundary"):
                    await log.rewind(position)

    @pytest.mark.asyncio
    async def test_a_refused_append_leaves_no_boundary_behind(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(InvalidAgentInputError):
            await log.append([_user("b"), "not a record"])
        await log.append([_user("c"), _user("d")])
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await log.rewind(2)

    @pytest.mark.asyncio
    async def test_a_rewound_names_no_boundary_of_its_own_append(self) -> None:
        log = SessionLog()
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await log.append([_user("a"), Rewound(1)])
        assert log.records == ()


class TestReset:
    @pytest.mark.asyncio
    async def test_a_reset_empties_the_view_and_keeps_the_records(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        await log.reset()
        assert _texts(log) == []
        assert len(log.records) == 4
        assert isinstance(log.records[-1], Reset)
        first = log.records[0]
        assert isinstance(first, Commit)
        assert first.message.text == "a"

    @pytest.mark.asyncio
    async def test_the_view_grows_again_after_a_reset(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.reset()
        await log.append([_user("b")])
        assert _texts(log) == ["b"]

    @pytest.mark.asyncio
    async def test_a_rewind_to_before_a_reset_returns_that_view(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.reset()
        await log.rewind(mark)
        assert _texts(log) == ["a"]


class TestRange:
    @pytest.mark.asyncio
    async def test_it_replaces_its_span_with_literal_messages(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        await log.append([_user("c")])
        literal = Message.user("summary", provenance=Provenance.SUMMARY)
        await log.append([Range(0, 2, "compaction", messages=(literal,))])
        assert TranscriptView(log).messages[0] is literal
        assert _texts(log) == ["summary", "c"]

    @pytest.mark.asyncio
    async def test_its_coordinates_are_log_positions_not_view_indexes(self) -> None:
        """Records the view skips hold positions, and they shift nothing."""
        log = SessionLog()
        await log.append(
            [
                Status(SessionStatus.RUNNING),
                _user("a"),
                Status(SessionStatus.RUNNING),
                _user("b"),
                _user("c"),
            ]
        )
        await log.append([Range(3, 4, "snip", messages=(Message.user("B"),))])
        assert _texts(log) == ["a", "B", "c"]

    @pytest.mark.asyncio
    async def test_an_item_left_out_of_the_view_shifts_nothing(self) -> None:
        """A step still unsettled reads as nothing, and later positions stand."""
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1")])
        await log.append([_observation("c1")])
        await log.append([_user("b")])
        await log.append([Range(3, 4, "snip", messages=(Message.user("B"),))])
        assert _texts(log) == ["a", "s", "result of c1", "B"]

    @pytest.mark.asyncio
    async def test_an_empty_replacement_drops_the_span(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        await log.append([Range(0, 1, "trim")])
        assert _texts(log) == ["b"]

    @pytest.mark.asyncio
    async def test_a_range_goes_out_of_scope_with_a_rewind(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        mark = log.position
        await log.append([Range(0, 2, "compaction", messages=(Message.user("s"),))])
        assert _texts(log) == ["s"]
        await log.rewind(mark)
        assert _texts(log) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_a_later_range_can_replace_an_earlier_ones_messages(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_user("b")])
        await log.append([Range(0, 2, "compaction", messages=(Message.user("s1"),))])
        await log.append([_user("c")])
        await log.append([Range(0, 4, "compaction", messages=(Message.user("s2"),))])
        assert _texts(log) == ["s2"]

    @pytest.mark.asyncio
    async def test_it_cannot_cover_what_comes_after_it(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(ConfigurationError, match="own position"):
            await log.append([Range(0, 5, "trim")])
        assert len(log.records) == 1


class TestRangeOverAnUnfinishedStep:
    @pytest.mark.asyncio
    async def test_it_is_refused_at_append_and_writes_nothing(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _pending(PendingCall("c1"))])
        before = log.records
        with pytest.raises(InvalidAgentInputError, match="unfinished"):
            await log.append([Range(1, 2, "trim")])
        with pytest.raises(InvalidAgentInputError, match="unfinished"):
            await log.append([Range(0, 3, "trim")])
        assert log.records == before

    @pytest.mark.asyncio
    async def test_a_range_before_the_step_stands(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_step("s", "c1")])
        await log.append([Range(0, 1, "trim")])
        assert len(log.records) == 3

    @pytest.mark.asyncio
    async def test_a_step_written_earlier_in_the_same_append_counts(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(InvalidAgentInputError, match="unfinished"):
            await log.append([_step("s", "c1"), Range(0, 2, "trim")])
        assert len(log.records) == 1

    @pytest.mark.asyncio
    async def test_a_settled_step_can_be_replaced(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        await log.append([Range(0, 3, "compaction", messages=(Message.user("s"),))])
        assert _texts(log) == ["s"]

    @pytest.mark.asyncio
    async def test_one_turn_goes_in_one_append_or_not_at_all(self) -> None:
        """A refused record anywhere in the turn leaves the log as it stood."""
        log = SessionLog()
        await log.append([_user("a")])
        with pytest.raises(InvalidAgentInputError):
            await log.append([_step("s", "c1"), _observation("c1"), "not a record"])
        assert len(log.records) == 1
        assert log.position == 1


class TestOrphanRule:
    @pytest.mark.asyncio
    async def test_a_step_with_an_unsettled_call_is_not_in_the_view(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1", "c2"), _observation("c1")])
        assert _texts(log) == ["a"]
        await log.append([_observation("c2")])
        assert _texts(log) == ["a", "s", "result of c1", "result of c2"]

    @pytest.mark.asyncio
    async def test_observations_read_in_call_order(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1", "c2", "c3")])
        await log.append([_observation("c3")])
        await log.append([_observation("c1")])
        await log.append([_observation("c2")])
        assert _texts(log) == ["s", "result of c1", "result of c2", "result of c3"]

    @pytest.mark.asyncio
    async def test_an_observation_never_reads_without_its_call(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _observation("c1"), _user("b")])
        assert _texts(log) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_a_range_over_the_call_leaves_its_observation_out(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append(
            [_step("s", "c1", "c2"), _observation("c1"), _observation("c2")]
        )
        await log.append([Range(1, 2, "trim")])
        assert _texts(log) == ["a"]

    @pytest.mark.asyncio
    async def test_a_range_over_an_observation_leaves_its_call_out(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append(
            [_step("s", "c1", "c2"), _observation("c1"), _observation("c2")]
        )
        await log.append([_user("b")])
        await log.append([Range(2, 3, "trim")])
        assert _texts(log) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_a_literal_observation_with_no_call_before_it_is_left_out(
        self,
    ) -> None:
        """The read rule holds whichever memory or compactor made the view."""
        orphan = Message.user("old result", provenance=Provenance.OBSERVATION)
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([Range(0, 1, "trim", messages=(orphan,))])
        await log.append([_user("b")])
        assert _texts(log) == ["b"]

    @pytest.mark.asyncio
    async def test_a_literal_call_and_observation_read_as_written(self) -> None:
        """A snip takes the whole group, and its replacement reads literally."""
        log = SessionLog()
        await log.append([_step("s", "c1"), _observation("c1")])
        literal = (
            Message.assistant("s"),
            Message.user("snipped", provenance=Provenance.OBSERVATION),
            Message.user("snipped too", provenance=Provenance.OBSERVATION),
        )
        await log.append([Range(0, 2, "snip", messages=literal)])
        assert TranscriptView(log).messages == literal

    @pytest.mark.asyncio
    async def test_a_literal_observation_of_another_call_is_left_out(self) -> None:
        """The turn before it holds call a, and this observation answers call b."""
        turn = _turn_holding("a")
        log = SessionLog()
        await log.append([_user("a")])
        await log.append(
            [Range(0, 1, "trim", messages=(turn, _result_of("b")))],
        )
        assert TranscriptView(log).messages == (turn,)

    @pytest.mark.asyncio
    async def test_a_literal_observation_after_a_turn_with_no_calls_is_left_out(
        self,
    ) -> None:
        turn = Message.assistant("no calls here")
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([Range(0, 1, "trim", messages=(turn, _result_of("b")))])
        assert TranscriptView(log).messages == (turn,)

    @pytest.mark.asyncio
    async def test_both_literal_observations_of_a_turns_two_calls_read(self) -> None:
        literal = (_turn_holding("a", "b"), _result_of("b"), _result_of("a"))
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([Range(0, 1, "trim", messages=literal)])
        assert TranscriptView(log).messages == literal

    @pytest.mark.asyncio
    async def test_a_foreign_observation_does_not_end_the_turns_own_run(self) -> None:
        turn, own = _turn_holding("a"), _result_of("a")
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([Range(0, 1, "trim", messages=(turn, _result_of("b"), own))])
        assert TranscriptView(log).messages == (turn, own)

    @pytest.mark.asyncio
    async def test_an_observation_of_a_call_an_earlier_turn_held_is_left_out(
        self,
    ) -> None:
        """The turn it follows is the one that counts, not any turn in the view."""
        earlier, later = _turn_holding("a"), Message.assistant("later")
        log = SessionLog()
        await log.append([_user("a")])
        await log.append(
            [Range(0, 1, "trim", messages=(earlier, later, _result_of("a")))]
        )
        assert TranscriptView(log).messages == (earlier, later)

    @pytest.mark.asyncio
    async def test_a_committed_step_reads_with_its_native_observations(self) -> None:
        turn = _turn_holding("a", "b")
        log = SessionLog()
        await log.append(
            [
                Commit("step", turn, call_ids=("a", "b")),
                Commit("observation", _result_of("a"), call_ids=("a",)),
                Commit("observation", _result_of("b"), call_ids=("b",)),
            ]
        )
        assert TranscriptView(log).messages == (turn, _result_of("a"), _result_of("b"))

    @pytest.mark.asyncio
    async def test_a_second_observation_for_one_call_reads_once(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1"), _observation("c1", "first")])
        await log.append([_observation("c1", "second")])
        assert _texts(log) == ["s", "first"]

    @pytest.mark.asyncio
    async def test_a_final_answer_is_a_step_with_no_calls(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("done")])
        assert _texts(log) == ["a", "done"]

    @pytest.mark.asyncio
    async def test_a_correction_reads_in_place(self) -> None:
        log = SessionLog()
        correction = Commit(
            "correction", Message.user("try again", provenance=Provenance.CORRECTION)
        )
        await log.append([_user("a"), _step("s", "c1"), _observation("c1"), correction])
        assert _texts(log) == ["a", "s", "result of c1", "try again"]


class TestCallIds:
    """Two different calls never share one id, so a second step under an id is refused."""

    @pytest.mark.asyncio
    async def test_a_later_step_reusing_a_call_id_is_refused_and_writes_nothing(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        before, view = log.records, TranscriptView(log).messages
        with pytest.raises(InvalidAgentInputError, match="c1"):
            await log.append([_step("again", "c1")])
        assert log.records == before
        assert TranscriptView(log).messages == view

    @pytest.mark.asyncio
    async def test_a_step_reusing_a_call_id_of_its_own_append_is_refused(self) -> None:
        log = SessionLog()
        with pytest.raises(InvalidAgentInputError, match="c1"):
            await log.append(
                [_user("a"), _step("s", "c1"), _observation("c1"), _step("t", "c1")]
            )
        assert log.records == ()

    @pytest.mark.asyncio
    async def test_a_step_sharing_one_of_several_ids_is_refused(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1", "c2")])
        with pytest.raises(InvalidAgentInputError, match="c2"):
            await log.append([_step("t", "c3", "c2")])

    @pytest.mark.asyncio
    async def test_a_rewind_does_not_free_a_call_id(self) -> None:
        """A rewound step's call may have run, and a tool dedupes on its id."""
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.rewind(mark)
        with pytest.raises(InvalidAgentInputError, match="c1"):
            await log.append([_step("another plan", "c1")])

    @pytest.mark.asyncio
    async def test_a_reset_does_not_free_a_call_id(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.reset()
        with pytest.raises(InvalidAgentInputError, match="c1"):
            await log.append([_step("t", "c1")])

    @pytest.mark.asyncio
    async def test_a_refused_append_leaves_its_call_ids_free(self) -> None:
        log = SessionLog()
        with pytest.raises(InvalidAgentInputError):
            await log.append([_step("s", "c1"), "not a record"])
        await log.append([_step("s", "c1")])
        assert _states(log) == ["may_have_started"]

    @pytest.mark.asyncio
    async def test_a_call_id_is_held_by_its_own_log_only(self) -> None:
        first, second = SessionLog(), SessionLog()
        await first.append([_step("s", "c1")])
        await second.append([_step("s", "c1")])
        assert len(second.records) == 1

    @pytest.mark.asyncio
    async def test_observations_of_a_held_call_are_not_steps(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1")])
        await log.append([_observation("c1", "first")])
        await log.append([_observation("c1", "second")])
        assert _texts(log) == ["s", "first"]


class _RecordsThatRefuseAWalk(list):
    """Records whose every walk fails, which proves a write did not read them all."""

    def __iter__(self) -> Any:
        raise AssertionError("An append walked every earlier record.")


class TestAppendCost:
    @pytest.mark.asyncio
    async def test_an_ordinary_append_walks_no_earlier_record(self) -> None:
        """Its cost follows what it appends, so a long log costs it nothing."""
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append([_step("s", "c1"), _observation("c1")])
        log._records = _RecordsThatRefuseAWalk(list.copy(log._records))
        await log.append([_user("b")])
        await log.append([_step("t", "c2"), _observation("c2")])
        await log.append([Status(SessionStatus.RUNNING)])
        await log.append([_step("u", "c3"), _pending(PendingCall("c3"))])
        await log.append([_yes("r1")])
        await log.rewind(mark)
        await log.reset()
        assert log.position == 12
        with pytest.raises(InvalidAgentInputError, match="c2"):
            await log.append([_step("v", "c2")])
        with pytest.raises(InvalidAgentInputError, match="boundary"):
            await log.rewind(2)


def _ask(request_id: str, prompt: str = "May I?") -> InputRequest:
    return InputRequest(
        prompt, tool_name="deploy", origin="authorizer", request_id=request_id
    )


def _yes(request_id: str) -> Answered:
    return Answered(InputResponse(request_id, allowed=True))


def _states(log: SessionLog) -> List[str]:
    return [call.state for call in log.turn.calls]


class TestTurnFold:
    def test_the_fold_is_a_read_on_the_log(self) -> None:
        """A custom agent reads session_log.turn, and only stamped records reach it."""
        assert not hasattr(fairlib.core.session_log, "turn_fold")
        assert isinstance(SessionLog().turn, TurnFold)
        assert CallState("c1", "settled").unanswered == ()

    @pytest.mark.asyncio
    async def test_reading_the_turn_writes_nothing(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1")])
        before = log.records
        assert log.turn == log.turn
        assert log.records == before

    @pytest.mark.asyncio
    async def test_an_empty_log_has_no_turn(self) -> None:
        fold = SessionLog().turn
        assert fold.step is None
        assert fold.calls == ()
        assert fold.unfinished is False
        assert fold.pending == ()

    @pytest.mark.asyncio
    async def test_each_call_of_the_last_step_has_one_state(self) -> None:
        log = SessionLog()
        await log.append(
            [
                _user("a"),
                _step("s", "settled", "paused", "answered", "behind", "started"),
                _observation("settled"),
                _pending(
                    PendingCall("paused", requests=(_ask("r-paused"),)),
                    PendingCall("answered", requests=(_ask("r-answered"),)),
                    PendingCall("behind"),
                ),
            ]
        )
        await log.append([_yes("r-answered")])
        fold = log.turn
        assert [(c.call_id, c.state) for c in fold.calls] == [
            ("settled", "settled"),
            ("paused", "paused"),
            ("answered", "answered"),
            ("behind", "not_dispatched"),
            ("started", "may_have_started"),
        ]
        assert fold.unfinished is True
        assert fold.step is not None and fold.step.position == 1

    @pytest.mark.asyncio
    async def test_a_settled_step_is_finished(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1"), _observation("c1")])
        fold = log.turn
        assert _states(log) == ["settled"]
        assert fold.unfinished is False

    @pytest.mark.asyncio
    async def test_a_final_answer_has_no_calls_to_settle(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("done")])
        assert log.turn.unfinished is False

    @pytest.mark.asyncio
    async def test_a_later_user_turn_ends_the_earlier_step_in_the_fold(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1"), _user("next")])
        fold = log.turn
        assert fold.step is None
        assert fold.unfinished is False

    @pytest.mark.asyncio
    async def test_a_turn_with_no_step_is_not_answered(self) -> None:
        log = SessionLog()
        assert log.turn.answered is False
        await log.append([_user("a")])
        assert log.turn.answered is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("settled", [True, False], ids=["settled", "unsettled"])
    async def test_a_tool_step_is_not_answered(self, settled: bool) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1")])
        if settled:
            await log.append([_observation("c1")])
        assert log.turn.unfinished is not settled
        assert log.turn.answered is False

    @pytest.mark.asyncio
    async def test_a_final_answer_is_answered(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("s", "c1"), _observation("c1")])
        await log.append([_step("done")])
        assert log.turn.answered is True

    @pytest.mark.asyncio
    async def test_a_user_turn_after_a_final_answer_is_not_answered(self) -> None:
        log = SessionLog()
        await log.append([_user("a"), _step("done"), _user("b")])
        assert log.turn.step is None
        assert log.turn.answered is False

    @pytest.mark.asyncio
    async def test_a_correction_does_not_hide_the_step(self) -> None:
        log = SessionLog()
        correction = Commit("correction", Message.user("x"))
        await log.append([_step("s", "c1"), correction])
        assert _states(log) == ["may_have_started"]

    @pytest.mark.asyncio
    async def test_a_range_leaves_the_fold_reading_the_records(self) -> None:
        log = SessionLog()
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.append([Range(0, 2, "compaction", messages=(Message.user("s"),))])
        assert _states(log) == ["settled"]

    @pytest.mark.asyncio
    async def test_the_latest_pending_states_what_waits(self) -> None:
        """An Ask's answers are the latest round's, so a second round asks again."""
        log = SessionLog()
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        await log.append([_yes("r1")])
        await log.append(
            [_pending(PendingCall("c1", requests=(_ask("r2", "Again?"),)))]
        )
        assert _states(log) == ["paused"]
        assert [request.request_id for request in log.pending] == ["r2"]

    @pytest.mark.asyncio
    async def test_an_answered_call_stays_answered_behind_a_later_pass(self) -> None:
        log = SessionLog()
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        await log.append([_yes("r1")])
        await log.append([_pending(PendingCall("c1"))])
        assert _states(log) == ["answered"]

    @pytest.mark.asyncio
    async def test_the_same_answer_again_changes_nothing(self) -> None:
        log = SessionLog()
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        await log.append([_yes("r1")])
        await log.append([_yes("r1")])
        assert log.pending == ()
        assert _states(log) == ["answered"]


class TestPendingRead:
    @pytest.mark.asyncio
    async def test_it_reads_what_waits_with_no_run(self) -> None:
        log = SessionLog()
        assert log.pending == ()
        request = _ask("r1")
        await log.append(
            [
                _user("a"),
                _step("s", "c1"),
                _pending(PendingCall("c1", requests=(request,))),
            ]
        )
        assert log.pending == (request,)

    @pytest.mark.asyncio
    async def test_answering_clears_it(self) -> None:
        log = SessionLog()
        await log.append(
            [
                _step("s", "c1", "c2"),
                _pending(
                    PendingCall("c1", requests=(_ask("r1"),)),
                    PendingCall("c2", requests=(_ask("r2"),)),
                ),
            ]
        )
        await log.append([_yes("r1")])
        assert [request.request_id for request in log.pending] == ["r2"]
        await log.append([_yes("r2")])
        assert log.pending == ()

    @pytest.mark.asyncio
    async def test_a_rewound_puts_a_pending_out_of_scope(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        assert len(log.pending) == 1
        await log.rewind(mark)
        assert log.pending == ()
        assert log.turn.unfinished is False

    @pytest.mark.asyncio
    async def test_a_reset_puts_a_pending_out_of_scope(self) -> None:
        log = SessionLog()
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        await log.reset()
        assert log.pending == ()
        assert log.turn.unfinished is False

    @pytest.mark.asyncio
    async def test_rewinding_to_a_paused_position_brings_the_pause_back(self) -> None:
        log = SessionLog()
        request = _ask("r1")
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(request,)))]
        )
        paused = log.position
        await log.append([_yes("r1")])
        await log.append([_observation("c1")])
        assert log.pending == ()
        assert _texts(log) == ["s", "result of c1"]
        await log.rewind(paused)
        assert log.pending == (request,)
        assert _texts(log) == []
        assert _states(log) == ["paused"]

    @pytest.mark.asyncio
    async def test_a_rewind_after_a_reset_brings_the_pause_back(self) -> None:
        log = SessionLog()
        request = _ask("r1")
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(request,)))]
        )
        paused = log.position
        await log.reset()
        await log.rewind(paused)
        assert log.pending == (request,)

    @pytest.mark.asyncio
    async def test_it_reads_the_same_pause_from_the_records_alone(self) -> None:
        """A later process holding the same records reads the same pause."""
        log = SessionLog()
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        documents = json.loads(json.dumps([r.to_dict() for r in log.records]))
        later = tuple(record_from_dict(document) for document in documents)
        replay = SessionLog()
        await replay.append(list(later))
        assert replay.pending == log.pending


class TestPublishing:
    @pytest.mark.asyncio
    async def test_every_record_type_reaches_a_bound_bus(self) -> None:
        bus = AgentEventBus()
        seen: List[FairlibEvent] = []
        bus.subscribe_all(seen.append)
        log = SessionLog()
        log.bind_event_bus(bus)
        await log.append(
            [
                _user("a"),
                _step("s", "c1"),
                Status(SessionStatus.RUNNING),
                _pending(PendingCall("c1", requests=(_ask("r1"),))),
            ]
        )
        await log.append([_yes("r1")])
        await log.append([Range(0, 1, "trim")])
        await log.rewind(0)
        await log.reset()
        assert seen == list(log.records)
        assert {type(event) for event in seen} == set(SESSION_RECORD_TYPES)
        assert all(event.session_id == log.session_id for event in seen)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cls", SESSION_RECORD_TYPES)
    async def test_a_subscriber_can_name_each_record_type(self, cls: type) -> None:
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe(cls, seen.append)
        log = SessionLog()
        log.bind_event_bus(bus)
        await log.append(
            [
                _user("a"),
                _step("s", "c1"),
                Status(SessionStatus.RUNNING),
                _pending(PendingCall("c1", requests=(_ask("r1"),))),
            ]
        )
        await log.append([_yes("r1")])
        await log.append([Range(0, 1, "trim")])
        await log.rewind(0)
        await log.reset()
        assert seen and all(type(event) is cls for event in seen)

    @pytest.mark.asyncio
    async def test_what_is_published_is_what_is_stored(self) -> None:
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe(Commit, seen.append)
        log = SessionLog()
        log.bind_event_bus(bus)
        await log.append([_user("a"), _user("b")])
        assert seen[0] is log.records[0]
        assert [event.position for event in seen] == [0, 1]
        assert [event.boundary for event in seen] == [False, True]

    @pytest.mark.asyncio
    async def test_a_subscriber_reads_the_record_it_was_told_of(self) -> None:
        """Publishing follows the write, so a subscriber's read sees the record."""
        bus = AgentEventBus()
        positions: List[int] = []
        log = SessionLog()
        bus.subscribe(Commit, lambda event: positions.append(log.position))
        log.bind_event_bus(bus)
        await log.append([_user("a"), _user("b")])
        assert positions == [2, 2]

    @pytest.mark.asyncio
    async def test_a_refused_append_publishes_nothing(self) -> None:
        bus = AgentEventBus()
        seen: List[Any] = []
        bus.subscribe_all(seen.append)
        log = SessionLog()
        log.bind_event_bus(bus)
        with pytest.raises(InvalidAgentInputError):
            await log.append([_user("a"), Rewound(7)])
        assert seen == []

    @pytest.mark.asyncio
    async def test_a_log_with_no_bus_publishes_to_nobody(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        assert len(log.records) == 1
        assert "no bus" in (SessionLog.__doc__ or "")

    @pytest.mark.asyncio
    async def test_a_later_bind_replaces_the_bus(self) -> None:
        first, second = AgentEventBus(), AgentEventBus()
        one: List[Any] = []
        two: List[Any] = []
        first.subscribe_all(one.append)
        second.subscribe_all(two.append)
        log = SessionLog()
        log.bind_event_bus(first)
        await log.append([_user("a")])
        log.bind_event_bus(second)
        await log.append([_user("b")])
        assert (len(one), len(two)) == (1, 1)


class TestRootExports:
    @pytest.mark.parametrize(
        "name",
        [
            "SessionLog",
            "TranscriptView",
            "NeedsInput",
            "InputRequest",
            "InputResponse",
            "ResumeInput",
        ],
    )
    def test_a_reader_imports_it_from_the_root(self, name: str) -> None:
        assert name in fairlib.__all__
        assert getattr(fairlib, name) is not None

    @pytest.mark.parametrize(
        "name",
        ["Commit", "Range", "Rewound", "Reset", "Status", "Pending", "Answered"],
    )
    def test_a_record_is_the_same_class_at_the_root_and_in_its_module(
        self, name: str
    ) -> None:
        """A trace names each record by its class, and a reader imports it from the root."""
        assert name in fairlib.__all__
        assert getattr(fairlib, name) is getattr(fairlib.core.session_records, name)


class TestLastRequest:
    @pytest.mark.asyncio
    async def test_a_scope_with_no_user_turn_reads_none(self) -> None:
        log = SessionLog()
        assert log.last_request is None
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        await log.reset()
        assert log.last_request is None

    @pytest.mark.asyncio
    async def test_an_answered_request_leaves_nothing_to_do(self) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        await log.append([_step("one"), Status(SessionStatus.COMPLETED)])
        assert log.last_request == (None, False)

    @pytest.mark.asyncio
    async def test_a_bare_user_turn_reads_the_position_to_rewind_to(self) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        await log.append([_step("one"), Status(SessionStatus.COMPLETED)])
        boundary = log.position
        await log.append([Status(SessionStatus.RUNNING), _user("lost")])
        await log.append([Status(SessionStatus.FAILED)])
        assert log.last_request == (boundary, False)

    @pytest.mark.asyncio
    async def test_a_request_past_a_settled_step_with_no_answer_reads_unanswered(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.append([Status(SessionStatus.FAILED)])
        assert log.last_request == (None, True)

    @pytest.mark.asyncio
    async def test_a_user_turn_a_memory_added_stands(self) -> None:
        log = SessionLog()
        await log.append([_user("rule")])
        assert log.last_request == (None, False)


class TestStatus:
    @pytest.mark.asyncio
    async def test_an_empty_log_reads_idle(self) -> None:
        log = SessionLog()
        assert log.status is SessionStatus.IDLE
        await log.append([_user("a")])
        assert log.status is SessionStatus.IDLE

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "last",
        [SessionStatus.RUNNING, SessionStatus.COMPLETED, SessionStatus.FAILED],
    )
    async def test_the_last_status_in_scope_is_the_sessions(
        self, last: SessionStatus
    ) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        assert log.status is SessionStatus.RUNNING
        await log.append([_step("one"), Status(last)])
        assert log.status is last

    @pytest.mark.asyncio
    async def test_a_rewound_puts_a_status_out_of_scope(self) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        position = log.position
        await log.append([_step("one"), Status(SessionStatus.COMPLETED)])
        await log.rewind(position)
        assert log.status is SessionStatus.RUNNING
        await log.reset()
        assert log.status is SessionStatus.IDLE

    @pytest.mark.asyncio
    async def test_a_purge_keeps_the_status(self) -> None:
        log = SessionLog()
        await log.append([Status(SessionStatus.RUNNING), _user("a")])
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.append([_step("done"), Status(SessionStatus.COMPLETED)])
        await log.purge()
        assert log.status is SessionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_last_status_is_the_record_status_reads(self) -> None:
        log = SessionLog()
        assert log.last_status is None
        await log.append([_user("a")])
        assert log.last_status is None
        await log.append([Status(SessionStatus.RUNNING, {"course": "math142"})])
        assert log.last_status is log.records[-1]
        assert log.last_status.metadata == {"course": "math142"}
        assert log.status is SessionStatus.RUNNING

    def test_status_is_read_with_no_run(self) -> None:
        assert isinstance(inspect.getattr_static(SessionLog, "status"), property)


def _tainted(record: Commit, taint: Taint) -> Commit:
    return replace(record, taint=taint)


async def _rewritten(log: SessionLog, messages: Sequence[Message], cause: Any) -> Range:
    change = fairlib.core.session_log._rewrite(log.records, messages, cause)
    assert change is not None
    await log.append([change])
    return change


class TestTaint:
    """The view reads the strongest taint of what it reads, and a Range never lowers it."""

    @pytest.mark.asyncio
    async def test_an_empty_view_reads_clean(self) -> None:
        log = SessionLog()
        assert TranscriptView(log).taint is Taint.CLEAN
        await log.append([Status(SessionStatus.RUNNING)])
        assert TranscriptView(log).taint is Taint.CLEAN

    @pytest.mark.asyncio
    async def test_the_view_reads_the_strongest_taint_of_its_records(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        assert TranscriptView(log).taint is Taint.CLEAN
        await log.append([_tainted(_step("s", "c1"), Taint.CLEAN)])
        await log.append([_tainted(_observation("c1"), Taint.UNTRUSTED)])
        assert TranscriptView(log).taint is Taint.UNTRUSTED
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_record_that_says_nothing_reads_unknown(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN), _user("b")])
        assert TranscriptView(log).taint is Taint.UNKNOWN

    @pytest.mark.asyncio
    async def test_what_the_view_leaves_out_does_not_count(self) -> None:
        """An unsettled step and an orphaned observation are not read."""
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_step("s", "c1", "c2"), Taint.UNTRUSTED)])
        await log.append([_tainted(_observation("c1"), Taint.UNTRUSTED)])
        assert _texts(log) == ["a"]
        assert TranscriptView(log).taint is Taint.CLEAN

    @pytest.mark.asyncio
    async def test_a_rewind_or_a_reset_reads_what_is_left(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        mark = log.position
        await log.append([_tainted(_step("s", "c1"), Taint.CLEAN)])
        await log.append([_tainted(_observation("c1"), Taint.UNTRUSTED)])
        assert TranscriptView(log).taint is Taint.UNTRUSTED
        await log.rewind(mark)
        assert TranscriptView(log).taint is Taint.CLEAN
        await log.append([_tainted(_user("b"), Taint.UNTRUSTED)])
        await log.reset()
        assert TranscriptView(log).taint is Taint.CLEAN

    @pytest.mark.asyncio
    async def test_a_ranges_literal_messages_keep_its_taint(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        literal = Message.user("summary", provenance=Provenance.SUMMARY)
        await log.append([Range(0, 1, "compaction", (literal,), taint=Taint.UNTRUSTED)])
        assert _texts(log) == ["summary", "b"]
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_range_that_drops_its_span_still_counts(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_user("b"), Taint.UNTRUSTED)])
        await log.append([Range(1, 2, "trim", taint=Taint.UNTRUSTED)])
        assert _texts(log) == ["a"]
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_trim_takes_the_strongest_taint_it_covers(self) -> None:
        memory = WorkingMemory(max_size=2)
        log = memory.session_log
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_step("s", "c1"), Taint.CLEAN)])
        await log.append([_tainted(_observation("c1"), Taint.UNTRUSTED)])
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        await log.append([_tainted(_step("t"), Taint.CLEAN)])
        await memory.trim()
        trims = [record for record in log.records if isinstance(record, Range)]
        assert [trim.taint for trim in trims] == [Taint.UNTRUSTED]
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_summary_never_lowers_the_taint_it_replaces(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_step("s", "c1"), Taint.CLEAN)])
        await log.append([_tainted(_observation("c1"), Taint.UNTRUSTED)])
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        view = TranscriptView(log).messages
        summary = Message.user("summary", provenance=Provenance.SUMMARY)
        change = await _rewritten(log, [summary, view[-1]], "compaction")
        assert change.taint is Taint.UNTRUSTED
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_summary_of_clean_turns_reads_clean(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        view = TranscriptView(log).messages
        summary = Message.user("summary", provenance=Provenance.SUMMARY)
        change = await _rewritten(log, [summary, view[-1]], "compaction")
        assert change.taint is Taint.CLEAN
        assert TranscriptView(log).taint is Taint.CLEAN

    @pytest.mark.asyncio
    async def test_a_range_over_an_emptied_span_keeps_its_taint(self) -> None:
        """A later Range covering where an earlier one dropped everything keeps that one's taint."""
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_user("b"), Taint.UNTRUSTED)])
        await log.append([_tainted(_user("c"), Taint.CLEAN)])
        await log.append([Range(1, 2, "trim", taint=Taint.UNTRUSTED)])
        summary = Message.user("summary", provenance=Provenance.SUMMARY)
        change = await _rewritten(log, [summary], "compaction")
        assert (change.from_position, change.to_position) == (0, 3)
        assert change.taint is Taint.UNTRUSTED
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_a_re_ground_reads_untrusted(self) -> None:
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        file_text = Message.user("file body", provenance=Provenance.RE_GROUND)
        change = await _rewritten(
            log, [*TranscriptView(log).messages, file_text], "re-ground"
        )
        assert change.taint is Taint.UNTRUSTED
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    @pytest.mark.asyncio
    async def test_file_text_a_compaction_writes_reads_untrusted(self) -> None:
        """Re-grounded text is file text whichever write carries it."""
        log = SessionLog()
        await log.append([_tainted(_user("a"), Taint.CLEAN)])
        await log.append([_tainted(_user("b"), Taint.CLEAN)])
        file_text = Message.user("file body", provenance=Provenance.RE_GROUND)
        summary = Message.user("summary", provenance=Provenance.SUMMARY)
        change = await _rewritten(log, [summary, file_text], "compaction")
        assert change.taint is Taint.UNTRUSTED
        assert TranscriptView(log).taint is Taint.UNTRUSTED

    def test_a_message_a_memory_is_handed_reads_unknown(self) -> None:
        """add_message says nothing of where the text came from."""
        memory = WorkingMemory()
        memory.add_message(Message.user("hi"))
        memory.add_message(Message.assistant("hello"))
        commits = [r for r in memory.session_log.records if isinstance(r, Commit)]
        assert [commit.taint for commit in commits] == [Taint.UNKNOWN] * 2
        assert TranscriptView(memory.session_log).taint is Taint.UNKNOWN

    @pytest.mark.asyncio
    @pytest.mark.parametrize("before", [Taint.CLEAN, Taint.UNKNOWN, Taint.UNTRUSTED])
    @pytest.mark.parametrize("keep", [1, 2])
    async def test_replace_history_never_lowers_the_views_taint(
        self, before: Taint, keep: int
    ) -> None:
        """A rollback or a load rewrites the same log, so the view is never less tainted."""
        memory = WorkingMemory()
        await memory.session_log.append(
            [_tainted(_user("a"), before), _tainted(_user("b"), Taint.CLEAN)]
        )
        view = TranscriptView(memory.session_log)
        assert view.taint is before
        memory.replace_history(memory.stored_history()[:keep])
        assert view.taint is max(before, Taint.UNKNOWN)
        commits = [r for r in memory.session_log.records if isinstance(r, Commit)]
        assert [c.taint for c in commits[2:]] == [max(before, Taint.UNKNOWN)] * keep

    def test_a_restore_into_an_empty_log_reads_unknown(self) -> None:
        """Nothing says where restored messages came from."""
        memory = WorkingMemory()
        memory.replace_history([Message.user("hi"), Message.assistant("hello")])
        commits = [r for r in memory.session_log.records if isinstance(r, Commit)]
        assert [commit.taint for commit in commits] == [Taint.UNKNOWN] * 2
        assert TranscriptView(memory.session_log).taint is Taint.UNKNOWN


async def _log_trimmed_then_compacted() -> SessionLog:
    """A log whose view reads past a trim Range and a compaction Range in effect."""
    log = SessionLog()
    await log.append([Status(SessionStatus.RUNNING), _user("a")])
    await log.append([_step("s1", "c1")])
    await log.append([_observation("c1")])
    await log.append([_user("b")])
    await log.append([Range(1, 4, "trim")])
    await log.append([_user("c")])
    summary = Message.user("summary of b", provenance=Provenance.SUMMARY)
    await log.append([Range(4, 5, "compaction", messages=(summary,))])
    await log.append([Status(SessionStatus.COMPLETED)])
    return log


async def _log_with_a_range_no_longer_in_effect() -> SessionLog:
    """A Range whose span a later Range takes no longer counts, nor what it covered."""
    log = SessionLog()
    await log.append([_user(f"u{index}") for index in range(6)])
    await log.append([Range(2, 6, "trim")])
    summary = Message.user("summary", provenance=Provenance.SUMMARY)
    await log.append([Range(1, 3, "compaction", messages=(summary,))])
    return log


async def _log_rewound_and_reset() -> SessionLog:
    log = SessionLog()
    await log.append([_user("old")])
    await log.reset()
    await log.append([Status(SessionStatus.RUNNING), _user("a")])
    mark = log.position
    await log.append([_user("dropped")])
    await log.rewind(mark)
    await log.append([_pending(), _yes("r1"), _user("b")])
    return log


async def _log_held_by_a_window() -> SessionLog:
    memory = WorkingMemory(max_size=3)
    for index in range(7):
        memory.add_message(Message.user(f"m{index}"))
        memory.add_message(Message.assistant(f"r{index}"))
    return memory.session_log


_READ_LOGS = {
    "trim and compaction": _log_trimmed_then_compacted,
    "range no longer in effect": _log_with_a_range_no_longer_in_effect,
    "rewound and reset": _log_rewound_and_reset,
    "window": _log_held_by_a_window,
}


def _fold_of(records: Sequence[Any]) -> Any:
    folded = fairlib.core.session_log._fold_all(records)
    groups, ranges = folded.groups, folded.ranges
    messages = [message for group in groups for message in group.messages]
    return messages, fairlib.core.session_log._strongest(groups, ranges)


class TestRecordsTheViewReads:
    """The records a run's start names: folding them reads what folding the whole log reads."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", sorted(_READ_LOGS))
    async def test_they_fold_to_the_view_and_its_taint(self, name: str) -> None:
        log = await _READ_LOGS[name]()
        read = fairlib.core.session_log._records_the_view_reads(log.records)
        assert _fold_of(read) == _fold_of(log.records)
        assert len(read) < len(log.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", sorted(_READ_LOGS))
    async def test_they_and_every_later_record_fold_as_the_whole_log(
        self, name: str
    ) -> None:
        """A trim written after them names log positions, and still folds the same."""
        log = await _READ_LOGS[name]()
        read = fairlib.core.session_log._records_the_view_reads(log.records)
        earlier = len(log.records)
        await log.append([_user("next")])
        await log.append([_step("s9", "c9")])
        await log.append([_observation("c9")])
        from fairlib.modules.memory.compactors import WindowCompactor

        trim = await log.compact(WindowCompactor(2), TranscriptView(log))
        assert trim is not None
        later = log.records[earlier:]
        assert _fold_of((*read, *later)) == _fold_of(log.records)

    @pytest.mark.asyncio
    async def test_they_leave_out_what_a_range_in_effect_covers(self) -> None:
        log = await _log_trimmed_then_compacted()
        read = fairlib.core.session_log._records_the_view_reads(log.records)
        assert [(type(r).__name__, r.position) for r in read] == [
            ("Status", 0),
            ("Range", 5),
            ("Commit", 6),
            ("Range", 7),
            ("Status", 8),
        ]

    @pytest.mark.asyncio
    async def test_a_transcript_view_names_them_as_a_read_only_tuple(self) -> None:
        """TranscriptView.records reads them past a trim and a compaction in effect."""
        log = await _log_trimmed_then_compacted()
        view = TranscriptView(log)
        assert isinstance(view.records, tuple)
        assert [(type(r).__name__, r.position) for r in view.records] == [
            ("Status", 0),
            ("Range", 5),
            ("Commit", 6),
            ("Range", 7),
            ("Status", 8),
        ]
        assert all(any(r is held for held in log.records) for r in view.records)
        assert _fold_of(view.records) == _fold_of(log.records)
        assert inspect.getattr_static(TranscriptView, "records").fset is None
        await log.append([_user("d")])
        assert view.records[-1].position == 9

    @pytest.mark.asyncio
    async def test_a_range_no_longer_in_effect_goes_with_what_it_covered(
        self,
    ) -> None:
        log = await _log_with_a_range_no_longer_in_effect()
        read = fairlib.core.session_log._records_the_view_reads(log.records)
        assert [(type(r).__name__, r.position) for r in read] == [
            ("Commit", 0),
            ("Range", 7),
        ]

    @pytest.mark.asyncio
    async def test_they_keep_status_pending_and_answered_and_drop_moves(
        self,
    ) -> None:
        log = await _log_rewound_and_reset()
        read = fairlib.core.session_log._records_the_view_reads(log.records)
        assert [type(r).__name__ for r in read] == [
            "Status",
            "Commit",
            "Pending",
            "Answered",
            "Commit",
        ]
        assert all(r in log.records for r in read)


def _running() -> Status:
    return Status(SessionStatus.RUNNING)


def _completed() -> Status:
    return Status(SessionStatus.COMPLETED)


def _positions(log: SessionLog) -> List[int]:
    return [record.position for record in log.records]


def _folds(log: SessionLog) -> Any:
    view = TranscriptView(log)
    return (view.messages, view.taint, log.last_request, log.turn, log.pending)


async def _settled_pause(log: SessionLog) -> None:
    """A turn that paused on c1, was answered and settled: user, step, Pending, Answered, observation, answer."""
    await log.append([_user("a")])
    await log.append(
        [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
    )
    await log.append([_yes("r1")])
    await log.append([_observation("c1"), _step("one")])


class TestRewindGapRule:
    @pytest.mark.asyncio
    async def test_a_rewind_to_a_position_past_a_purged_record_is_refused(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append([_step("one")])
        await log.reset()
        await log.append([_user("b")])
        await log.purge()
        assert _positions(log) == [2, 3]
        before = log.records
        for target in (mark, 2):
            with pytest.raises(InvalidAgentInputError, match="dropped"):
                await log.rewind(target)
        assert log.records == before
        await log.rewind(0)

    @pytest.mark.asyncio
    async def test_a_rewind_to_a_position_past_a_range_covered_gap_stands(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_step("one")])
        await log.append([_user("b")])
        await log.append([_step("two")])
        await log.append([Range(0, 2, "trim")])
        mark = log.position
        await log.append([_user("c")])
        await log.purge()
        assert _positions(log) == [2, 3, 4, 5]
        await log.rewind(mark)
        assert _texts(log) == ["b", "two"]

    @pytest.mark.asyncio
    async def test_a_rewind_whose_view_reads_only_kept_records_can_still_be_refused(
        self,
    ) -> None:
        """The check reads gaps and cannot tell a dropped Pending from a dropped commit."""
        log = SessionLog()
        await _settled_pause(log)
        mark = log.position
        await log.append([_user("b")])
        view_at_mark = ["a", "s", "result of c1", "one"]
        await log.purge()
        assert _positions(log) == [0, 1, 4, 5, 6]
        with pytest.raises(InvalidAgentInputError, match="dropped"):
            await log.rewind(mark)
        await log.rewind(1)
        assert _texts(log) == view_at_mark[:1]

    @pytest.mark.asyncio
    async def test_a_fork_is_held_to_the_same_rule(self) -> None:
        log = SessionLog()
        await _settled_pause(log)
        mark = log.position
        await log.purge()
        with pytest.raises(InvalidAgentInputError, match="dropped"):
            await log.fork("other", mark)
        child = await log.fork("other", 1)
        assert _texts(child) == ["a"]

    @pytest.mark.asyncio
    async def test_a_rewind_to_the_target_of_a_rewound_whose_tail_was_purged_stands(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        mark = log.position
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.rewind(mark)
        await log.append([_user("b")])
        await log.purge()
        assert _positions(log) == [0, 3, 4]
        await log.rewind(mark)
        assert _texts(log) == ["a"]


class TestPurge:
    @pytest.mark.asyncio
    async def test_purge_drops_what_the_view_no_longer_reads(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_step("s", "c1"), _observation("c1")])
        await log.append([_step("one")])
        await log.append([_user("b")])
        await log.append([Range(0, 3, "trim")])
        view = TranscriptView(log).messages
        await log.purge()
        assert _positions(log) == [3, 4, 5]
        assert TranscriptView(log).messages == view
        assert TranscriptView(log).records == log.records

    @pytest.mark.asyncio
    async def test_purge_keeps_the_unfinished_turn(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_step("one")])
        await log.reset()
        await log.append([_user("b")])
        await log.append(
            [
                _step("s", "c1", "c2"),
                _pending(PendingCall("c1", requests=(_ask("r1"),))),
            ]
        )
        await log.append([_yes("r1")])
        await log.append([_observation("c2")])
        before = _folds(log)
        await log.purge()
        assert _positions(log) == [2, 3, 4, 5, 6, 7]
        assert _folds(log) == before
        assert _states(log) == ["answered", "settled"]

    @pytest.mark.asyncio
    async def test_purge_keeps_the_last_scope_move_and_the_statuses_after_it(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_running(), _user("a")])
        await log.append([_step("one"), _completed()])
        await log.reset()
        await log.append([_running(), _user("b")])
        await log.reset()
        await log.append([_running(), _user("c")])
        await log.append([_step("three"), _completed()])
        await log.purge()
        assert _positions(log) == [7, 8, 9, 10, 11]
        assert isinstance(log.records[0], Reset)
        assert [type(r).__name__ for r in log.records[1:]] == [
            "Status",
            "Commit",
            "Commit",
            "Status",
        ]
        assert _texts(log) == ["c", "three"]

    @pytest.mark.asyncio
    async def test_purge_keeps_every_status_when_nothing_moved_the_scope(
        self,
    ) -> None:
        log = SessionLog()
        await log.append([_running(), _user("a")])
        await log.append([_step("one"), _completed()])
        await log.append([_running(), _user("b")])
        await log.append([_step("two"), _completed()])
        await log.purge()
        assert _positions(log) == list(range(8))

    @pytest.mark.asyncio
    async def test_purge_drops_a_settled_turns_pending_and_answered(self) -> None:
        log = SessionLog()
        await _settled_pause(log)
        before = _folds(log)
        await log.purge()
        assert _positions(log) == [0, 1, 4, 5]
        assert _folds(log) == before

    @pytest.mark.asyncio
    async def test_purge_keeps_the_last_record(self) -> None:
        """The store's position stands on the last record, so it stays held."""
        log = SessionLog()
        await log.append([_user("a")])
        await log.append(
            [_step("s", "c1"), _pending(PendingCall("c1", requests=(_ask("r1"),)))]
        )
        await log.append([_observation("c1")])
        await log.append([_yes("r1")])
        await log.purge()
        assert _positions(log) == [0, 1, 3, 4]
        assert log.position == 5

    @pytest.mark.asyncio
    async def test_a_secret_still_in_the_view_survives_a_purge(self) -> None:
        log = SessionLog()
        await log.append([_user("the secret")])
        await log.append([_step("one")])
        await log.purge()
        assert _texts(log) == ["the secret", "one"]
        await log.reset()
        await log.purge()
        assert _positions(log) == [2]
        assert "the secret" not in json.dumps([r.to_dict() for r in log.records])

    @pytest.mark.asyncio
    async def test_purge_then_rewind_to_a_dropped_position_is_refused(self) -> None:
        log = SessionLog()
        await log.append([_user("a")])
        await log.append([_step("one")])
        mark = log.position
        await log.reset()
        await log.purge()
        with pytest.raises(InvalidAgentInputError, match="dropped"):
            await log.rewind(mark)

    @pytest.mark.asyncio
    async def test_a_purged_log_folds_as_before(self) -> None:
        """The view, the taint, last_request, the turn and pending read the same once purged."""
        log = SessionLog()
        await log.append([_running(), _user("a")])
        await log.append(
            [_tainted(_step("s", "c1"), Taint.UNTRUSTED), _observation("c1")]
        )
        await log.append([_step("one"), _completed()])
        await log.append([_running(), _user("lost")])
        await log.append([Status(SessionStatus.FAILED)])
        rewind_to, _ = log.last_request
        await log.append([Rewound(rewind_to), _running(), _user("b")])
        await log.append([Range(0, 4, "trim")])
        await log.append(
            [_step("t", "c2"), _pending(PendingCall("c2", requests=(_ask("r2"),)))]
        )
        await log.append([Status(SessionStatus.INTERRUPTED)])
        before = _folds(log)
        assert before[2] == (None, False)
        assert before[4] != ()

        await log.purge()

        assert _positions(log) == [0, 4, 5, 9, 10, 11, 12, 13, 14, 15]
        assert _folds(log) == before
        await log.purge()
        assert _folds(log) == before

    @pytest.mark.asyncio
    async def test_a_bare_user_turn_reads_the_same_rewind_target_after_a_purge(
        self,
    ) -> None:
        """The fold reads the turn's append by position, where a list index would miss."""
        log = SessionLog()
        await log.append([_running(), _user("a")])
        await log.append([_step("one"), _completed()])
        await log.reset()
        await log.append([_running(), _user("lost")])
        await log.append([Status(SessionStatus.FAILED)])
        assert log.last_request == (5, False)
        await log.purge()
        assert _positions(log) == [4, 5, 6, 7]
        assert log.last_request == (5, False)
        await log.rewind(5)
        assert _texts(log) == []

    @pytest.mark.asyncio
    async def test_a_purge_writes_nothing_and_publishes_nothing(self) -> None:
        log = SessionLog()
        bus = AgentEventBus()
        log.bind_event_bus(bus)
        await log.append([_user("a")])
        await log.append([_step("one")])
        await log.reset()
        heard: List[Any] = []
        bus.subscribe_all(heard.append)
        await log.purge()
        assert heard == []
        assert log.position == 3


class TestPublishedRecordsAreFrozen:
    @pytest.mark.asyncio
    async def test_a_subscriber_cannot_change_the_log_through_a_published_record(
        self,
    ) -> None:
        log = SessionLog()
        bus = AgentEventBus()
        log.bind_event_bus(bus)
        heard: List[Commit] = []
        bus.subscribe(Commit, heard.append)
        message = Message.user("a", metadata={"tags": ["x"], "by": {"name": "me"}})
        await log.append([Commit("user", message)])
        (record,) = heard
        with pytest.raises(TypeError):
            record.message.metadata["by"]["name"] = "them"
        assert not hasattr(record.message.metadata["tags"], "append")
        assert TranscriptView(log).messages[0].metadata["by"]["name"] == "me"
        assert tuple(TranscriptView(log).messages[0].metadata["tags"]) == ("x",)
