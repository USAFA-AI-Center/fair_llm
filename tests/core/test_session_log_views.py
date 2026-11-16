# tests/core/test_session_log_views.py
"""The one orphan rule: atomic groups, a trim that takes them whole, and the read."""

from typing import List

import pytest

from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import Message, Provenance, ToolCallBlock
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, Range
from fairlib.modules.memory.compactors import WindowCompactor
from tests.core.log_view import TEXT, observation_of, step_of


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _step(text: str, *call_ids: str) -> Commit:
    return step_of(text, *call_ids)


def _observed(text: str) -> Message:
    return Message.user(text, provenance=Provenance.OBSERVATION)


def _observation(call_id: str) -> Commit:
    return observation_of(call_id, f"result {call_id}")


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log, TEXT).messages]


def _ranges(log: SessionLog) -> List[Range]:
    return [record for record in log.records if isinstance(record, Range)]


class TestTheRead:
    @pytest.mark.asyncio
    async def test_a_literal_observation_after_a_user_turn_is_left_out(self):
        log = SessionLog()
        await log.append([_user("hi")])
        end = log.position
        await log.append([Range(end, end, "compaction", (_observed("stray"),))])
        assert _texts(log) == ["hi"]

    @pytest.mark.asyncio
    async def test_a_literal_observation_after_its_assistant_turn_reads(self):
        log = SessionLog()
        await log.append([_user("hi")])
        end = log.position
        literal = (Message.assistant("calling"), _observed("result"))
        await log.append([Range(end, end, "compaction", literal)])
        assert _texts(log) == ["hi", "calling", "result"]

    @pytest.mark.asyncio
    async def test_a_literal_observation_of_a_call_the_turn_does_not_hold_is_left_out(
        self,
    ):
        log = SessionLog()
        turn = Message("assistant", (ToolCallBlock("a", "f", {}),))
        stray = Message.tool_result("b", "result b")
        stray = Message(stray.role, stray.content, provenance=Provenance.OBSERVATION)
        await log.append([Range(0, 0, "compaction", (turn, stray))])
        assert TranscriptView(log, TEXT).messages == (turn,)

    @pytest.mark.asyncio
    async def test_an_observation_whose_step_a_range_covered_is_left_out(self):
        log = SessionLog()
        await log.append([_user("q"), _step("s", "a"), _observation("a")])
        await log.append([Range(1, 2, "trim")])
        assert _texts(log) == ["q"]

    @pytest.mark.asyncio
    async def test_a_range_over_an_observation_takes_its_step_out_too(self):
        log = SessionLog()
        await log.append([_user("q"), _step("s", "a"), _observation("a")])
        await log.append([Range(2, 3, "trim")])
        assert _texts(log) == ["q"]


class TestTheTrim:
    @pytest.mark.asyncio
    async def test_a_trim_removes_whole_groups_oldest_first(self):
        window = WindowCompactor(max_size=4)
        log = SessionLog()
        await log.append([_user("q1"), _step("s1", "a"), _observation("a")])
        await log.append([_step("f1")])
        await log.append([_user("q2"), _step("s2", "b"), _observation("b")])
        await log.compact(window, TranscriptView(log, TEXT))
        assert _texts(log) == ["f1", "q2", "s2", "result b"]
        (trim,) = _ranges(log)
        assert (trim.cause, trim.from_position, trim.to_position) == ("trim", 0, 3)
        assert trim.messages == ()

    @pytest.mark.asyncio
    async def test_a_window_that_would_cut_a_pair_reads_under_its_size(self):
        window = WindowCompactor(max_size=4)
        log = SessionLog()
        await log.append(
            [
                _user("q"),
                _step("s1", "a"),
                _observation("a"),
                _step("s2", "b"),
                _observation("b"),
            ]
        )
        await log.compact(window, TranscriptView(log, TEXT))
        assert _texts(log) == ["q", "s2", "result b"]

    @pytest.mark.asyncio
    async def test_the_request_stays_while_the_groups_around_it_go(self):
        window = WindowCompactor(max_size=4)
        log = SessionLog()
        await log.append([_user("q1"), _step("f1")])
        await log.append(
            [
                _user("q2"),
                _step("s1", "a"),
                _observation("a"),
                _step("s2", "b"),
                _observation("b"),
                _step("s3", "c"),
                _observation("c"),
            ]
        )
        await log.compact(window, TranscriptView(log, TEXT))
        assert _texts(log) == ["q2", "s3", "result c"]
        assert TranscriptView(log, TEXT).messages[0].text == "q2"

    @pytest.mark.asyncio
    async def test_a_window_too_small_for_the_request_and_newest_group_reads_over_it(
        self,
    ):
        window = WindowCompactor(max_size=2)
        log = SessionLog()
        await log.append(
            [_user("q"), _step("s", "a", "b"), _observation("a"), _observation("b")]
        )
        await log.compact(window, TranscriptView(log, TEXT))
        assert _texts(log) == ["q", "s", "result a", "result b"]
        assert _ranges(log) == []

    @pytest.mark.asyncio
    async def test_a_trimmed_view_trims_again_from_where_it_stands(self):
        window = WindowCompactor(max_size=3)
        log = SessionLog()
        for index in range(4):
            await log.append([_user(f"q{index}"), _step(f"f{index}")])
            await log.compact(window, TranscriptView(log, TEXT))
        assert _texts(log) == ["f2", "q3", "f3"]
        assert [record.cause for record in _ranges(log)] == ["trim"] * 3


class _Once(Compactor):
    """A compactor asking for one fixed change."""

    @property
    def id(self) -> str:
        return "once"

    def __init__(self, change: Compaction) -> None:
        self.change = change

    async def compact(self, view: TranscriptView) -> Compaction:
        return self.change


class TestARewriteStoresNoOrphan:
    @pytest.mark.asyncio
    async def test_an_orphan_left_out_of_a_rewrite_never_reads_after_a_later_one(self):
        log = SessionLog()
        await log.append(
            [
                _user("u0"),
                _step("act", "x"),
                _observation("x"),
                _step("a1"),
            ]
        )
        _, _, observation, _ = TranscriptView(log, TEXT).messages
        await log.compact(
            _Once(Compaction(1, 2, (observation,), "snip")), TranscriptView(log, TEXT)
        )
        assert _texts(log) == ["u0", "a1"]
        for record in log.records:
            if isinstance(record, Range):
                assert observation not in record.messages
        summary = Message.assistant("SUM", provenance=Provenance.SUMMARY)
        await log.compact(
            _Once(Compaction(1, 2, (summary,))), TranscriptView(log, TEXT)
        )
        assert _texts(log) == ["u0", "SUM"]
