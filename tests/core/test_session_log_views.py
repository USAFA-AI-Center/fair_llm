# <NOT_REVIEWED>
"""The one orphan rule: atomic groups, a trim that takes them whole, and the read."""

from typing import List

import pytest

from fairlib.core.message import Message, Provenance, ToolCallBlock
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Range
from fairlib.modules.memory.base import WorkingMemory


def _user(text: str) -> Commit:
    return Commit("user", Message.user(text))


def _step(text: str, *call_ids: str) -> Commit:
    return Commit("step", Message.assistant(text), call_ids=call_ids)


def _observed(text: str) -> Message:
    return Message.user(text, provenance=Provenance.OBSERVATION)


def _observation(call_id: str) -> Commit:
    return Commit("observation", _observed(f"result {call_id}"), call_ids=(call_id,))


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log).messages]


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
        assert TranscriptView(log).messages == (turn,)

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
        memory = WorkingMemory(max_size=4)
        log = memory.session_log
        await log.append([_user("q1"), _step("s1", "a"), _observation("a")])
        await log.append([_step("f1")])
        await log.append([_user("q2"), _step("s2", "b"), _observation("b")])
        await memory.trim()
        assert _texts(log) == ["f1", "q2", "s2", "result b"]
        (trim,) = _ranges(log)
        assert (trim.cause, trim.from_position, trim.to_position) == ("trim", 0, 3)
        assert trim.messages == ()

    @pytest.mark.asyncio
    async def test_a_window_that_would_cut_a_pair_reads_under_its_size(self):
        memory = WorkingMemory(max_size=4)
        log = memory.session_log
        await log.append(
            [
                _user("q"),
                _step("s1", "a"),
                _observation("a"),
                _step("s2", "b"),
                _observation("b"),
            ]
        )
        await memory.trim()
        assert _texts(log) == ["q", "s2", "result b"]

    @pytest.mark.asyncio
    async def test_the_request_stays_while_the_groups_around_it_go(self):
        memory = WorkingMemory(max_size=4)
        log = memory.session_log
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
        await memory.trim()
        assert _texts(log) == ["q2", "s3", "result c"]
        assert memory.get_history()[0].text == "q2"

    @pytest.mark.asyncio
    async def test_a_window_too_small_for_the_request_and_newest_group_reads_over_it(
        self,
    ):
        memory = WorkingMemory(max_size=2)
        log = memory.session_log
        await log.append(
            [_user("q"), _step("s", "a", "b"), _observation("a"), _observation("b")]
        )
        await memory.trim()
        assert _texts(log) == ["q", "s", "result a", "result b"]
        assert _ranges(log) == []

    @pytest.mark.asyncio
    async def test_a_trimmed_view_trims_again_from_where_it_stands(self):
        memory = WorkingMemory(max_size=3)
        log = memory.session_log
        for index in range(4):
            await log.append([_user(f"q{index}"), _step(f"f{index}")])
            await memory.trim()
        assert _texts(log) == ["f2", "q3", "f3"]
        assert [record.cause for record in _ranges(log)] == ["trim"] * 3
