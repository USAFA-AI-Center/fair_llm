# <NOT_REVIEWED>
"""The shipped memories are views over a session log: a read folds, a write appends."""

from typing import List

import pytest

from fairlib.conformance.partners import MinimalSessionStore
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import Message, Provenance
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, LogRecord, Range, Reset
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory
from tests.fake_adapter import FakeAdapter


def _summarizing(**options) -> SummarizingMemory:
    return SummarizingMemory(ChatModel(FakeAdapter("the summary")), **options)


def _kinds(records: List[LogRecord]) -> List[str]:
    return [
        record.kind if isinstance(record, Commit) else type(record).__name__
        for record in records
    ]


_MEMORIES = [
    pytest.param(lambda: WorkingMemory(max_size=20), id="working"),
    pytest.param(lambda: _summarizing(max_history_length=20), id="summarizing"),
]


class TestAMemoryHoldsNoList:
    @pytest.mark.parametrize("make", _MEMORIES)
    def test_a_read_folds_the_log(self, make):
        memory = make()
        assert isinstance(memory.session_log, SessionLog)
        assert "history" not in vars(memory)
        memory.add_message(Message.user("hello"))
        assert memory.get_history() == list(TranscriptView(memory.session_log).messages)

    @pytest.mark.parametrize("make", _MEMORIES)
    def test_an_edit_of_a_list_it_handed_out_changes_nothing_stored(self, make):
        memory = make()
        memory.add_message(Message.user("hello"))
        got = memory.get_history()
        got.append(Message.assistant("planted"))
        got.clear()
        assert [message.text for message in memory.get_history()] == ["hello"]
        assert [message.text for message in memory.stored_history()] == ["hello"]

    @pytest.mark.parametrize("make", _MEMORIES)
    def test_add_message_appends_a_commit_of_the_message_kind(self, make):
        memory = make()
        memory.add_message(Message.user("the request"))
        memory.add_message(Message.assistant("calling"))
        memory.add_message(Message.user("a result", provenance=Provenance.OBSERVATION))
        memory.add_message(Message.user("fix it", provenance=Provenance.CORRECTION))
        records = list(memory.session_log.records)
        assert _kinds(records) == ["user", "step", "observation", "correction"]
        assert all(record.boundary for record in records)
        assert [message.text for message in memory.get_history()] == [
            "the request",
            "calling",
            "a result",
            "fix it",
        ]

    @pytest.mark.parametrize("make", _MEMORIES)
    def test_clear_appends_reset(self, make):
        memory = make()
        memory.add_message(Message.user("hello"))
        memory.clear()
        assert isinstance(memory.session_log.records[-1], Reset)
        assert memory.get_history() == []
        assert len(memory.session_log.records) == 2

    @pytest.mark.parametrize("make", _MEMORIES)
    def test_replace_history_resets_then_commits_in_one_append(self, make):
        memory = make()
        memory.add_message(Message.user("old"))
        memory.replace_history([Message.user("new"), Message.assistant("answer")])
        records = list(memory.session_log.records)[1:]
        assert _kinds(records) == ["Reset", "user", "step"]
        assert [record.boundary for record in records] == [False, False, True]
        assert [message.text for message in memory.get_history()] == [
            "new",
            "answer",
        ]


class TestWorkingMemoryTrims:
    def test_add_message_holds_the_window_with_a_trim_range(self):
        memory = WorkingMemory(max_size=2)
        for text in ("one", "two", "three"):
            memory.add_message(Message.assistant(text))
        assert [message.text for message in memory.get_history()] == ["two", "three"]
        trims = [r for r in memory.session_log.records if isinstance(r, Range)]
        assert [(r.cause, r.from_position, r.to_position) for r in trims] == [
            ("trim", 0, 1)
        ]


class TestSummarizingMemoryCompacts:
    @pytest.mark.asyncio
    async def test_a_compaction_appends_a_range_with_the_summary(self):
        memory = _summarizing(max_history_length=4, messages_to_keep_at_end=2)
        for index in range(6):
            memory.add_message(Message.user(f"user {index}"))
            memory.add_message(Message.assistant(f"assistant {index}"))
        read = await memory.aget_history()
        ranges = [r for r in memory.session_log.records if isinstance(r, Range)]
        assert [r.cause for r in ranges] == ["compaction"]
        assert any(m.provenance is Provenance.SUMMARY for m in ranges[0].messages)
        assert read == memory.get_history() == memory.stored_history()
        assert "history" not in vars(memory)


class _Once(Compactor):
    """A compactor asking for one fixed change."""

    id = "once"

    def __init__(self, change: Compaction) -> None:
        self.change = change

    async def compact(self, view: TranscriptView) -> Compaction:
        return self.change


class TestARewriteStoresNoOrphan:
    @pytest.mark.asyncio
    async def test_an_orphan_left_out_of_a_rewrite_never_reads_after_a_later_one(self):
        memory = WorkingMemory(max_size=1000)
        await memory.session_log.append(
            [
                Commit("user", Message.user("u0")),
                Commit("step", Message.assistant("act"), call_ids=("x",)),
                Commit(
                    "observation",
                    Message.user("obs", provenance=Provenance.OBSERVATION),
                    call_ids=("x",),
                ),
                Commit("step", Message.assistant("a1")),
            ]
        )
        log = memory.session_log
        _, _, observation, _ = memory.history
        await log.compact(
            _Once(Compaction(1, 2, (observation,), "snip")), TranscriptView(log)
        )
        assert [m.text for m in memory.history] == ["u0", "a1"]
        for record in log.records:
            if isinstance(record, Range):
                assert observation not in record.messages
        summary = Message.assistant("SUM", provenance=Provenance.SUMMARY)
        await log.compact(_Once(Compaction(1, 2, (summary,))), TranscriptView(log))
        assert [m.text for m in memory.history] == ["u0", "SUM"]


class TestAStoreBoundLogTakesNoSyncWrite:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("make", _MEMORIES)
    @pytest.mark.parametrize(
        "write",
        [
            pytest.param(lambda m: m.add_message(Message.user("hi")), id="add_message"),
            pytest.param(lambda m: m.clear(), id="clear"),
            pytest.param(
                lambda m: m.replace_history([Message.user("new")]), id="replace_history"
            ),
        ],
    )
    async def test_a_sync_write_is_refused_and_writes_nothing(self, make, write):
        store = MinimalSessionStore()
        memory = make()
        memory.session_log = await SessionLog.open(store, "job-7")
        await memory.session_log.append([Commit("user", Message.user("held"))])
        before = memory.session_log.records
        with pytest.raises(ConfigurationError, match=r"await session_log\.append"):
            write(memory)
        assert memory.session_log.records == before
        assert len(await store.read("job-7")) == 1
        assert [m.text for m in memory.get_history()] == ["held"]
