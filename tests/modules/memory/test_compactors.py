# tests/modules/memory/test_compactors.py
"""The shipped compactors: the window and the summarizer, each through the log."""

from typing import List, Tuple, Union

import pytest

import fairlib
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus, run_bus_scope
from fairlib.core.events import (
    CompactionFailedEvent,
    DegradedResponseEvent,
    MemorySummarizedEvent,
    ModelRequestEvent,
)
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.message import DoneReason, FinalAnswer, Message, Provenance, Usage
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, Range
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from tests.core.compacting_log import summarizing_log
from tests.core.log_view import TEXT, observation_of, step_of
from tests.fake_adapter import FakeAdapter, Reply


def _user(text: str, importance: str = "normal") -> Commit:
    return Commit("user", Message.user(text, importance=importance))  # pyright: ignore[reportArgumentType]


def _answer(text: str) -> Commit:
    return Commit("step", FinalAnswer(text))


def _pinned_answer(text: str) -> Tuple[Message, ...]:
    """A pinned answer, as the literal turn a Range replacement holds."""
    return (Message.assistant(text, importance="pinned"),)


async def _log(*records: Union[Commit, Tuple[Message, ...]]) -> SessionLog:
    """A log of the commits, with each tuple of turns inserted literally where it stands."""
    log = SessionLog()
    for record in records:
        if isinstance(record, Commit):
            await log.append([record])
        else:
            end = log.position
            await log.append([Range(end, end, "compaction", record)])
    return log


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log, TEXT).messages]


class TestTheWindow:
    def test_it_is_a_compactor_named_window(self):
        window = WindowCompactor(max_size=4)
        assert isinstance(window, Compactor)
        assert window.id == "window"
        assert fairlib.WindowCompactor is WindowCompactor

    @pytest.mark.parametrize("size", [1, 0, -3, 2.5, "4", True])
    def test_a_size_below_two_or_not_a_whole_number_is_refused(self, size):
        with pytest.raises(ConfigurationError):
            WindowCompactor(max_size=size)

    @pytest.mark.asyncio
    async def test_a_view_within_the_window_asks_nothing(self):
        log = await _log(_user("q1"), _answer("a1"), _user("q2"))
        assert (
            await WindowCompactor(max_size=3).compact(TranscriptView(log, TEXT)) is None
        )

    @pytest.mark.asyncio
    async def test_it_drops_the_oldest_groups_until_the_view_fits(self):
        log = await _log(_user("q1"), _answer("a1"), _user("q2"), _answer("a2"))
        compaction = await WindowCompactor(max_size=2).compact(
            TranscriptView(log, TEXT)
        )
        assert compaction == Compaction(0, 2, (), cause="trim")

    @pytest.mark.asyncio
    async def test_it_keeps_the_request_and_never_drops_the_newest_group(self):
        log = await _log(_user("q1"), _answer("a1"), _answer("a2"), _answer("a3"))
        view = TranscriptView(log, TEXT)
        compaction = await WindowCompactor(max_size=2).compact(view)
        assert compaction is not None
        assert (compaction.start, compaction.stop, compaction.messages) == (0, 3, ())
        await log.compact(WindowCompactor(max_size=2), view)
        assert _texts(log) == ["q1", "a3"]

    @pytest.mark.asyncio
    async def test_it_carries_a_pinned_group_verbatim(self):
        log = await _log(
            _user("q1"),
            _pinned_answer("keep me"),
            _answer("a1"),
            _user("q2"),
            _answer("a2"),
        )
        await log.compact(WindowCompactor(max_size=2), TranscriptView(log, TEXT))
        assert _texts(log) == ["keep me", "q2", "a2"]

    @pytest.mark.asyncio
    async def test_a_carried_group_counts_toward_the_window(self):
        log = await _log(
            _user("q1"),
            _pinned_answer("keep me"),
            _answer("a1"),
            _answer("a2"),
            _user("q2"),
            _answer("a3"),
        )
        await log.compact(WindowCompactor(max_size=3), TranscriptView(log, TEXT))
        assert _texts(log) == ["keep me", "q2", "a3"]


class TestTheWindowThroughTheLog:
    @pytest.mark.asyncio
    async def test_trim_records_a_range_named_window_and_publishes_it(self):
        log = SessionLog()
        heard: List[MemorySummarizedEvent] = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, heard.append)
        log.bind_event_bus(bus)
        await log.append([_user("q1"), _answer("a1"), _user("q2"), _answer("a2")])
        await log.compact(WindowCompactor(max_size=2), TranscriptView(log, TEXT))
        ranges = [record for record in log.records if isinstance(record, Range)]
        assert [(r.cause, r.compactor_id) for r in ranges] == [("trim", "window")]
        summarized = heard
        assert [(e.compactor_id, e.cause) for e in summarized] == [("window", "trim")]
        assert [m.text for m in summarized[0].dropped] == ["q1", "a1"]
        assert _texts(log) == ["q2", "a2"]


def _seen(log: SessionLog) -> List[object]:
    events: List[object] = []
    bus = AgentEventBus()
    for kind in (MemorySummarizedEvent, CompactionFailedEvent, DegradedResponseEvent):
        bus.subscribe(kind, events.append)
    log.bind_event_bus(bus)
    return events


def _turns(pairs: int) -> List[Commit]:
    commits: List[Commit] = []
    for index in range(pairs):
        commits += [_user(f"q{index}"), _answer(f"a{index}")]
    return commits


def _step(call_id: str, action: str, result: str) -> List[Commit]:
    return [step_of(action, call_id), observation_of(call_id, result)]


def _pinned_step(action: str, result: str) -> Tuple[Message, ...]:
    """A call and its pinned result, as the literal turns a Range replacement holds."""
    return (
        Message.assistant(action),
        Message.user(result, provenance=Provenance.OBSERVATION, importance="pinned"),
    )


def _summarizer(*replies: Reply) -> ChatModel:
    return ChatModel(FakeAdapter(list(replies) or ["the summary"]))


def _cut(text: str) -> Message:
    return Message.assistant(text, usage=Usage(done_reason=DoneReason.LENGTH))


class TestTheSummarizingCompactor:
    def test_it_is_a_compactor_named_summarizing(self):
        compactor = SummarizingCompactor(_summarizer())
        assert isinstance(compactor, Compactor)
        assert compactor.id == "summarizing"
        assert fairlib.SummarizingCompactor is SummarizingCompactor

    @pytest.mark.asyncio
    async def test_a_view_within_its_limit_asks_nothing(self):
        log = await _log(*_turns(2))
        compactor = SummarizingCompactor(_summarizer(), max_history_length=6)
        assert await compactor.compact(TranscriptView(log, TEXT)) is None

    @pytest.mark.asyncio
    async def test_one_call_is_one_compaction_and_one_range(self):
        log = await _log(*_turns(5))
        events = _seen(log)
        compactor = SummarizingCompactor(
            _summarizer("earlier turns"),
            max_history_length=6,
            messages_to_keep_at_end=2,
        )
        compaction = await compactor.compact(TranscriptView(log, TEXT))
        assert compaction is not None
        assert (compaction.start, compaction.stop, compaction.cause) == (
            0,
            len(TranscriptView(log, TEXT).groups),
            "compaction",
        )
        await log.compact(compactor, TranscriptView(log, TEXT))
        ranges = [r for r in log.records if isinstance(r, Range)]
        assert [(r.compactor_id, r.cause) for r in ranges] == [
            ("summarizing", "compaction")
        ]
        assert [type(e) for e in events] == [MemorySummarizedEvent]
        assert _texts(log)[-2:] == ["q4", "a4"]
        assert any("earlier turns" in text for text in _texts(log))

    @pytest.mark.asyncio
    async def test_a_pinned_observation_stays_verbatim_under_token_pressure(self):
        long = "x" * 400
        log = await _log(
            _user("q0"),
            _pinned_step("first", long),
            *_step("c2", "second", long),
            _answer("done"),
        )
        compactor = SummarizingCompactor(
            _summarizer(),
            max_history_length=50,
            messages_to_keep_at_end=4,
            max_context_tokens=150,
            observation_snip_chars=40,
        )
        await log.compact(compactor, TranscriptView(log, TEXT))
        texts = _texts(log)
        assert long in texts
        assert texts.count(long) == 1
        assert any("chars not shown]" in text for text in texts)

    @pytest.mark.parametrize(
        "reply", [_cut("The earlier turns wer"), Message.assistant("   ")]
    )
    @pytest.mark.asyncio
    async def test_a_cut_off_or_empty_summary_records_nothing(self, reply):
        log = await _log(*_turns(5))
        events = _seen(log)
        before = _texts(log)
        compactor = SummarizingCompactor(
            _summarizer(reply), max_history_length=6, messages_to_keep_at_end=2
        )
        with pytest.raises(DegradedResponse):
            await compactor.compact(TranscriptView(log, TEXT))
        assert await log.compact(compactor, TranscriptView(log, TEXT)) is None
        assert _texts(log) == before
        (failed,) = events
        assert type(failed) is CompactionFailedEvent
        assert failed.error_type == "DegradedResponse"

    @pytest.mark.asyncio
    async def test_bind_event_bus_routes_its_model_calls_and_none_detaches(self):
        requests: List[ModelRequestEvent] = []
        bus = AgentEventBus()
        bus.subscribe(ModelRequestEvent, requests.append)
        compactor = SummarizingCompactor(
            _summarizer(), max_history_length=6, messages_to_keep_at_end=2
        )
        compactor.bind_event_bus(bus)
        await compactor.compact(TranscriptView(await _log(*_turns(5)), TEXT))
        assert len(requests) == 1
        compactor.bind_event_bus(None)
        await compactor.compact(TranscriptView(await _log(*_turns(5)), TEXT))
        assert len(requests) == 1

    @pytest.mark.asyncio
    async def test_its_bus_hears_nothing_of_another_run_on_its_model(self):
        mine, theirs = AgentEventBus(), AgentEventBus()
        heard: List[List[ModelRequestEvent]] = [[], []]
        for bus, seen in zip((mine, theirs), heard):
            bus.subscribe(ModelRequestEvent, seen.append)
        llm = _summarizer()
        SummarizingCompactor(llm).bind_event_bus(mine)
        with run_bus_scope(theirs):
            await llm.ainvoke([Message.user("another agent's call")])
        assert [len(seen) for seen in heard] == [0, 1]

    @pytest.mark.asyncio
    async def test_the_exchange_reaches_the_summarizer_quoted_with_the_earlier_summary(
        self,
    ):
        adapter = FakeAdapter(["the first summary", "the second summary"])
        log = await _log(*_turns(5))
        compactor = SummarizingCompactor(
            ChatModel(adapter), max_history_length=6, messages_to_keep_at_end=2
        )
        await log.compact(compactor, TranscriptView(log, TEXT))
        await log.append(_turns(3))
        await log.compact(compactor, TranscriptView(log, TEXT))
        user_turn = adapter.requests[-1].messages[-1].text
        assert user_turn.startswith("The exchange to summarize:\n<exchange>\n")
        assert user_turn.endswith("\n</exchange>")
        assert "the first summary" in user_turn


class TestTheSummarizerThroughTheLog:
    @pytest.mark.asyncio
    async def test_a_compaction_records_one_range_named_summarizing(self):
        held = summarizing_log(
            _summarizer("earlier"), max_history_length=6, messages_to_keep_at_end=2
        )
        for index in range(5):
            await held.commit(Message.user(f"q{index}"))
            await held.commit(Message.assistant(f"a{index}"))
        history = await held.read()
        ranges = [r for r in held.session_log.records if isinstance(r, Range)]
        assert [(r.compactor_id, r.cause) for r in ranges] == [
            ("summarizing", "compaction")
        ]
        assert [m.text for m in history][-2:] == ["q4", "a4"]
