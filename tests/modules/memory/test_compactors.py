# <NOT_REVIEWED>
"""The shipped compactors: the window, the summarizer, and the memories over them."""

import asyncio
from typing import List

import pytest

import fairlib
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import ConfigurationError, DegradedResponse
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    CompactionFailedEvent,
    DegradedResponseEvent,
    MemorySummarizedEvent,
    ModelRequestEvent,
)
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.message import DoneReason, Message, Provenance, Usage
from fairlib.core.session_log import SessionLog, TranscriptView
from fairlib.core.session_records import Commit, Compaction, Range
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.compactors import SummarizingCompactor, WindowCompactor
from fairlib.modules.memory.summarization import SummarizingMemory
from tests.fake_adapter import FakeAdapter


def _user(text: str, importance: str = "normal") -> Commit:
    return Commit("user", Message.user(text, importance=importance))  # type: ignore[arg-type]


def _answer(text: str, importance: str = "normal") -> Commit:
    return Commit("step", Message.assistant(text, importance=importance))  # type: ignore[arg-type]


async def _log(*commits: Commit) -> SessionLog:
    log = SessionLog()
    await log.append(list(commits))
    return log


def _texts(log: SessionLog) -> List[str]:
    return [message.text for message in TranscriptView(log).messages]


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
        assert await WindowCompactor(max_size=3).compact(TranscriptView(log)) is None

    @pytest.mark.asyncio
    async def test_it_drops_the_oldest_groups_until_the_view_fits(self):
        log = await _log(_user("q1"), _answer("a1"), _user("q2"), _answer("a2"))
        compaction = await WindowCompactor(max_size=2).compact(TranscriptView(log))
        assert compaction == Compaction(0, 2, (), cause="trim")

    @pytest.mark.asyncio
    async def test_it_keeps_the_request_and_never_drops_the_newest_group(self):
        log = await _log(_user("q1"), _answer("a1"), _answer("a2"), _answer("a3"))
        view = TranscriptView(log)
        compaction = await WindowCompactor(max_size=2).compact(view)
        assert compaction is not None
        assert (compaction.start, compaction.stop, compaction.messages) == (0, 3, ())
        await log.compact(WindowCompactor(max_size=2), view)
        assert _texts(log) == ["q1", "a3"]

    @pytest.mark.asyncio
    async def test_it_carries_a_pinned_group_verbatim(self):
        log = await _log(
            _user("q1"),
            _answer("keep me", importance="pinned"),
            _answer("a1"),
            _user("q2"),
            _answer("a2"),
        )
        await log.compact(WindowCompactor(max_size=2), TranscriptView(log))
        assert _texts(log) == ["keep me", "q2", "a2"]

    @pytest.mark.asyncio
    async def test_a_carried_group_counts_toward_the_window(self):
        log = await _log(
            _user("q1"),
            _answer("keep me", importance="pinned"),
            _answer("a1"),
            _answer("a2"),
            _user("q2"),
            _answer("a3"),
        )
        await log.compact(WindowCompactor(max_size=3), TranscriptView(log))
        assert _texts(log) == ["keep me", "q2", "a3"]


class TestWorkingMemoryTrimsThroughTheWindow:
    @pytest.mark.asyncio
    async def test_trim_records_a_range_named_window_and_publishes_it(self):
        memory = WorkingMemory(max_size=2)
        log = memory.session_log
        heard: List[MemorySummarizedEvent] = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, heard.append)
        log.bind_event_bus(bus)
        await log.append([_user("q1"), _answer("a1"), _user("q2"), _answer("a2")])
        await memory.trim()
        ranges = [record for record in log.records if isinstance(record, Range)]
        assert [(r.cause, r.compactor_id) for r in ranges] == [("trim", "window")]
        summarized = heard
        assert [(e.compactor_id, e.cause) for e in summarized] == [("window", "trim")]
        assert [m.text for m in summarized[0].dropped] == ["q1", "a1"]
        assert _texts(log) == ["q2", "a2"]

    def test_a_sync_add_message_trims_through_the_window_and_publishes_it(self):
        memory = WorkingMemory(max_size=2)
        heard: List[MemorySummarizedEvent] = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, heard.append)
        memory.session_log.bind_event_bus(bus)
        for text in ("q1", "a1", "q2"):
            memory.add_message(
                Message.user(text) if text[0] == "q" else Message.assistant(text)
            )
        assert [m.text for m in memory.get_history()] == ["a1", "q2"]
        ranges = [r for r in memory.session_log.records if isinstance(r, Range)]
        assert ranges
        assert {r.compactor_id for r in ranges} == {"window"}
        assert [e.compactor_id for e in heard] == ["window"] * len(ranges)

    def test_a_sync_add_message_keeps_a_pinned_message(self):
        memory = WorkingMemory(max_size=2)
        memory.add_message(Message.user("rule", importance="pinned"))
        for text in ("a1", "a2", "a3"):
            memory.add_message(Message.assistant(text))
        assert [m.text for m in memory.get_history()] == ["rule", "a3"]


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


def _step(
    call_id: str, action: str, result: str, importance: str = "normal"
) -> List[Commit]:
    return [
        Commit("step", Message.assistant(action), call_ids=(call_id,)),
        Commit(
            "observation",
            Message.user(
                result,
                provenance=Provenance.OBSERVATION,
                importance=importance,  # type: ignore[arg-type]
            ),
            call_ids=(call_id,),
        ),
    ]


def _summarizer(*replies: object) -> ChatModel:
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
        assert await compactor.compact(TranscriptView(log)) is None

    @pytest.mark.asyncio
    async def test_one_call_is_one_compaction_and_one_range(self):
        log = await _log(*_turns(5))
        events = _seen(log)
        compactor = SummarizingCompactor(
            _summarizer("earlier turns"),
            max_history_length=6,
            messages_to_keep_at_end=2,
        )
        compaction = await compactor.compact(TranscriptView(log))
        assert compaction is not None
        assert (compaction.start, compaction.stop, compaction.cause) == (
            0,
            len(TranscriptView(log).groups),
            "compaction",
        )
        await log.compact(compactor, TranscriptView(log))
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
            *_step("c1", "first", long, importance="pinned"),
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
        await log.compact(compactor, TranscriptView(log))
        texts = _texts(log)
        assert long in texts
        assert texts.count(long) == 1
        assert any("snipped" in text for text in texts)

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
            await compactor.compact(TranscriptView(log))
        assert await log.compact(compactor, TranscriptView(log)) is None
        assert _texts(log) == before
        assert [(type(e), e.error_type) for e in events] == [
            (CompactionFailedEvent, "DegradedResponse")
        ]

    @pytest.mark.asyncio
    async def test_a_failing_re_grounder_is_published_typed_on_its_bus(self):
        class _Broken(AbstractArtifactReGrounder):
            def refresh(self):
                raise OSError("disk gone")

            async def arefresh(self):
                raise OSError("disk gone")

        log = await _log(*_turns(5))
        events = _seen(log)
        compactor = SummarizingCompactor(
            _summarizer(),
            max_history_length=6,
            messages_to_keep_at_end=2,
            artifact_re_grounder=_Broken(),
        )
        compactor.bind_event_bus(log._bus)
        await log.compact(compactor, TranscriptView(log))
        degraded = [e for e in events if isinstance(e, DegradedResponseEvent)]
        assert len(degraded) == 1
        assert "artifact_re_grounder" in degraded[0].message
        assert [
            type(e) for e in events if not isinstance(e, DegradedResponseEvent)
        ] == [MemorySummarizedEvent]

    @pytest.mark.asyncio
    async def test_two_interleaved_calls_each_ask_the_re_grounder_for_their_own(
        self,
    ):
        first_asked, release = asyncio.Event(), asyncio.Event()
        asked = 0

        async def reply(request: object) -> str:
            nonlocal asked
            asked += 1
            if asked == 1:
                first_asked.set()
                await asyncio.wait_for(release.wait(), 5)
            return "the summary"

        class _Counting(AbstractArtifactReGrounder):
            def __init__(self) -> None:
                self.calls = 0

            def refresh(self):
                raise NotImplementedError

            async def arefresh(self):
                self.calls += 1
                return [Message.user(f"fresh {self.calls}")]

        grounder = _Counting()
        compactor = SummarizingCompactor(
            ChatModel(FakeAdapter(reply)),
            max_history_length=6,
            messages_to_keep_at_end=2,
            artifact_re_grounder=grounder,
        )
        view_a = TranscriptView(await _log(*_turns(5)))
        view_b = TranscriptView(await _log(*_turns(5)))
        first = asyncio.ensure_future(compactor.compact(view_a))
        await asyncio.wait_for(first_asked.wait(), 5)
        second = await asyncio.wait_for(compactor.compact(view_b), 5)
        release.set()
        first_done = await asyncio.wait_for(first, 5)
        assert first_done is not None and second is not None
        assert grounder.calls == 2
        assert first_done.messages[-1].text == "fresh 2"
        assert second.messages[-1].text == "fresh 1"

    @pytest.mark.asyncio
    async def test_bind_event_bus_routes_its_model_calls_and_none_detaches(self):
        requests: List[ModelRequestEvent] = []
        bus = AgentEventBus()
        bus.subscribe(ModelRequestEvent, requests.append)
        compactor = SummarizingCompactor(
            _summarizer(), max_history_length=6, messages_to_keep_at_end=2
        )
        compactor.bind_event_bus(bus)
        await compactor.compact(TranscriptView(await _log(*_turns(5))))
        assert len(requests) == 1
        compactor.bind_event_bus(None)
        await compactor.compact(TranscriptView(await _log(*_turns(5))))
        assert len(requests) == 1


class TestSummarizingMemory:
    @pytest.mark.asyncio
    async def test_a_read_records_one_range_named_summarizing(self):
        memory = SummarizingMemory(
            _summarizer("earlier"), max_history_length=6, messages_to_keep_at_end=2
        )
        for index in range(5):
            memory.add_message(Message.user(f"q{index}"))
            memory.add_message(Message.assistant(f"a{index}"))
        history = await memory.aget_history()
        ranges = [r for r in memory.session_log.records if isinstance(r, Range)]
        assert [(r.compactor_id, r.cause) for r in ranges] == [
            ("summarizing", "compaction")
        ]
        assert [m.text for m in history][-2:] == ["q4", "a4"]
