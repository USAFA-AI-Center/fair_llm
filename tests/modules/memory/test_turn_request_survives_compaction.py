"""The request of the turn in progress survives every compaction verbatim.

A ReAct turn commits the user's request, then one assistant tool call and its
observation per step. When compaction fires mid-turn, the request must stay
in the history the planner reads next, or the planner answers an older
question. The opening message of the history has no special standing: it is
summarized like any other unpinned message once a later request exists.
"""

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.message import (
    OBSERVATION_MARKER_KEY,
    RE_GROUND_MARKER_KEY,
    SUMMARY_MARKER_KEY,
    Message,
)
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.memory.summarization import SummarizingMemory


class _FakeLLM:
    def __init__(self, response_text: str = "Summary of the earlier turns.") -> None:
        self.response_text = response_text
        self.calls = 0
        self.prompts = []

    async def ainvoke(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return Message(role="assistant", content=self.response_text)


def _user(text: str) -> Message:
    return Message(role="user", content=text)


def _call(step: str) -> Message:
    return Message(role="assistant", content=f"Thought: {step}\nAction: calc")


def _observation(value: str) -> Message:
    return Message(
        role="system",
        content=f"Observation: {value}",
        metadata={OBSERVATION_MARKER_KEY: True},
    )


def _final(text: str) -> Message:
    return Message(role="assistant", content=f"Final answer: {text}")


def _genuine_requests(history):
    return [
        i
        for i, m in enumerate(history)
        if m.role == "user"
        and not m.metadata.get(SUMMARY_MARKER_KEY)
        and not m.metadata.get(RE_GROUND_MARKER_KEY)
    ]


class TestCurrentRequestIndex:
    def test_the_latest_user_message_is_the_request(self):
        history = [_user("one"), _final("1"), _user("two"), _call("a")]
        assert AbstractMemory.current_request_index(history) == 2

    def test_framework_user_messages_are_not_requests(self):
        history = [
            _user("the real request"),
            _call("a"),
            Message(role="user", content="recap", metadata={SUMMARY_MARKER_KEY: True}),
            Message(
                role="user", content="file text", metadata={RE_GROUND_MARKER_KEY: True}
            ),
            Message(
                role="user",
                content="keyed obs",
                metadata={OBSERVATION_MARKER_KEY: True},
            ),
        ]
        assert AbstractMemory.current_request_index(history) == 0

    def test_no_request_is_none(self):
        assert AbstractMemory.current_request_index([]) is None
        assert (
            AbstractMemory.current_request_index(
                [Message(role="system", content="setup"), _call("a")]
            )
            is None
        )


class TestMidTurnCompaction:
    def _memory(self, bus=None, llm=None):
        return SummarizingMemory(
            llm or _FakeLLM(),
            max_history_length=8,
            messages_to_keep_at_end=3,
            events=bus,
        )

    @pytest.mark.asyncio
    async def test_the_request_in_progress_is_kept_verbatim(self):
        bus = AgentEventBus()
        events = []
        bus.subscribe(MemorySummarizedEvent, events.append)
        llm = _FakeLLM()
        memory = self._memory(bus, llm)
        first = _user("What is 12.5 * 8?")
        current = _user("What is 7 * 13 - 4?")
        for message in (
            first,
            _call("multiply"),
            _observation("100.0"),
            _final("100"),
            current,
            _call("multiply 7 by 13"),
            _observation("91"),
            _call("subtract 4"),
            _observation("87"),
        ):
            memory.add_message(message)

        history = await memory.aget_history()

        requests = _genuine_requests(history)
        assert requests, history
        assert history[requests[-1]] is current
        assert first not in history
        assert len(events) == 1
        event = events[0]
        assert first in event.dropped
        assert current not in event.dropped
        assert current in event.kept
        assert event.summary.content
        summarized = llm.prompts[-1][-1].content
        assert "What is 7 * 13 - 4?" not in summarized
        assert "What is 12.5 * 8?" in summarized

    @pytest.mark.asyncio
    async def test_the_summary_comes_before_the_request_when_it_covers_older_turns(
        self,
    ):
        memory = self._memory()
        current = _user("current question")
        for message in (
            _user("old question"),
            _final("old answer"),
            current,
            _call("a"),
            _observation("1"),
            _call("b"),
            _observation("2"),
            _call("c"),
            _observation("3"),
        ):
            memory.add_message(message)

        history = await memory.aget_history()

        position = history.index(current)
        before = history[:position]
        assert before and all(m.metadata.get(SUMMARY_MARKER_KEY) for m in before)
        assert history[position + 1].role == "assistant"
        # The summary exchange, the request and the next step alternate roles.
        roles = [m.role for m in history[: position + 2]]
        assert all(a != b for a, b in zip(roles, roles[1:])), roles

    @pytest.mark.asyncio
    async def test_a_single_long_turn_keeps_its_request_first(self):
        memory = self._memory()
        request = _user("one long task")
        memory.add_message(request)
        for step in range(6):
            memory.add_message(_call(f"step {step}"))
            memory.add_message(_observation(str(step)))

        history = await memory.aget_history()

        assert history[0] is request
        assert len(history) <= memory.max_history_length

    @pytest.mark.asyncio
    async def test_pinned_messages_still_survive(self):
        bus = AgentEventBus()
        events = []
        bus.subscribe(MemorySummarizedEvent, events.append)
        memory = self._memory(bus)
        pinned = Message(role="user", content="my answer is 42", importance="pinned")
        current = _user("check it")
        for message in (
            _user("start"),
            _final("ok"),
            pinned,
            _final("noted"),
            current,
            _call("a"),
            _observation("1"),
            _call("b"),
            _observation("2"),
        ):
            memory.add_message(message)

        history = await memory.aget_history()

        assert pinned in history
        assert current in history
        assert history.index(pinned) < history.index(current)
        assert len(events) == 1
        assert pinned not in events[0].dropped
        assert events[0].dropped

    def test_the_sync_placeholder_keeps_the_request(self):
        memory = self._memory()
        current = _user("current")
        for message in (
            _user("old"),
            _final("old answer"),
            current,
            _call("a"),
            _observation("1"),
            _call("b"),
            _observation("2"),
            _call("c"),
            _observation("3"),
        ):
            memory.add_message(message)

        history = memory.get_history()

        assert current in history
        assert history[_genuine_requests(history)[-1]] is current

    def test_the_sync_placeholder_of_a_single_long_turn_precedes_its_request(self):
        """The sync placeholder summarizes nothing: the placeholder pair comes
        first, then the request verbatim, then the verbatim tail."""
        memory = self._memory()
        request = _user("one long task")
        memory.add_message(request)
        for step in range(6):
            memory.add_message(_call(f"step {step}"))
            memory.add_message(_observation(str(step)))

        history = memory.get_history()

        assert [m.role for m in history[:2]] == ["user", "assistant"]
        assert history[1].content == "...summary..."
        assert history[2] is request
        assert history[3:] == memory.history[-4:]


@pytest.mark.asyncio
async def test_a_sixty_five_turn_session_keeps_the_contract():
    bus = AgentEventBus()
    events = []
    bus.subscribe(MemorySummarizedEvent, events.append)
    llm = _FakeLLM()
    memory = SummarizingMemory(
        llm, max_history_length=6, messages_to_keep_at_end=2, events=bus
    )
    pinned = Message(
        role="user", content="PINNED: grade on the rubric", importance="pinned"
    )
    memory.add_message(pinned)
    memory.add_message(_final("understood"))

    for turn in range(65):
        request = _user(f"question {turn}")
        memory.add_message(request)
        for step in range(3):
            memory.add_message(_call(f"turn {turn} step {step}"))
            memory.add_message(_observation(f"{turn}.{step}"))
            history = await memory.aget_history()
            requests = _genuine_requests(history)
            assert history[requests[-1]] is request, (turn, step)
            assert pinned in history, (turn, step)
        memory.add_message(_final(f"answer {turn}"))

    assert events
    for event in events:
        assert event.dropped
        assert event.summary.content
        assert pinned not in event.dropped
    assert len(memory.history) <= memory.max_history_length + 2


def test_working_memory_trimming_keeps_the_request():
    memory = WorkingMemory(max_size=4)
    request = _user("the task")
    memory.add_message(_user("old task"))
    memory.add_message(_final("done"))
    memory.add_message(request)
    for step in range(4):
        memory.add_message(_call(str(step)))
        memory.add_message(_observation(str(step)))

    history = memory.get_history()

    assert len(history) == 4
    assert history[0] is request
    assert history[-1].content == "Observation: 3"


@pytest.mark.parametrize("max_size", [1, 0, -1])
def test_a_working_memory_window_too_small_for_the_request_is_refused(max_size):
    with pytest.raises(ConfigurationError, match="at least 2"):
        WorkingMemory(max_size=max_size)


@pytest.mark.parametrize("max_size", [2.0, True, "3"])
def test_a_working_memory_max_size_that_is_not_an_int_is_refused(max_size):
    with pytest.raises(ConfigurationError, match="must be an int"):
        WorkingMemory(max_size=max_size)


def test_the_smallest_working_memory_window_keeps_the_request_and_the_newest():
    memory = WorkingMemory(max_size=2)
    request = _user("the task")
    memory.add_message(request)
    for step in range(3):
        memory.add_message(_call(str(step)))
        memory.add_message(_observation(str(step)))

    history = memory.get_history()

    assert history[0] is request
    assert history[1].content == "Observation: 2"
    assert len(history) == 2
