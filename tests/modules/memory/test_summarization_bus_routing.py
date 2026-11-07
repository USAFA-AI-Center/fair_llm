# <NOT_REVIEWED>
"""Tests for the event-bus routing of a SummarizingCompactor over a log.

Pins these contracts:
1. When events= is passed, MemorySummarizedEvent fires on the bus.
2. When no bus is passed, no event is emitted (the view still compresses).
3. A read returns the sanitized view (orphan observations dropped).
"""

from typing import List

import pytest

from fairlib import AgentEventBus, MemorySummarizedEvent
from fairlib.core.chat_model import ChatModel
from fairlib.core.message import (
    Message,
    Provenance,
)
from fairlib.core.session_records import Commit
from tests.core.compacting_log import summarizing_log
from tests.fake_adapter import FakeAdapter


async def _fill(memory, n):
    """Append n distinct user messages to force length over the threshold."""
    for i in range(n):
        await memory.commit(Message.user(f"msg {i}"))


# Bus routing


class TestBusRouting:
    @pytest.mark.asyncio
    async def test_events_kwarg_fires_through_bus(self):
        bus = AgentEventBus()
        received: List[MemorySummarizedEvent] = []
        bus.subscribe(MemorySummarizedEvent, received.append)

        memory = summarizing_log(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=5,
            messages_to_keep_at_end=2,
            events=bus,
        )
        await _fill(memory, 8)

        await memory.read()

        assert len(received) == 1
        assert received[0].cause == "compaction"

    @pytest.mark.asyncio
    async def test_no_bus_means_no_event_emission(self):
        # No bus - no event, no error. The view still compresses.
        memory = summarizing_log(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=5,
            messages_to_keep_at_end=2,
        )
        await _fill(memory, 8)

        history = await memory.read()

        # Compression still happened (history shrank).
        assert len(history) < 8


# sanitize_history wiring


def _observation(text: str, call_id: str) -> Commit:
    return Commit(
        "observation",
        Message.user(text, provenance=Provenance.OBSERVATION),
        call_ids=(call_id,),
    )


class TestSanitizationOnRead:
    @pytest.mark.asyncio
    async def test_a_read_drops_orphan_observation(self):
        memory = summarizing_log(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        # An observation whose call no step in the view names is an orphan.
        await memory.session_log.append(
            [
                _observation("Observation: orphaned", "gone"),
                Commit("user", Message.user("hi")),
                Commit("step", Message.assistant("planner action"), call_ids=("c1",)),
                _observation("Observation: paired", "c1"),
            ]
        )

        returned = await memory.read()

        # Orphan dropped; the rest in order.
        assert len(returned) == 3
        assert returned[0].text == "hi"
        assert returned[1].text == "planner action"
        assert returned[2].text == "Observation: paired"

    @pytest.mark.asyncio
    async def test_a_read_does_not_mutate_the_log(self):
        memory = summarizing_log(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        await memory.session_log.append(
            [
                _observation("Observation: orphaned", "gone"),
                Commit("user", Message.user("hi")),
            ]
        )
        records = memory.session_log.records

        await memory.read()

        # The log still holds the orphan; the rule applies on read only.
        assert memory.session_log.records == records

    @pytest.mark.asyncio
    async def test_the_view_before_a_compaction_also_sanitizes(self):
        memory = summarizing_log(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        await memory.session_log.append(
            [
                _observation("Observation: orphaned", "gone"),
                Commit("user", Message.user("hi")),
            ]
        )

        returned = memory.view

        assert len(returned) == 1
        assert returned[0].text == "hi"
