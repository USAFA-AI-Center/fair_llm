# <NOT_REVIEWED>
"""Tests for the event-bus routing on SummarizingMemory.

Pins these contracts:
1. When events= is passed, MemorySummarizedEvent fires on the bus.
2. When no bus is passed, no event is emitted (memory still compresses).
3. aget_history returns sanitized history (orphan observations dropped).
"""

from typing import List

import pytest

from fairlib import AgentEventBus, MemorySummarizedEvent, SummarizationReason
from fairlib.core.chat_model import ChatModel
from fairlib.core.message import (
    Message,
    Provenance,
)
from fairlib.core.session_records import Commit
from fairlib.modules.memory.summarization import SummarizingMemory
from tests.fake_adapter import FakeAdapter


def _fill_memory(memory, n):
    """Append n distinct user messages to force length over the threshold."""
    for i in range(n):
        memory.add_message(Message.user(f"msg {i}"))


# Bus routing


class TestBusRouting:
    @pytest.mark.asyncio
    async def test_events_kwarg_fires_through_bus(self):
        bus = AgentEventBus()
        received: List[MemorySummarizedEvent] = []
        bus.subscribe(MemorySummarizedEvent, received.append)

        memory = SummarizingMemory(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=5,
            messages_to_keep_at_end=2,
            events=bus,
        )
        _fill_memory(memory, 8)

        await memory.aget_history()

        assert len(received) == 1
        assert received[0].reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED

    @pytest.mark.asyncio
    async def test_no_bus_means_no_event_emission(self):
        # No bus - no event, no error. Memory still compresses.
        memory = SummarizingMemory(
            llm=ChatModel(FakeAdapter("summary text")),
            max_history_length=5,
            messages_to_keep_at_end=2,
        )
        _fill_memory(memory, 8)

        history = await memory.aget_history()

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
    async def test_aget_history_drops_orphan_observation(self):
        memory = SummarizingMemory(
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

        returned = await memory.aget_history()

        # Orphan dropped; the rest in order.
        assert len(returned) == 3
        assert returned[0].text == "hi"
        assert returned[1].text == "planner action"
        assert returned[2].text == "Observation: paired"

    @pytest.mark.asyncio
    async def test_aget_history_does_not_mutate_stored_history(self):
        memory = SummarizingMemory(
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

        await memory.aget_history()

        # The log still holds the orphan; the rule applies on read only.
        assert memory.session_log.records == records

    @pytest.mark.asyncio
    async def test_get_history_sync_also_sanitizes(self):
        memory = SummarizingMemory(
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

        returned = memory.get_history()

        assert len(returned) == 1
        assert returned[0].text == "hi"
