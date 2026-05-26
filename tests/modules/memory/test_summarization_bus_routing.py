"""Tests for the v0.3.4 bus routing on SummarizingMemory.

Pins three contracts:
1. When events= is passed, MemorySummarizedEvent fires on the bus.
2. When on_summarize= is passed (v0.3.2 surface), it still fires.
3. When both are passed, both surfaces fire on the same event.
4. aget_history returns sanitized history (orphan observations dropped).
"""

from typing import List
from unittest.mock import AsyncMock, MagicMock

import pytest

from fairlib import AgentEventBus, MemorySummarizedEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message
from fairlib.modules.memory.summarization import SummarizingMemory


def _summarizer_llm(summary_text="summary text"):
    llm = MagicMock(spec=AbstractChatModel)
    llm.ainvoke = AsyncMock(
        return_value=Message(role="assistant", content=summary_text)
    )
    return llm


def _fill_memory(memory, n):
    """Append n distinct user messages to force length over the threshold."""
    for i in range(n):
        memory.add_message(Message(role="user", content=f"msg {i}"))


# ── Bus routing ─────────────────────────────────────────────────────


class TestBusRouting:
    @pytest.mark.asyncio
    async def test_events_kwarg_fires_through_bus(self):
        bus = AgentEventBus()
        received: List[MemorySummarizedEvent] = []
        bus.subscribe(MemorySummarizedEvent, received.append)

        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=5,
            messages_to_keep_at_end=2,
            events=bus,
        )
        _fill_memory(memory, 8)

        await memory.aget_history()

        assert len(received) == 1
        assert received[0].reason == "max_history_length_exceeded"

    @pytest.mark.asyncio
    async def test_on_summarize_kwarg_still_fires_v0_3_2_compat(self):
        received: List[MemorySummarizedEvent] = []
        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=5,
            messages_to_keep_at_end=2,
            on_summarize=received.append,
        )
        _fill_memory(memory, 8)

        await memory.aget_history()

        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_both_surfaces_fire_when_both_provided(self):
        bus = AgentEventBus()
        bus_received: List[MemorySummarizedEvent] = []
        cb_received: List[MemorySummarizedEvent] = []
        bus.subscribe(MemorySummarizedEvent, bus_received.append)

        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=5,
            messages_to_keep_at_end=2,
            on_summarize=cb_received.append,
            events=bus,
        )
        _fill_memory(memory, 8)

        await memory.aget_history()

        assert len(bus_received) == 1
        assert len(cb_received) == 1
        # Same event on both surfaces — frozen, equality-by-value.
        assert bus_received[0] == cb_received[0]

    @pytest.mark.asyncio
    async def test_no_surface_means_no_event_emission(self):
        # Both surfaces None — no event, no error. Memory still compresses.
        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=5,
            messages_to_keep_at_end=2,
        )
        _fill_memory(memory, 8)

        history = await memory.aget_history()

        # Compression still happened (history shrank).
        assert len(history) < 8


# ── sanitize_history wiring ─────────────────────────────────────────


class TestSanitizationOnRead:
    @pytest.mark.asyncio
    async def test_aget_history_drops_orphan_observation(self):
        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        # Orphan observation in position 0 (no preceding assistant).
        memory.history = [
            Message(role="system", content="Observation: orphaned"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="planner action"),
            Message(role="system", content="Observation: paired"),
        ]

        returned = await memory.aget_history()

        # Orphan dropped; the rest in order.
        assert len(returned) == 3
        assert returned[0].content == "hi"
        assert returned[1].content == "planner action"
        assert returned[2].content == "Observation: paired"

    @pytest.mark.asyncio
    async def test_aget_history_does_not_mutate_stored_history(self):
        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        memory.history = [
            Message(role="system", content="Observation: orphaned"),
            Message(role="user", content="hi"),
        ]
        snapshot = list(memory.history)

        await memory.aget_history()

        # Internal storage still holds the orphan; sanitation is read-only.
        assert memory.history == snapshot

    def test_get_history_sync_also_sanitizes(self):
        memory = SummarizingMemory(
            llm=_summarizer_llm(),
            max_history_length=20,
            messages_to_keep_at_end=4,
        )
        memory.history = [
            Message(role="system", content="Observation: orphaned"),
            Message(role="user", content="hi"),
        ]

        returned = memory.get_history()

        assert len(returned) == 1
        assert returned[0].content == "hi"
