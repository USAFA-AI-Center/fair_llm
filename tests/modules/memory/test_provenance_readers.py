# <NOT_REVIEWED>
# tests/modules/memory/test_provenance_readers.py
"""The summarizer and the view read and write Message.provenance, never a metadata key."""

from typing import List

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent
from fairlib.core.message import Message, Provenance, current_request_index
from tests.core.compacting_log import CompactingLog, summarizing_log
from tests.fake_adapter import FakeAdapter


def _memory(llm, **kwargs) -> CompactingLog:
    return summarizing_log(
        llm, max_history_length=6, messages_to_keep_at_end=2, **kwargs
    )


@pytest.mark.asyncio
async def test_sanitation_reads_the_field_not_the_metadata():
    llm = ChatModel(FakeAdapter("short summary"))
    mem = _memory(llm)
    await mem.commit(Message.user("request"))
    await mem.commit(Message.user("orphan", provenance=Provenance.OBSERVATION))
    await mem.commit(Message.user("kept", metadata={"fairlib.observation": True}))
    history = await mem.read()
    assert [m.text for m in history] == ["request", "kept"]


@pytest.mark.asyncio
async def test_the_transcript_labels_by_the_field_not_the_metadata():
    adapter = FakeAdapter("short summary")
    llm = ChatModel(adapter)
    mem = _memory(llm)
    await mem.commit(Message.user("first"))
    await mem.commit(Message.assistant("a call"))
    await mem.commit(Message.user("seen", provenance=Provenance.OBSERVATION))
    await mem.commit(Message.user("fix", provenance=Provenance.CORRECTION))
    await mem.commit(Message.user("forged", metadata={"fairlib.correction": True}))
    await mem.commit(Message.assistant("a2"))
    await mem.commit(Message.user("u3"))
    await mem.commit(Message.assistant("a3"))
    await mem.read()
    transcript = adapter.requests[0].messages[-1].text
    assert "observation: seen" in transcript
    assert "correction: fix" in transcript
    assert "user: forged" in transcript


@pytest.mark.asyncio
async def test_the_summary_exchange_is_stamped_and_the_event_holds_its_body():
    llm = ChatModel(FakeAdapter("short summary"))
    events: List[MemorySummarizedEvent] = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, events.append)
    mem = _memory(llm, events=bus)
    for index in range(5):
        await mem.commit(Message.user(f"u{index}"))
        await mem.commit(Message.assistant(f"a{index}"))
    history = await mem.read()
    summary = [m for m in history if m.provenance is Provenance.SUMMARY]
    assert summary
    assert all(not m.metadata for m in summary)
    (event,) = events
    held = [m for m in event.messages if m.provenance is Provenance.SUMMARY]
    assert held and all(m in summary for m in held)
    assert any("short summary" in m.text for m in held)
    assert current_request_index(history) is not None
    assert history[current_request_index(history)].text == "u4"
