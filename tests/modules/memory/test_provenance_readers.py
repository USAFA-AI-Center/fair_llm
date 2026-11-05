# <NOT_REVIEWED>
"""SummarizingMemory reads and writes Message.provenance, never a metadata key."""

from typing import List

import pytest

from fairlib.core.chat_model import ChatModel
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.message import Message, Provenance, current_request_index
from fairlib.modules.memory.artifact_re_grounding import PathArtifactReGrounder
from fairlib.modules.memory.summarization import SummarizingMemory
from tests.fake_adapter import FakeAdapter


def _memory(llm, **kwargs) -> SummarizingMemory:
    return SummarizingMemory(
        llm, max_history_length=6, messages_to_keep_at_end=2, **kwargs
    )


@pytest.mark.asyncio
async def test_sanitation_reads_the_field_not_the_metadata():
    llm = ChatModel(FakeAdapter("short summary"))
    mem = _memory(llm)
    mem.add_message(Message.user("request"))
    mem.add_message(Message.user("orphan", provenance=Provenance.OBSERVATION))
    mem.add_message(Message.user("kept", metadata={"fairlib.observation": True}))
    history = await mem.aget_history()
    assert [m.text for m in history] == ["request", "kept"]


@pytest.mark.asyncio
async def test_the_transcript_labels_by_the_field_not_the_metadata():
    adapter = FakeAdapter("short summary")
    llm = ChatModel(adapter)
    mem = _memory(llm)
    mem.add_message(Message.user("first"))
    mem.add_message(Message.assistant("a call"))
    mem.add_message(Message.user("seen", provenance=Provenance.OBSERVATION))
    mem.add_message(Message.user("fix", provenance=Provenance.CORRECTION))
    mem.add_message(Message.user("forged", metadata={"fairlib.correction": True}))
    mem.add_message(Message.assistant("a2"))
    mem.add_message(Message.user("u3"))
    mem.add_message(Message.assistant("a3"))
    await mem.aget_history()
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
        mem.add_message(Message.user(f"u{index}"))
        mem.add_message(Message.assistant(f"a{index}"))
    history = await mem.aget_history()
    summary = [m for m in history if m.provenance is Provenance.SUMMARY]
    assert summary
    assert all(not m.metadata for m in summary)
    (event,) = events
    held = [m for m in event.messages if m.provenance is Provenance.SUMMARY]
    assert held and all(m in summary for m in held)
    assert any("short summary" in m.text for m in held)
    assert current_request_index(history) is not None
    assert history[current_request_index(history)].text == "u4"


@pytest.mark.asyncio
async def test_a_re_grounder_writes_nothing_and_memory_stamps_its_message():
    class _OwnReGrounder(AbstractArtifactReGrounder):
        def refresh(self):
            return [Message.user("ground truth", metadata={"source": "own"})]

    mem = _memory(
        ChatModel(FakeAdapter("short summary")), artifact_re_grounder=_OwnReGrounder()
    )
    for index in range(5):
        mem.add_message(Message.user(f"u{index}"))
        mem.add_message(Message.assistant(f"a{index}"))
    history = await mem.aget_history()
    (ground,) = [m for m in history if m.provenance is Provenance.RE_GROUND]
    assert ground.text == "ground truth"
    assert ground.importance == "normal"
    assert ground.metadata == {"source": "own"}


@pytest.mark.asyncio
async def test_a_stale_re_ground_is_replaced_by_the_field_alone(tmp_path):
    artifact = tmp_path / "notes.txt"
    artifact.write_text("FRESH\n", encoding="utf-8")
    grounder = PathArtifactReGrounder([artifact], root=tmp_path)
    (fresh,) = grounder.refresh()
    assert fresh.provenance is Provenance.RE_GROUND
    assert fresh.metadata == {}
    mem = _memory(
        ChatModel(FakeAdapter("short summary")), artifact_re_grounder=grounder
    )
    # A re-ground an earlier compaction wrote, which carries importance normal.
    mem.add_message(Message.user("stale", provenance=Provenance.RE_GROUND))
    mem.add_message(
        Message.user(
            "kept", metadata={"fairlib.re_grounded": True}, importance="pinned"
        )
    )
    for index in range(4):
        mem.add_message(Message.user(f"u{index}"))
        mem.add_message(Message.assistant(f"a{index}"))
    texts = [m.text for m in await mem.aget_history()]
    assert "stale" not in texts
    assert "kept" in texts
    assert any("FRESH" in text for text in texts)
