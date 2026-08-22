# tests/modules/memory/test_smarter_compaction.py
"""Issue #52 smarter compaction: cheap snip, token trigger, reinjection,
artifact re-grounding, and incremental pin counter.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

import fairlib.modules.memory.summarization as summ_mod
from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.message import Message, OBSERVATION_MARKER_KEY
from fairlib.modules.memory.artifact_re_grounding import PathArtifactReGrounder


class _FakeLLM:
    def __init__(self, response_text: str = "This is a concise summary."):
        self.response_text = response_text
        self.calls = 0
        self.last_prompt = None

    async def ainvoke(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        return Message(role="assistant", content=self.response_text)

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4


def _obs(content: str) -> Message:
    return Message(
        role="system",
        content=content if content.startswith("Observation: ") else f"Observation: {content}",
        metadata={OBSERVATION_MARKER_KEY: True},
    )


def test_init_rejects_bad_token_and_snip_knobs():
    llm = _FakeLLM()
    with pytest.raises(ConfigurationError):
        summ_mod.SummarizingMemory(llm, max_context_tokens=0)
    with pytest.raises(ConfigurationError):
        summ_mod.SummarizingMemory(llm, overhead_token_count=-1)
    with pytest.raises(ConfigurationError):
        summ_mod.SummarizingMemory(llm, observation_snip_chars=0)


@pytest.mark.asyncio
async def test_cheap_pass_sufficient_skips_llm_on_token_budget():
    """Long observations snipped under the token budget without an LLM call."""
    llm = _FakeLLM()
    events: list[MemorySummarizedEvent] = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, events.append)
    # Message count stays under max_history_length; token budget is tight.
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=20,
        messages_to_keep_at_end=2,
        max_context_tokens=80,
        overhead_token_count=0,
        observation_snip_chars=40,
        events=bus,
    )
    mem.add_message(Message(role="system", content="sys"))
    mem.add_message(Message(role="user", content="please run the tool"))
    mem.add_message(Message(role="assistant", content="Action: tool"))
    # Huge observation in the middle (not in the verbatim tail).
    mem.add_message(_obs("X" * 4000))
    mem.add_message(Message(role="user", content="thanks"))
    mem.add_message(Message(role="assistant", content="done"))

    assert mem._over_token_budget()
    assert not mem._over_message_limit()

    out = await mem.aget_history()

    assert llm.calls == 0
    assert len(events) == 1
    assert events[0].reason == SummarizationReason.CHEAP_PASS_SUFFICIENT
    # Snipped observation survived in history with the snip marker.
    joined = "\n".join(m.content for m in out)
    assert "[snipped" in joined
    assert not mem._needs_compaction()


@pytest.mark.asyncio
async def test_token_budget_triggers_llm_when_snip_not_enough():
    llm = _FakeLLM(response_text="token-budget summary")
    events: list[MemorySummarizedEvent] = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, events.append)
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=50,
        messages_to_keep_at_end=2,
        max_context_tokens=30,
        overhead_token_count=0,
        observation_snip_chars=2000,
        events=bus,
    )
    mem.add_message(Message(role="system", content="sys"))
    for i in range(6):
        mem.add_message(Message(role="user", content=f"user turn {i} " + ("pad " * 40)))
        mem.add_message(Message(role="assistant", content=f"assistant turn {i} " + ("pad " * 40)))

    assert mem._over_token_budget()
    out = await mem.aget_history()

    assert llm.calls == 1
    assert events[0].reason == SummarizationReason.TOKEN_BUDGET_EXCEEDED
    assert out[1].role == "user"
    assert out[2].role == "assistant"
    assert "token-budget summary" in out[2].content


@pytest.mark.asyncio
async def test_message_limit_still_uses_llm_and_role_faithful_pair():
    llm = _FakeLLM(response_text="count summary")
    mem = summ_mod.SummarizingMemory(
        llm, max_history_length=6, messages_to_keep_at_end=2
    )
    for m in [
        Message(role="system", content="first"),
        Message(role="user", content="u1"),
        Message(role="assistant", content="a1"),
        Message(role="user", content="u2"),
        Message(role="assistant", content="a2"),
        Message(role="user", content="u3"),
        Message(role="assistant", content="a3"),
        Message(role="user", content="u4"),
        Message(role="assistant", content="a4"),
    ]:
        mem.add_message(m)

    out = await mem.aget_history()
    assert llm.calls == 1
    assert out[1].role == "user"
    assert out[2].role == "assistant"
    assert "count summary" in out[2].content
    assert len(out) == 1 + 2 + 2


@pytest.mark.asyncio
async def test_artifact_re_ground_injects_pinned_message(tmp_path: Path):
    artifact = tmp_path / "notes.txt"
    artifact.write_text("GROUND_TRUTH_LINE_42\n", encoding="utf-8")
    llm = _FakeLLM(response_text="with re-ground")
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        artifact_re_grounder=PathArtifactReGrounder([artifact]),
    )
    for i in range(5):
        mem.add_message(Message(role="user", content=f"u{i}"))
        mem.add_message(Message(role="assistant", content=f"a{i}"))

    out = await mem.aget_history()
    pinned = [m for m in out if m.importance == "pinned"]
    assert pinned, "re-grounded artifact must appear as pinned"
    assert any("GROUND_TRUTH_LINE_42" in m.content for m in pinned)
    assert any(str(artifact) in m.content for m in pinned)


@pytest.mark.asyncio
async def test_artifact_re_ground_missing_file_does_not_abort(tmp_path: Path, caplog):
    missing = tmp_path / "gone.txt"
    llm = _FakeLLM(response_text="ok")
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        artifact_re_grounder=PathArtifactReGrounder([missing]),
    )
    for i in range(5):
        mem.add_message(Message(role="user", content=f"u{i}"))
        mem.add_message(Message(role="assistant", content=f"a{i}"))

    with caplog.at_level(logging.WARNING):
        out = await mem.aget_history()

    assert llm.calls == 1
    assert out[2].role == "assistant"
    assert any("re-ground skipped" in r.getMessage().lower() for r in caplog.records)


@pytest.mark.asyncio
async def test_hostile_re_grounder_exception_is_swallowed():
    class BoomReGrounder:
        def refresh(self):
            raise RuntimeError("disk on fire")

    llm = _FakeLLM(response_text="still ok")
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        artifact_re_grounder=BoomReGrounder(),  # type: ignore[arg-type]
    )
    for i in range(5):
        mem.add_message(Message(role="user", content=f"u{i}"))
        mem.add_message(Message(role="assistant", content=f"a{i}"))

    out = await mem.aget_history()
    assert llm.calls == 1
    assert "still ok" in out[2].content


def test_incremental_pin_counter_tracks_adds_and_clear():
    mem = summ_mod.SummarizingMemory(_FakeLLM(), max_history_length=10, messages_to_keep_at_end=4)
    assert mem._pinned_count == 0
    mem.add_message(Message(role="user", content="a"))
    assert mem._pinned_count == 0
    mem.add_message(Message(role="user", content="b", importance="pinned"))
    assert mem._pinned_count == 1
    mem.add_message(Message(role="user", content="c", importance="pinned"))
    assert mem._pinned_count == 2
    mem.clear()
    assert mem._pinned_count == 0
    assert mem.history == []


@pytest.mark.asyncio
async def test_pin_counter_resyncs_after_llm_compaction():
    llm = _FakeLLM()
    mem = summ_mod.SummarizingMemory(llm, max_history_length=6, messages_to_keep_at_end=2)
    mem.add_message(Message(role="system", content="first"))
    mem.add_message(Message(role="user", content="u1"))
    mem.add_message(Message(role="assistant", content="PIN", importance="pinned"))
    for i in range(3, 9):
        role = "user" if i % 2 else "assistant"
        mem.add_message(Message(role=role, content=f"m{i}"))

    assert mem._pinned_count == 1
    await mem.aget_history()
    # Pinned middle message survives; counter matches history.
    assert mem._pinned_count == sum(1 for m in mem.history if m.importance == "pinned")
    assert mem._pinned_count >= 1


def test_path_artifact_re_grounder_truncates(tmp_path: Path):
    path = tmp_path / "big.txt"
    path.write_text("A" * 500 + "MID" + "B" * 500, encoding="utf-8")
    re_grounder = PathArtifactReGrounder([path], max_chars_per_file=100)
    msgs = re_grounder.refresh()
    assert len(msgs) == 1
    assert msgs[0].importance == "pinned"
    assert "[truncated" in msgs[0].content


def test_path_artifact_re_grounder_rejects_bad_max():
    with pytest.raises(ConfigurationError):
        PathArtifactReGrounder([], max_chars_per_file=0)
