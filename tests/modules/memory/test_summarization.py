# <NOT_REVIEWED>
# tests/modules/memory/test_summarization.py
import asyncio
import logging
from dataclasses import FrozenInstanceError

import pytest

import fairlib.modules.memory.summarization as summ_mod
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.message import (
    Message,
    Provenance,
    TextBlock,
)
from tests.fake_adapter import FakeAdapter

_SUMMARY = "This is a concise summary."


def _mk_msgs(n_user_assistant_pairs=6):
    """
    Create a conversation with a leading system message + alternating user/assistant.
    Total length = 1 + 2 * n_user_assistant_pairs
    """
    msgs = [Message.system("Starting user/assistant message turns.")]
    for i in range(n_user_assistant_pairs):
        msgs.append(Message.user(f"U{i + 1}"))
        msgs.append(Message.assistant(f"A{i + 1}"))
    return msgs


def test_init_validation_error():
    fake_llm = ChatModel(FakeAdapter(_SUMMARY))
    with pytest.raises(ConfigurationError):
        summ_mod.SummarizingMemory(
            fake_llm, max_history_length=5, messages_to_keep_at_end=5
        )
    with pytest.raises(ConfigurationError):
        summ_mod.SummarizingMemory(
            fake_llm, max_history_length=5, messages_to_keep_at_end=6
        )


def test_add_and_clear():
    mem = summ_mod.SummarizingMemory(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=10,
        messages_to_keep_at_end=4,
    )
    m1 = Message.user("hi")
    m2 = Message.assistant("hello")
    mem.add_message(m1)
    mem.add_message(m2)
    assert mem.get_history() == [m1, m2]  # under limit, returns history as-is
    mem.clear()
    assert mem.get_history() == []


def test_get_history_under_limit_sync_does_not_summarize():
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=10, messages_to_keep_at_end=4
    )
    msgs = _mk_msgs(n_user_assistant_pairs=3)  # total 7 messages (< 10)
    for m in msgs:
        mem.add_message(m)

    out = mem.get_history()
    assert out == msgs  # exact same list contents
    assert len(adapter.requests) == 0  # sync path under limit should not call LLM


def test_get_history_over_limit_sync_returns_placeholder_and_does_not_mutate_internal_history(
    caplog,
):
    fake_llm = ChatModel(FakeAdapter(_SUMMARY))
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=6, messages_to_keep_at_end=2
    )

    msgs = _mk_msgs(n_user_assistant_pairs=4)  # total 9 messages (> 6)
    for m in msgs:
        mem.add_message(m)

    with caplog.at_level(logging.WARNING):
        out = mem.get_history()

    # The opening message has no special standing: the placeholder pair
    # stands for it and the rest of the middle, and the request of the turn
    # in progress (U4) sits in the kept tail.
    assert len(out) == 2 + 2
    assert msgs[0] not in out
    assert out[0].role == "user"
    assert out[1].role == "assistant" and out[1].text == "...summary..."
    assert out[-2:] == msgs[-2:]  # last N intact

    # Internal history is NOT mutated by sync get_history()
    assert len(mem.history) == len(msgs) == 9

    # Verify the warning was routed through the logging subsystem (not print)
    assert any(
        "sync mode is not fully implemented" in r.getMessage() for r in caplog.records
    )


@pytest.mark.asyncio
async def test_aget_history_under_limit_async_does_not_call_llm():
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=8, messages_to_keep_at_end=3
    )

    msgs = _mk_msgs(n_user_assistant_pairs=3)  # 7 total
    for m in msgs:
        mem.add_message(m)

    out = await mem.aget_history()
    assert out == msgs
    assert len(adapter.requests) == 0


@pytest.mark.asyncio
async def test_aget_history_over_limit_summarizes_and_formats_correctly():
    adapter = FakeAdapter("Summary of middle turns.")
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=6, messages_to_keep_at_end=2
    )
    msgs = _mk_msgs(n_user_assistant_pairs=4)  # total 9
    for m in msgs:
        mem.add_message(m)

    out = await mem.aget_history()

    # 1) The opening system message is summarized like any other unpinned
    # message; the request of the turn in progress (U4) is in the tail.
    assert msgs[0] not in out
    # 2) The summary is a user/assistant exchange (role-faithful reinjection)
    assert out[0].role == "user"
    assert "brief recap" in out[0].text.lower()
    summary_msg = out[1]
    assert summary_msg.role == "assistant"
    assert summary_msg.text.startswith("--- Start of Summarized Conversation ---")
    assert "Summary of middle turns." in summary_msg.text
    assert summary_msg.text.endswith("--- End of Summarized Conversation ---")
    # 3) Tail preserves the last 'messages_to_keep_at_end' messages verbatim
    assert out[-2:] == msgs[-2:]
    # 4) Length equals 2 (user+assistant summary) + keep_end
    assert len(out) == 2 + mem.messages_to_keep_at_end

    # The LLM should have been called exactly once with a 2-message prompt:
    #   system instruction + user block of joined messages-to-summarize
    assert len(adapter.requests) == 1
    assert len(adapter.requests[-1].messages) == 2
    assert adapter.requests[-1].messages[0].role == "system"
    assert "concise summary" in adapter.requests[-1].messages[0].text.lower()
    # The user content is the joined middle section
    user_block = adapter.requests[-1].messages[1].text
    # Verify that some middle messages appear in the prompt
    assert "user: U1" in user_block and "assistant: A1" in user_block
    assert "user: U3" in user_block and "assistant: A3" in user_block

    # Internal history MUST be updated to the summarized structure
    assert mem.history == out


@pytest.mark.asyncio
async def test_aget_history_second_call_does_not_resummarize_if_within_limit():
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=6, messages_to_keep_at_end=2
    )

    msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total (will summarize once)
    for m in msgs:
        mem.add_message(m)

    out1 = await mem.aget_history()
    # After summarization, history length is 2 + keep_end = 4, now under limit
    assert len(out1) == 2 + mem.messages_to_keep_at_end
    calls_after_first = len(adapter.requests)

    # Call again without adding new messages -> should NOT summarize again
    out2 = await mem.aget_history()
    assert out2 == out1
    assert len(adapter.requests) == calls_after_first  # no new calls


# =================================================================
# Phase C tests - Memory pinning + MemorySummarizedEvent
# =================================================================


def _pin(content):
    """Convenience constructor for a pinned user message."""
    return Message.user(content, importance="pinned")


def _norm(content, role="user"):
    """Convenience constructor for a normal-importance message."""
    return Message(role=role, content=(TextBlock(content),))


class TestSummarizingMemoryPinningAsync:
    """C1, C3: pinned messages survive summarization verbatim and do not
    leak into the LLM summarization input.
    """

    @pytest.mark.asyncio
    async def test_c1_pinned_message_preserved_in_returned_history(self):
        fake_llm = ChatModel(FakeAdapter("Summary of normal turns."))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=6, messages_to_keep_at_end=2
        )
        # Layout: [system, U1, A1(pinned), U2, A2, U3, A3, U4, A4]
        msgs = [
            _norm("system instruction", role="system"),
            _norm("U1"),
            Message.assistant("A1-PINNED", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        pinned_in_out = [m for m in out if m.importance == "pinned"]
        assert len(pinned_in_out) == 1
        assert pinned_in_out[0].text == "A1-PINNED"

    @pytest.mark.asyncio
    async def test_c3_pinned_messages_not_in_llm_summarization_prompt(self):
        adapter = FakeAdapter("Summary.")
        fake_llm = ChatModel(adapter)
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=6, messages_to_keep_at_end=2
        )
        msgs = [
            _norm("system", role="system"),
            _norm("U1"),
            Message.assistant("PINNED-SHOULD-NOT-LEAK", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        await mem.aget_history()

        # The user-content block of the summarization prompt is adapter.requests[-1].messages[1].content
        user_block = adapter.requests[-1].messages[1].text
        assert "PINNED-SHOULD-NOT-LEAK" not in user_block

    @pytest.mark.asyncio
    async def test_pinned_messages_preserve_relative_order(self):
        """Multiple pinned messages keep their original relative order in the
        reconstructed history.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=6, messages_to_keep_at_end=2
        )
        msgs = [
            _norm("system", role="system"),
            _norm("U1"),
            Message.user("P-FIRST", importance="pinned"),
            _norm("A1", role="assistant"),
            Message.user("P-SECOND", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        pinned_contents = [m.text for m in out if m.importance == "pinned"]
        assert pinned_contents == ["P-FIRST", "P-SECOND"]

    @pytest.mark.asyncio
    async def test_pinned_message_keeps_importance_field_in_returned_history(self):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=6, messages_to_keep_at_end=2
        )
        msgs = [
            _norm("system", role="system"),
            _norm("U1"),
            Message.assistant("ANSWER", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        # Find the pinned-in-out and assert importance is still "pinned"
        survivor = next(m for m in out if m.text == "ANSWER")
        assert survivor.importance == "pinned"

    @pytest.mark.asyncio
    async def test_all_middle_pinned_returns_verbatim_and_no_event_fires(self):
        """Closes the coverage gap on the all-pinned-middle branch. When every
        message in the summarizable slice is pinned, the framework returns the
        verbatim history (never silently drops pinned content) and does NOT
        fire the summarization event because no summarization actually
        occurred.
        """
        adapter = FakeAdapter(_SUMMARY)
        fake_llm = ChatModel(adapter)
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=4,
            messages_to_keep_at_end=2,
            events=bus,
        )
        # Layout: [first] + 4 pinned middle + 2 last_n. Total 7 > max_history_length=4.
        msgs = [
            Message.system("first"),
            Message.user("P1", importance="pinned"),
            Message.user("P2", importance="pinned"),
            Message.user("P3", importance="pinned"),
            Message.user("P4", importance="pinned"),
            Message.user("last1"),
            Message.assistant("last2"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        # Verbatim history returned: no compression occurred
        assert out == msgs
        # Internal history unchanged
        assert mem.history == msgs
        # No LLM call was made
        assert len(adapter.requests) == 0
        # No summarization event fired (no summarization occurred)
        assert events == []

    @pytest.mark.asyncio
    async def test_all_middle_pinned_still_drops_orphan_observation(self):
        """Regression: the all-pinned-middle branch must still sanitize.

        Every other return path in aget_history passes through
        sanitize_history; this branch (no summarization because the whole
        summarizable slice is pinned) must too. An orphaned observation
        present in the verbatim history would otherwise reach the planner
        and reopen the orphaned-observation parse-error cascade
        the sanitizer exists to close. No LLM call and no event still hold,
        because no summarization actually occurred.
        """
        adapter = FakeAdapter(_SUMMARY)
        fake_llm = ChatModel(adapter)
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=4,
            messages_to_keep_at_end=2,
            events=bus,
        )
        # Layout: [first] + 3 pinned middle + 2 last_n (total 6 > 4). The
        # summarizable slice (non-pinned middle) is empty, so the
        # all-pinned branch fires. An orphaned observation sits in last_n:
        # a stamped observation not preceded by an assistant.
        orphan = Message.user(
            "Observation: orphaned", provenance=Provenance.OBSERVATION
        )
        msgs = [
            Message.system("first"),
            Message.user("P1", importance="pinned"),
            Message.user("P2", importance="pinned"),
            Message.user("P3", importance="pinned"),
            orphan,
            Message.assistant("last2"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        # The orphan is dropped from the returned read-side view.
        assert orphan not in out
        assert out == [m for m in msgs if m is not orphan]
        # The log keeps the orphan's record; the view leaves it out.
        assert mem.history == out
        assert any(
            getattr(record, "message", None) is orphan
            for record in mem.session_log.records
        )
        # Still no summarization: no LLM call and no event.
        assert len(adapter.requests) == 0
        assert events == []

    @pytest.mark.asyncio
    async def test_messages_to_keep_at_end_zero_does_not_duplicate_first(self):
        """Guards against the Python footgun where history[-0:] returns the
        full list, not empty. A messages_to_keep_at_end=0 configuration must
        produce a clean reconstruction that duplicates nothing and keeps the
        request of the turn in progress.
        """
        fake_llm = ChatModel(FakeAdapter("Summary of all middle."))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=4, messages_to_keep_at_end=0
        )
        msgs = [
            Message.system("FIRST"),
            Message.user("m1"),
            Message.assistant("m2"),
            Message.user("m3"),
            Message.assistant("m4"),
            Message.user("m5"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        # Reconstruction is [user, assistant] summary + the request (m5)
        # when keep_at_end=0; the opening message is summarized.
        assert len(out) == 3
        assert sum(1 for m in out if m.text == "FIRST") == 0
        assert out[0].role == "user"
        assert out[1].role == "assistant"
        assert "Summary of all middle." in out[1].text
        assert out[2] is msgs[-1]
        assert sum(1 for m in out if m.text == "m5") == 1


class TestSummarizingMemoryBusEvents:
    """C2, C4: a MemorySummarizedEvent is emitted on the event bus exactly
    once per summarization with a correctly populated payload. No event is
    emitted when history is short.
    """

    @pytest.mark.asyncio
    async def test_c2_callback_fires_once_with_correct_payload(self):
        fake_llm = ChatModel(FakeAdapter("Summary content."))
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = [
            _norm("system", role="system"),
            _norm("U1"),
            Message.assistant("A1-PINNED", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        await mem.aget_history()

        assert len(events) == 1
        event = events[0]
        assert isinstance(event, MemorySummarizedEvent)
        # dropped excludes the pinned message
        dropped_contents = [m.text for m in event.dropped]
        assert "A1-PINNED" not in dropped_contents
        # kept includes the pinned message
        kept_contents = [m.text for m in event.kept]
        assert "A1-PINNED" in kept_contents
        # summary is a Message with the LLM's response wrapped (assistant role)
        assert event.summary.role == "assistant"
        assert "Summary content." in event.summary.text
        # default reason
        assert event.reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED

    @pytest.mark.asyncio
    async def test_c4_callback_does_not_fire_when_history_under_limit(self):
        adapter = FakeAdapter(_SUMMARY)
        fake_llm = ChatModel(adapter)
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=10,
            messages_to_keep_at_end=4,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=3)  # 7 total < 10
        for m in msgs:
            mem.add_message(m)

        await mem.aget_history()

        assert events == []
        assert len(adapter.requests) == 0

    @pytest.mark.asyncio
    async def test_callback_exception_does_not_break_aget_history(self, caplog):
        """A bad subscriber must not take down the agent. The framework logs
        at WARNING (with exc_info) and continues.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))

        def bad_subscriber(event):
            raise RuntimeError("subscriber explosion")

        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, bad_subscriber)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)
        for m in msgs:
            mem.add_message(m)

        # Must not raise
        with caplog.at_level(logging.WARNING):
            out = await mem.aget_history()

        assert len(out) == 2 + mem.messages_to_keep_at_end
        # Some log record should reference the subscriber failure with exc_info
        relevant = [r for r in caplog.records if "subscriber" in r.getMessage().lower()]
        assert relevant, "subscriber failure was not logged"
        assert any(r.exc_info is not None for r in relevant), (
            "traceback was not captured"
        )

    @pytest.mark.asyncio
    async def test_subscriber_mutation_does_not_corrupt_history(self):
        """A subscriber cannot change a Message in event.kept or event.summary:
        every field write and every metadata write is refused, so what the
        framework holds in self.history is untouched on the success path.
        """
        fake_llm = ChatModel(FakeAdapter("Concise summary."))

        captured = {}
        refused = []

        def hostile_subscriber(event):
            captured["kept_len"] = len(event.kept)
            refused.extend(_attempt_tampering((*event.kept, event.summary)))

        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, hostile_subscriber)
        mem = summ_mod.SummarizingMemory(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)
        for m in msgs:
            mem.add_message(m)

        await mem.aget_history()

        assert captured["kept_len"] > 0, "test sanity: subscriber must have run"
        assert refused and all(refused), "a tampering write was accepted"
        assert all(m.text != "TAMPERED" for m in mem.history)
        assert all("tampered" not in m.metadata for m in mem.history)

    @pytest.mark.asyncio
    async def test_subscriber_mutation_isolation_on_adapter_failure_path(self):
        """Same guarantee on the adapter_failure_fallback path, where event.kept
        holds the verbatim self.history messages themselves.
        """
        raising_llm = ChatModel(
            FakeAdapter(
                AdapterError(
                    "simulated provider failure", provider="fake", raw_output=None
                )
            )
        )
        refused = []

        def hostile_subscriber(event):
            refused.extend(_attempt_tampering(event.kept))

        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, hostile_subscriber)
        mem = summ_mod.SummarizingMemory(
            raising_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)
        for m in msgs:
            mem.add_message(m)

        await mem.aget_history()

        assert refused and all(refused), "a tampering write was accepted"
        assert all(m.text != "TAMPERED" for m in mem.history)
        assert all("tampered" not in m.metadata for m in mem.history)


def _attempt_tampering(messages):
    """Try a field write and a metadata write on each message; True per refusal."""
    outcomes = []
    for message in messages:
        try:
            message.content = "TAMPERED"
        except FrozenInstanceError:
            outcomes.append(True)
        else:
            outcomes.append(False)
        try:
            message.metadata["tampered"] = True
        except TypeError:
            outcomes.append(True)
        else:
            outcomes.append(False)
    return outcomes


class TestSummarizingMemoryEightyPercentWarning:
    """Framework logs a warning when pinned messages exceed 80% of
    max_history_length. Latch is edge-triggered (fires on transition from
    below to at-or-above the threshold), not level-triggered.
    """

    def test_warning_fires_when_pinned_count_crosses_80pct(self, caplog):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        # 80% of 10 is 8 -> threshold crosses on the 8th pinned message
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            for i in range(7):
                mem.add_message(_pin(f"P{i}"))
            # Up to 7 pinned, no warning yet (under 80% of 10 = 8.0)
            assert not any("pinned" in r.getMessage().lower() for r in caplog.records)
            # 8th pinned crosses the threshold
            mem.add_message(_pin("P7"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        # Edge-trigger contract: exactly one warning fires at the crossing,
        # not multiple, even though add_message was called eight times in total.
        assert len(pin_warnings) == 1

    def test_warning_does_not_fire_when_pinned_count_stays_below_threshold(
        self, caplog
    ):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            for i in range(5):
                mem.add_message(_pin(f"P{i}"))
            for i in range(5):
                mem.add_message(_norm(f"N{i}"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        assert pin_warnings == []

    def test_warning_is_edge_triggered_not_level_triggered(self, caplog):
        """Latch on the edge transition: cross from <80% to >=80% fires once.
        Subsequent adds while still over the threshold do NOT re-fire.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            # First 7 keep us below 80%
            for i in range(7):
                mem.add_message(_pin(f"P{i}"))
            # 8th crosses the edge -> 1 warning
            mem.add_message(_pin("P7"))
            # 9th and 10th also above the edge but should not re-fire
            mem.add_message(_pin("P8"))
            mem.add_message(_pin("P9"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        # Exactly one edge-triggered warning across the lifetime
        assert len(pin_warnings) == 1

    def test_the_warning_fires_again_after_the_log_is_reset_under_it(self, caplog):
        """A stateless agent resets the log, not the memory; the count follows the view."""
        mem = summ_mod.SummarizingMemory(
            ChatModel(FakeAdapter(_SUMMARY)),
            max_history_length=10,
            messages_to_keep_at_end=4,
        )
        with caplog.at_level(logging.WARNING):
            for i in range(8):
                mem.add_message(_pin(f"P{i}"))
            asyncio.run(mem.session_log.reset())
            for i in range(8):
                mem.add_message(_pin(f"Q{i}"))

        pin_warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "pinned" in r.getMessage().lower()
        ]
        assert len(pin_warnings) == 2


class TestSummarizingMemorySyncPath:
    """C7: sync get_history() under-limit returns history as before. Over-limit
    behavior is unchanged from before pinning was added (placeholder pattern + warning) -
    pinning is not honored on the sync path because the sync path itself is
    not the supported summarization surface. Documented divergence; the
    backwards-compat tests above already pin this for non-pinned histories.
    This test pins it for pinned histories.
    """

    def test_sync_over_limit_does_not_honor_pinning_uses_placeholder(self, capsys):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summ_mod.SummarizingMemory(
            fake_llm, max_history_length=6, messages_to_keep_at_end=2
        )
        msgs = [
            _norm("system", role="system"),
            _norm("U1"),
            Message.assistant("PINNED", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            mem.add_message(m)

        out = mem.get_history()

        # Sync path returns placeholder layout: user/assistant stub + last N
        assert len(out) == 2 + 2
        # The placeholder is a user/assistant pair - pinning was not honored
        assert out[0].role == "user"
        assert out[1].role == "assistant"
        assert out[1].text == "...summary..."
        # Internal history is NOT mutated by sync get_history()
        assert mem.history == msgs


class TestSummarizingMemoryRecoveryPhaseD:
    """Phase D: when summarization LLM fails with AdapterError, aget_history
    returns the verbatim history (no compression that round) and emits the
    event with a placeholder summary message and reason='adapter_failure_fallback'.
    """

    @pytest.mark.asyncio
    async def test_d1_adapter_error_returns_verbatim_history_and_emits_event(self):
        raising_llm = ChatModel(
            FakeAdapter(
                AdapterError(
                    "simulated provider failure", provider="fake", raw_output=None
                )
            )
        )
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summ_mod.SummarizingMemory(
            raising_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total > 6
        for m in msgs:
            mem.add_message(m)

        out = await mem.aget_history()

        # Verbatim history returned (no compression that round)
        assert out == msgs
        # Internal history is unchanged
        assert mem.history == msgs
        # Event fired with adapter_failure_fallback reason
        assert len(events) == 1
        event = events[0]
        assert event.reason is SummarizationReason.ADAPTER_FAILURE_FALLBACK
        # Summary is a placeholder Message
        assert isinstance(event.summary, Message)
        assert event.summary.role == "assistant"

    @pytest.mark.asyncio
    async def test_d2_adapter_error_without_callback_returns_verbatim_and_logs(
        self, caplog
    ):
        # With no event bus configured, the AdapterError fallback must still
        # return the verbatim history and log a WARNING. Exercises the
        # _emit_summarized_event early-return branch on the failure path.
        raising_llm = ChatModel(
            FakeAdapter(
                AdapterError(
                    "simulated provider failure", provider="fake", raw_output=None
                )
            )
        )
        mem = summ_mod.SummarizingMemory(
            raising_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total > 6
        for m in msgs:
            mem.add_message(m)

        with caplog.at_level(
            logging.WARNING,
            logger="fairlib.modules.memory.summarization",
        ):
            out = await mem.aget_history()

        assert out == msgs
        assert mem.history == msgs
        assert any("Summarization LLM failed" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_tail_slice_never_splits_batch_turn_from_its_observations():
    """A multi-action turn commits assistant + N observations. If the verbatim
    tail sliced between them, the assistant head would be summarized away and
    sanitation would drop the whole surviving run - the planner would silently
    lose every recent tool result. The tail must extend back to the run's head."""
    mem = summ_mod.SummarizingMemory(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=8,
        messages_to_keep_at_end=4,
    )
    for m in _mk_msgs(2):
        mem.add_message(m)
    mem.add_message(Message.assistant("batch turn"))
    for i in range(4):
        mem.add_message(
            Message.user(f"Observation: o{i + 1}", provenance=Provenance.OBSERVATION)
        )
    # 10 messages > 8 triggers summarization; a naive tail of 4 would be
    # exactly the four observations, beheading the batch turn.

    history = await mem.aget_history()

    contents = [m.text for m in history]
    kept_observations = [c for c in contents if c.startswith("Observation: ")]
    assert kept_observations == [
        "Observation: o1",
        "Observation: o2",
        "Observation: o3",
        "Observation: o4",
    ], f"batch observations must survive summarization; got {contents}"
    assert "batch turn" in contents, (
        "the assistant head must be kept verbatim with its observation run"
    )


@pytest.mark.asyncio
async def test_walk_back_that_cannot_compress_skips_the_llm_entirely():
    """When one turn is wider than the keep-at-end window, the walk-back can
    leave nothing summarizable but the previous summary. Re-invoking the LLM
    then would produce a summary-of-the-summary on every read - a wasted call
    and a spurious event per agent step with no compression. The guard skips
    compression instead and repeated reads stay stable."""
    adapter = FakeAdapter(_SUMMARY)
    llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        llm, max_history_length=10, messages_to_keep_at_end=4
    )
    mem.add_message(Message.user("task"))
    mem.add_message(Message.system("old summary"))
    mem.add_message(Message.assistant("batch turn"))
    for i in range(8):
        mem.add_message(
            Message.user(f"Observation: o{i + 1}", provenance=Provenance.OBSERVATION)
        )
    # 11 messages > 10; the tail walk-back reaches back to the assistant head,
    # leaving middle = [old summary] only - compression cannot shrink this.

    first_read = await mem.aget_history()
    second_read = await mem.aget_history()

    assert len(adapter.requests) == 0, "no-compression reads must not invoke the LLM"
    assert [m.text for m in first_read] == [m.text for m in second_read]
    contents = [m.text for m in first_read]
    assert "batch turn" in contents
    assert sum(1 for c in contents if c.startswith("Observation: ")) == 8


def test_sync_get_history_keeps_batch_turn_with_its_observations():
    """The sync placeholder path shares the turn-boundary rule: the tail must
    not start inside an assistant + observation run, or sanitation drops all
    of the turn's results from the view sync callers plan against."""
    mem = summ_mod.SummarizingMemory(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=10,
        messages_to_keep_at_end=4,
    )
    for m in _mk_msgs(3):
        mem.add_message(m)
    mem.add_message(Message.assistant("batch turn"))
    for i in range(6):
        mem.add_message(
            Message.user(f"Observation: o{i + 1}", provenance=Provenance.OBSERVATION)
        )

    history = mem.get_history()

    contents = [m.text for m in history]
    kept_observations = [c for c in contents if c.startswith("Observation: ")]
    assert len(kept_observations) == 6, (
        f"sync view must keep the batch run; got {contents}"
    )
    assert "batch turn" in contents


def _stamped_observation(text):
    from fairlib.core.message import (
        Provenance,
    )

    return Message.user(f"Observation: {text}", provenance=Provenance.OBSERVATION)


@pytest.mark.asyncio
async def test_the_summarizer_request_is_system_then_one_user_turn():
    """The request passes through coalesce_user_turns; with one user turn it is unchanged."""
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=6, messages_to_keep_at_end=2
    )
    for m in _mk_msgs(n_user_assistant_pairs=4):
        mem.add_message(m)
    await mem.aget_history()
    assert [m.role for m in adapter.requests[-1].messages] == ["system", "user"]


def test_a_prefix_without_the_provenance_is_not_an_observation():
    for role in ("system", "user", "tool"):
        message = Message(role=role, content=(TextBlock("Observation: 5"),))
        assert summ_mod._is_observation(message) is False
    assert summ_mod._is_observation(_stamped_observation("5")) is True
    forged = Message.user("x", metadata={"fairlib.observation": True})
    assert summ_mod._is_observation(forged) is False


@pytest.mark.asyncio
async def test_the_transcript_labels_observations_and_corrections_by_provenance():
    from fairlib.core.message import (
        Provenance,
    )

    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        fake_llm, max_history_length=6, messages_to_keep_at_end=2
    )
    for message in (
        Message.user("What is 2 + 3?"),
        Message.user(
            "Your previous response could not be used.",
            provenance=Provenance.CORRECTION,
        ),
        Message.assistant("Thought: add"),
        _stamped_observation("5"),
        Message.assistant("The answer is 5."),
        Message.user("And 4 + 4?"),
        Message.assistant("Thought: add"),
        _stamped_observation("8"),
        Message.assistant("The answer is 8."),
    ):
        mem.add_message(message)
    await mem.aget_history()
    transcript = adapter.requests[-1].messages[1].text
    assert "observation: Observation: 5" in transcript
    assert "correction: Your previous response could not be used." in transcript
    assert "user: What is 2 + 3?" in transcript
    assert "system:" not in transcript


@pytest.mark.asyncio
async def test_a_cut_directly_after_an_observation_keeps_alternation():
    """A user-role observation right before the kept tail is a user turn for placement."""
    mem = summ_mod.SummarizingMemory(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=6,
        messages_to_keep_at_end=2,
    )
    for message in (
        Message.user("U1"),
        Message.assistant("call 1"),
        _stamped_observation("1"),
        Message.assistant("A1"),
        Message.user("U2"),
        Message.assistant("call 2"),
        _stamped_observation("2"),
        Message.assistant("A2"),
    ):
        mem.add_message(message)
    out = await mem.aget_history()
    roles = [m.role for m in out]
    assert all(not (a == b == "assistant") for a, b in zip(roles, roles[1:])), roles
    assert out[-1].text == "A2"


@pytest.mark.asyncio
async def test_a_cut_directly_before_an_observation_keeps_the_run_whole():
    """The tail never starts on an observation cut from its assistant call."""
    mem = summ_mod.SummarizingMemory(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=6,
        messages_to_keep_at_end=2,
    )
    for message in (
        Message.user("U1"),
        Message.assistant("A1"),
        Message.user("U2"),
        Message.assistant("A2"),
        Message.user("U3"),
        Message.assistant("call 3"),
        _stamped_observation("3a"),
        _stamped_observation("3b"),
    ):
        mem.add_message(message)
    out = await mem.aget_history()
    contents = [m.text for m in out]
    assert "Observation: 3a" in contents and "Observation: 3b" in contents
    call = contents.index("call 3")
    assert contents[call + 1 : call + 3] == ["Observation: 3a", "Observation: 3b"]
    roles = [m.role for m in out]
    assert all(not (a == b == "assistant") for a, b in zip(roles, roles[1:])), roles


@pytest.mark.asyncio
async def test_the_summarizer_s_own_options_are_its_call_keywords():
    adapter = FakeAdapter(_SUMMARY)
    llm = ChatModel(adapter)
    mem = summ_mod.SummarizingMemory(
        llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        generation_options={"max_tokens": 300, "temperature": 0},
    )
    for m in _mk_msgs(n_user_assistant_pairs=4):
        mem.add_message(m)
    await mem.aget_history()
    assert dict(adapter.requests[-1].options) == {"max_tokens": 300, "temperature": 0}


def test_the_summarizer_refuses_an_option_outside_the_vocabulary():
    with pytest.raises(ConfigurationError, match="provider-neutral"):
        summ_mod.SummarizingMemory(
            ChatModel(FakeAdapter(_SUMMARY)), generation_options={"extra_body": {}}
        )


@pytest.mark.asyncio
async def test_a_run_s_options_reach_the_summarizer_and_its_own_win_per_name():
    from fairlib.core.generation_options import generation_options_scope

    adapter = FakeAdapter(_SUMMARY)
    mem = summ_mod.SummarizingMemory(
        ChatModel(adapter),
        max_history_length=6,
        messages_to_keep_at_end=2,
        generation_options={"max_tokens": 300},
    )
    for m in _mk_msgs(n_user_assistant_pairs=4):
        mem.add_message(m)
    with generation_options_scope({"max_tokens": 50, "seed": 9}):
        await mem.aget_history()
    assert dict(adapter.requests[-1].options) == {"max_tokens": 300, "seed": 9}


def _cut(content: str) -> Message:
    from fairlib.core.message import DoneReason, Usage

    return Message.assistant(content, usage=Usage(done_reason=DoneReason.LENGTH))


def _whole(content: str) -> Message:
    from fairlib.core.message import DoneReason, Usage

    return Message.assistant(content, usage=Usage(done_reason=DoneReason.STOP))


def _turn_with_steps() -> list:
    """Earlier turns, then a request whose own steps run past the limit."""
    msgs = _mk_msgs(n_user_assistant_pairs=2)
    msgs.append(Message.user("the request"))
    for step in ("a", "b", "c"):
        msgs.append(Message.assistant(f"Action: step {step}"))
        msgs.append(
            Message.user(f"Observation: {step}", provenance=Provenance.OBSERVATION)
        )
    return msgs


async def _compact(llm, msgs) -> tuple:
    events = []
    bus = AgentEventBus()
    bus.subscribe(MemorySummarizedEvent, events.append)
    mem = summ_mod.SummarizingMemory(
        llm, max_history_length=6, messages_to_keep_at_end=2, events=bus
    )
    for m in msgs:
        mem.add_message(m)
    out = await mem.aget_history()
    return mem, out, events


@pytest.mark.asyncio
async def test_a_summary_cut_off_by_its_output_budget_keeps_the_history_verbatim():
    msgs = _turn_with_steps()
    mem, out, events = await _compact(
        ChatModel(FakeAdapter(_cut("The earlier turns wer"))), msgs
    )
    assert mem.history == msgs
    assert out == msgs
    assert [e.reason for e in events] == [SummarizationReason.SUMMARY_TRUNCATED]
    assert events[0].dropped == ()
    assert list(events[0].kept) == msgs


@pytest.mark.asyncio
async def test_a_blank_summary_keeps_the_history_verbatim():
    msgs = _turn_with_steps()
    mem, out, events = await _compact(ChatModel(FakeAdapter(_whole("  \n "))), msgs)
    assert mem.history == msgs
    assert out == msgs
    assert [e.reason for e in events] == [SummarizationReason.SUMMARY_EMPTY]
    assert events[0].dropped == ()


@pytest.mark.asyncio
async def test_a_cut_steps_summary_keeps_both_sides_verbatim():
    msgs = _turn_with_steps()
    adapter = FakeAdapter([_whole("Earlier turns."), _cut("The steps so f")])
    llm = ChatModel(adapter)
    mem, out, events = await _compact(llm, msgs)
    # Both summaries are asked for before the history changes, and one bad
    # summary of the two keeps both sides verbatim.
    assert len(adapter.requests) == 2
    assert mem.history == msgs
    assert [e.reason for e in events] == [SummarizationReason.SUMMARY_TRUNCATED]


@pytest.mark.asyncio
async def test_a_summary_without_usage_is_judged_by_its_content():
    msgs = _turn_with_steps()
    reply = Message.assistant("A whole summary.")
    mem, out, events = await _compact(ChatModel(FakeAdapter(reply)), msgs)
    assert len(mem.history) < len(msgs)
    assert events
    assert all(
        e.reason is SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED for e in events
    )


@pytest.mark.asyncio
async def test_a_summarizer_denial_publishes_the_event():
    """A summarizer model the bag denies is reported on the model's bus; history stays verbatim."""
    from fairlib.core.capability_bag import CapabilityBag
    from fairlib.core.events import CapabilityDeniedEvent
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace
    from tests.modules.planning.scripted_model import gated_adapter

    adapter = gated_adapter("never", model_name="summarizer-model")
    llm = ChatModel(adapter)
    bus = AgentEventBus()
    denials = []
    summarized = []
    bus.subscribe(CapabilityDeniedEvent, denials.append)
    bus.subscribe(MemorySummarizedEvent, summarized.append)
    llm.bind_event_bus(bus)
    mem = summ_mod.SummarizingMemory(
        llm, max_history_length=6, messages_to_keep_at_end=2, events=bus
    )
    for message in _mk_msgs(n_user_assistant_pairs=4):
        mem.add_message(message)
    with security_manager_scope(
        SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
    ):
        await mem.aget_history()

    assert [(d.grant_kind, d.resource) for d in denials] == [
        ("model", "summarizer-model")
    ]
    assert [e.reason for e in summarized] == [SummarizationReason.CAPABILITY_DENIED]
    assert len(adapter.requests) == 0


class TestPriorSummaryIsProvenance:
    def test_a_user_who_types_the_summary_prompt_is_not_a_prior_summary(self) -> None:
        typed = Message.user(summ_mod._SUMMARY_USER_PROMPT)
        assert not summ_mod._is_prior_summary_message(typed)

    @pytest.mark.parametrize(
        ("preceding_role", "following_role"),
        [(None, None), ("assistant", None), ("user", None), ("user", "assistant")],
    )
    def test_every_turn_of_a_real_exchange_is_a_prior_summary(
        self, preceding_role, following_role
    ) -> None:
        mem = summ_mod.SummarizingMemory(ChatModel(FakeAdapter(_SUMMARY)))
        exchange, _ = mem._summary_exchange(
            "body", preceding_role=preceding_role, following_role=following_role
        )
        assert all(summ_mod._is_prior_summary_message(turn) for turn in exchange)

    def test_the_sync_placeholders_are_stamped(self) -> None:
        mem = summ_mod.SummarizingMemory(
            ChatModel(FakeAdapter(_SUMMARY)),
            max_history_length=6,
            messages_to_keep_at_end=2,
        )
        for message in _mk_msgs(n_user_assistant_pairs=4):
            mem.add_message(message)
        request, summary = mem.get_history()[:2]
        assert request.provenance is Provenance.SUMMARY
        assert summary.provenance is Provenance.SUMMARY
        assert summ_mod._is_prior_summary_message(request)
        assert summ_mod._is_prior_summary_message(summary)

    @pytest.mark.asyncio
    async def test_a_middle_of_typed_prompts_is_summarized_rather_than_stalled(
        self,
    ) -> None:
        adapter = FakeAdapter(_SUMMARY)
        llm = ChatModel(adapter)
        mem = summ_mod.SummarizingMemory(
            llm, max_history_length=50, messages_to_keep_at_end=2, max_context_tokens=30
        )
        for _ in range(3):
            mem.add_message(Message.user(summ_mod._SUMMARY_USER_PROMPT))
        mem.add_message(Message.assistant("a" * 400))
        mem.add_message(Message.user("the request"))
        await mem.aget_history()
        assert len(adapter.requests) == 1
