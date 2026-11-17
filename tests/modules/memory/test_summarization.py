# tests/modules/memory/test_summarization.py
import logging
from dataclasses import FrozenInstanceError

import pytest

import fairlib.modules.memory.compactors as comp_mod
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import CompactionFailedEvent, MemorySummarizedEvent
from fairlib.core.message import (
    Message,
    Observation,
    Provenance,
    Role,
    TextBlock,
)
from fairlib.core.session_records import Commit
from fairlib.modules.memory._compaction_text import SUMMARY_BANNER_OPEN
from fairlib.modules.memory.compactors import SummarizingCompactor
from tests.core.compacting_log import summarizing_log
from tests.fake_adapter import FakeAdapter


def _summary_of(event: MemorySummarizedEvent) -> Message:
    """The summary message a compaction's event holds."""
    return next(
        m
        for m in event.messages
        if m.provenance is Provenance.SUMMARY and SUMMARY_BANNER_OPEN in m.text
    )


_SUMMARY = "This is a concise summary."


def _mk_msgs(n_user_assistant_pairs=6):
    """
    Create a conversation with a leading user turn + alternating user/assistant.
    Total length = 1 + 2 * n_user_assistant_pairs
    """
    msgs = [Message.user("Starting user/assistant message turns.")]
    for i in range(n_user_assistant_pairs):
        msgs.append(Message.user(f"U{i + 1}"))
        msgs.append(Message.assistant(f"A{i + 1}"))
    return msgs


def test_init_validation_error():
    fake_llm = ChatModel(FakeAdapter(_SUMMARY))
    with pytest.raises(ConfigurationError):
        SummarizingCompactor(fake_llm, max_history_length=5, messages_to_keep_at_end=5)
    with pytest.raises(ConfigurationError):
        SummarizingCompactor(fake_llm, max_history_length=5, messages_to_keep_at_end=6)


@pytest.mark.asyncio
async def test_a_read_under_limit_does_not_call_llm():
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summarizing_log(fake_llm, max_history_length=8, messages_to_keep_at_end=3)

    msgs = _mk_msgs(n_user_assistant_pairs=3)  # 7 total
    for m in msgs:
        await mem.commit(m)

    out = await mem.read()
    assert out == msgs
    assert len(adapter.requests) == 0


@pytest.mark.asyncio
async def test_a_read_over_limit_summarizes_and_formats_correctly():
    adapter = FakeAdapter("Summary of middle turns.")
    fake_llm = ChatModel(adapter)
    mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
    msgs = _mk_msgs(n_user_assistant_pairs=4)  # total 9
    for m in msgs:
        await mem.commit(m)

    out = await mem.read()

    # 1) The opening turn is summarized like any other unpinned
    # message; the request of the turn in progress (U4) is in the tail.
    assert msgs[0] not in out
    # 2) The summary is a user/assistant exchange (role-faithful reinjection)
    assert out[0].role == "user"
    assert "brief recap" in out[0].text.lower()
    assert "above" not in out[0].text
    summary_msg = out[1]
    assert summary_msg.role == "assistant"
    assert summary_msg.text.startswith("--- Start of Summarized Conversation ---")
    assert "Summary of middle turns." in summary_msg.text
    assert summary_msg.text.endswith("--- End of Summarized Conversation ---")
    # 3) Tail preserves the last 'messages_to_keep_at_end' messages verbatim
    assert out[-2:] == msgs[-2:]
    # 4) Length equals 2 (user+assistant summary) + keep_end
    assert isinstance(mem.compactor, SummarizingCompactor)
    assert len(out) == 2 + mem.compactor.messages_to_keep_at_end

    # The LLM should have been called exactly once with a 2-message prompt:
    #   system instruction + user block of joined messages-to-summarize
    assert len(adapter.requests) == 1
    assert len(adapter.requests[-1].messages) == 2
    assert adapter.requests[-1].messages[0].role == "system"
    assert (
        "summarize the following exchange"
        in adapter.requests[-1].messages[0].text.lower()
    )
    # The user content is the joined middle section
    user_block = adapter.requests[-1].messages[1].text
    # Verify that some middle messages appear in the prompt
    assert "user: U1" in user_block and "assistant: A1" in user_block
    assert "user: U3" in user_block and "assistant: A3" in user_block

    assert mem.view == out


@pytest.mark.asyncio
async def test_a_second_read_does_not_resummarize_if_within_limit():
    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)

    msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total (will summarize once)
    for m in msgs:
        await mem.commit(m)

    out1 = await mem.read()
    # After summarization, history length is 2 + keep_end = 4, now under limit
    assert isinstance(mem.compactor, SummarizingCompactor)
    assert len(out1) == 2 + mem.compactor.messages_to_keep_at_end
    calls_after_first = len(adapter.requests)

    # Call again without adding new messages -> should NOT summarize again
    out2 = await mem.read()
    assert out2 == out1
    assert len(adapter.requests) == calls_after_first  # no new calls


# =================================================================
# Phase C tests - Memory pinning + MemorySummarizedEvent
# =================================================================


def _pin(content):
    """Convenience constructor for a pinned user message."""
    return Message.user(content, importance="pinned")


def _norm(content, role: Role = "user"):
    """Convenience constructor for a normal-importance message."""
    return Message(role=role, content=(TextBlock(content),))


class TestSummarizingCompactorPinning:
    """C1, C3: pinned messages survive summarization verbatim and do not
    leak into the LLM summarization input.
    """

    @pytest.mark.asyncio
    async def test_c1_pinned_message_preserved_in_returned_history(self):
        fake_llm = ChatModel(FakeAdapter("Summary of normal turns."))
        mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
        # Layout: [opening, U1, A1-PINNED (a pinned user turn), U2, A2, U3, A3, U4, A4]
        msgs = [
            _norm("opening"),
            _norm("U1"),
            Message.user("A1-PINNED", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

        pinned_in_out = [m for m in out if m.importance == "pinned"]
        assert len(pinned_in_out) == 1
        assert pinned_in_out[0].text == "A1-PINNED"

    @pytest.mark.asyncio
    async def test_c3_pinned_messages_not_in_llm_summarization_prompt(self):
        adapter = FakeAdapter("Summary.")
        fake_llm = ChatModel(adapter)
        mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
        msgs = [
            _norm("opening"),
            _norm("U1"),
            Message.user("PINNED-SHOULD-NOT-LEAK", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            await mem.commit(m)

        await mem.read()

        # The user-content block of the summarization prompt is adapter.requests[-1].messages[1].content
        user_block = adapter.requests[-1].messages[1].text
        assert "PINNED-SHOULD-NOT-LEAK" not in user_block

    @pytest.mark.asyncio
    async def test_pinned_messages_preserve_relative_order(self):
        """Multiple pinned messages keep their original relative order in the
        reconstructed history.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
        msgs = [
            _norm("opening"),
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
            await mem.commit(m)

        out = await mem.read()

        pinned_contents = [m.text for m in out if m.importance == "pinned"]
        assert pinned_contents == ["P-FIRST", "P-SECOND"]

    @pytest.mark.asyncio
    async def test_pinned_message_keeps_importance_field_in_returned_history(self):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
        msgs = [
            _norm("opening"),
            _norm("U1"),
            Message.user("ANSWER", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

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
        mem = summarizing_log(
            fake_llm,
            max_history_length=4,
            messages_to_keep_at_end=2,
            events=bus,
        )
        # Layout: [first] + 4 pinned middle + 2 last_n. Total 7 > max_history_length=4.
        msgs = [
            Message.user("first"),
            Message.user("P1", importance="pinned"),
            Message.user("P2", importance="pinned"),
            Message.user("P3", importance="pinned"),
            Message.user("P4", importance="pinned"),
            Message.user("last1"),
            Message.assistant("last2"),
        ]
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

        # Verbatim history returned: no compression occurred
        assert out == msgs
        assert mem.view == msgs
        # No LLM call was made
        assert len(adapter.requests) == 0
        # No summarization event fired (no summarization occurred)
        assert events == []

    @pytest.mark.asyncio
    async def test_all_middle_pinned_still_drops_orphan_observation(self):
        """Regression: the all-pinned-middle branch must still sanitize.

        Every other return path of a compaction passes through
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
        mem = summarizing_log(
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
            Message.user("first"),
            Message.user("P1", importance="pinned"),
            Message.user("P2", importance="pinned"),
            Message.user("P3", importance="pinned"),
            orphan,
            Message.assistant("last2"),
        ]
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

        # The orphan is dropped from the returned read-side view.
        assert orphan not in out
        assert out == [m for m in msgs if m is not orphan]
        # The log keeps the orphan's record; the view leaves it out.
        assert mem.view == out
        assert any(
            isinstance(record, Commit)
            and record.kind == "observation"
            and isinstance(record.content, Observation)
            and record.content.tool_output == orphan.text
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
        mem = summarizing_log(fake_llm, max_history_length=4, messages_to_keep_at_end=0)
        msgs = [
            Message.user("FIRST"),
            Message.user("m1"),
            Message.assistant("m2"),
            Message.user("m3"),
            Message.assistant("m4"),
            Message.user("m5"),
        ]
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

        # Reconstruction is [user, assistant] summary + the request (m5)
        # when keep_at_end=0; the opening message is summarized.
        assert len(out) == 3
        assert sum(1 for m in out if m.text == "FIRST") == 0
        assert out[0].role == "user"
        assert out[1].role == "assistant"
        assert "Summary of all middle." in out[1].text
        assert out[2] is msgs[-1]
        assert sum(1 for m in out if m.text == "m5") == 1


class TestSummarizingCompactorBusEvents:
    """C2, C4: a MemorySummarizedEvent is emitted on the event bus exactly
    once per summarization with a correctly populated payload. No event is
    emitted when history is short.
    """

    @pytest.mark.asyncio
    async def test_the_event_fires_once_with_the_compaction(self):
        fake_llm = ChatModel(FakeAdapter("Summary content."))
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summarizing_log(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = [
            _norm("opening"),
            _norm("U1"),
            Message.user("A1-PINNED", importance="pinned"),
            _norm("U2"),
            _norm("A2", role="assistant"),
            _norm("U3"),
            _norm("A3", role="assistant"),
            _norm("U4"),
            _norm("A4", role="assistant"),
        ]
        for m in msgs:
            await mem.commit(m)

        await mem.read()

        assert len(events) == 1
        event = events[0]
        assert isinstance(event, MemorySummarizedEvent)
        # dropped excludes the pinned message
        dropped_contents = [m.text for m in event.dropped]
        assert "A1-PINNED" not in dropped_contents
        # the messages the view reads include the pinned message
        kept_contents = [m.text for m in event.messages]
        assert "A1-PINNED" in kept_contents
        # summary is a Message with the LLM's response wrapped (assistant role)
        assert _summary_of(event).role == "assistant"
        assert "Summary content." in _summary_of(event).text
        assert event.cause == "compaction"

    @pytest.mark.asyncio
    async def test_c4_callback_does_not_fire_when_history_under_limit(self):
        adapter = FakeAdapter(_SUMMARY)
        fake_llm = ChatModel(adapter)
        events = []
        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, events.append)
        mem = summarizing_log(
            fake_llm,
            max_history_length=10,
            messages_to_keep_at_end=4,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=3)  # 7 total < 10
        for m in msgs:
            await mem.commit(m)

        await mem.read()

        assert events == []
        assert len(adapter.requests) == 0

    @pytest.mark.asyncio
    async def test_callback_exception_does_not_break_the_read(self, caplog):
        """A bad subscriber must not take down the agent. The framework logs
        at WARNING (with exc_info) and continues.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))

        def bad_subscriber(event):
            raise RuntimeError("subscriber explosion")

        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, bad_subscriber)
        mem = summarizing_log(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)
        for m in msgs:
            await mem.commit(m)

        # Must not raise
        with caplog.at_level(logging.WARNING):
            out = await mem.read()

        assert isinstance(mem.compactor, SummarizingCompactor)
        assert len(out) == 2 + mem.compactor.messages_to_keep_at_end
        # Some log record should reference the subscriber failure with exc_info
        relevant = [r for r in caplog.records if "subscriber" in r.getMessage().lower()]
        assert relevant, "subscriber failure was not logged"
        assert any(r.exc_info is not None for r in relevant), (
            "traceback was not captured"
        )

    @pytest.mark.asyncio
    async def test_subscriber_mutation_does_not_corrupt_history(self):
        """A subscriber cannot change a Message the event holds:
        every field write and every metadata write is refused, so what the
        log holds is untouched on the success path.
        """
        fake_llm = ChatModel(FakeAdapter("Concise summary."))

        captured = {}
        refused = []

        def hostile_subscriber(event):
            captured["kept_len"] = len(event.messages)
            refused.extend(_attempt_tampering(event.messages))

        bus = AgentEventBus()
        bus.subscribe(MemorySummarizedEvent, hostile_subscriber)
        mem = summarizing_log(
            fake_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)
        for m in msgs:
            await mem.commit(m)

        await mem.read()

        assert captured["kept_len"] > 0, "test sanity: subscriber must have run"
        assert refused and all(refused), "a tampering write was accepted"
        assert all(m.text != "TAMPERED" for m in mem.view)
        assert all("tampered" not in m.metadata for m in mem.view)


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


class TestSummarizingCompactorEightyPercentWarning:
    """Framework logs a warning when pinned messages exceed 80% of
    max_history_length. Latch is edge-triggered (fires on transition from
    below to at-or-above the threshold), not level-triggered.
    """

    @pytest.mark.asyncio
    async def test_warning_fires_when_pinned_count_crosses_80pct(self, caplog):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        # 80% of 10 is 8 -> threshold crosses on the 8th pinned message
        mem = summarizing_log(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            for i in range(7):
                await mem.commit(_pin(f"P{i}"))
            await mem.read()
            # Up to 7 pinned, no warning yet (under 80% of 10 = 8.0)
            assert not any("pinned" in r.getMessage().lower() for r in caplog.records)
            # 8th pinned crosses the threshold
            await mem.commit(_pin("P7"))
            await mem.read()

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        # Edge-trigger contract: exactly one warning fires at the crossing,
        # not multiple, even though the view was read twice.
        assert len(pin_warnings) == 1

    @pytest.mark.asyncio
    async def test_warning_does_not_fire_when_pinned_count_stays_below_threshold(
        self, caplog
    ):
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summarizing_log(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            for i in range(5):
                await mem.commit(_pin(f"P{i}"))
            for i in range(5):
                await mem.commit(_norm(f"N{i}"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        assert pin_warnings == []

    @pytest.mark.asyncio
    async def test_warning_is_edge_triggered_not_level_triggered(self, caplog):
        """Latch on the edge transition: cross from <80% to >=80% fires once.
        Subsequent adds while still over the threshold do NOT re-fire.
        """
        fake_llm = ChatModel(FakeAdapter(_SUMMARY))
        mem = summarizing_log(
            fake_llm, max_history_length=10, messages_to_keep_at_end=4
        )
        with caplog.at_level(logging.WARNING):
            # First 7 keep us below 80%
            for i in range(7):
                await mem.commit(_pin(f"P{i}"))
            await mem.read()
            # 8th crosses the edge -> 1 warning
            await mem.commit(_pin("P7"))
            await mem.read()
            # 9th and 10th also above the edge but should not re-fire
            await mem.commit(_pin("P8"))
            await mem.read()
            await mem.commit(_pin("P9"))
            await mem.read()

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        pin_warnings = [w for w in warnings if "pinned" in w.getMessage().lower()]
        # Exactly one edge-triggered warning across the lifetime
        assert len(pin_warnings) == 1

    @pytest.mark.asyncio
    async def test_the_warning_fires_again_after_the_log_is_reset_under_it(
        self, caplog
    ):
        """A reset of the log under the compactor counts again; the count follows the view."""
        mem = summarizing_log(
            ChatModel(FakeAdapter(_SUMMARY)),
            max_history_length=10,
            messages_to_keep_at_end=4,
        )
        with caplog.at_level(logging.WARNING):
            for i in range(8):
                await mem.commit(_pin(f"P{i}"))
            await mem.read()
            await mem.session_log.reset()
            await mem.read()
            for i in range(8):
                await mem.commit(_pin(f"Q{i}"))
            await mem.read()

        pin_warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "pinned" in r.getMessage().lower()
        ]
        assert len(pin_warnings) == 2


class TestSummarizingCompactorRecovery:
    """When the summarization LLM fails with AdapterError, the read
    returns the verbatim history (no compression that round) and emits the
    event with a placeholder summary message and reason='adapter_failure_fallback'.
    """

    @pytest.mark.asyncio
    async def test_an_adapter_error_keeps_the_view_and_publishes_the_failure(self):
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
        bus.subscribe(CompactionFailedEvent, events.append)
        mem = summarizing_log(
            raising_llm,
            max_history_length=6,
            messages_to_keep_at_end=2,
            events=bus,
        )
        msgs = _mk_msgs(n_user_assistant_pairs=4)  # 9 total > 6
        for m in msgs:
            await mem.commit(m)

        out = await mem.read()

        # Verbatim history returned (no compression that round)
        assert out == msgs
        assert mem.view == msgs
        # Nothing is recorded and the failure is published
        assert len(events) == 1
        event = events[0]
        assert isinstance(event, CompactionFailedEvent)
        assert (event.compactor_id, event.error_type) == ("summarizing", "AdapterError")
        assert "simulated provider failure" in event.reason


@pytest.mark.asyncio
async def test_tail_slice_never_splits_batch_turn_from_its_observations():
    """A multi-action turn commits assistant + N observations. If the verbatim
    tail sliced between them, the assistant head would be summarized away and
    sanitation would drop the whole surviving run - the planner would silently
    lose every recent tool result. The tail must extend back to the run's head."""
    mem = summarizing_log(
        ChatModel(FakeAdapter(_SUMMARY)),
        max_history_length=8,
        messages_to_keep_at_end=4,
    )
    for m in _mk_msgs(2):
        await mem.commit(m)
    await mem.commit(Message.assistant("batch turn"))
    for i in range(4):
        await mem.commit(
            Message.user(f"Observation: o{i + 1}", provenance=Provenance.OBSERVATION)
        )
    # 10 messages > 8 triggers summarization; a naive tail of 4 would be
    # exactly the four observations, beheading the batch turn.

    history = await mem.read()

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
    mem = summarizing_log(llm, max_history_length=10, messages_to_keep_at_end=4)
    await mem.commit(Message.user("task"))
    await mem.commit(Message.user("old summary"))
    await mem.commit(Message.assistant("batch turn"))
    for i in range(8):
        await mem.commit(
            Message.user(f"Observation: o{i + 1}", provenance=Provenance.OBSERVATION)
        )
    # 11 messages > 10; the tail walk-back reaches back to the assistant head,
    # leaving middle = [old summary] only - compression cannot shrink this.

    first_read = await mem.read()
    second_read = await mem.read()

    assert len(adapter.requests) == 0, "no-compression reads must not invoke the LLM"
    assert [m.text for m in first_read] == [m.text for m in second_read]
    contents = [m.text for m in first_read]
    assert "batch turn" in contents
    assert sum(1 for c in contents if c.startswith("Observation: ")) == 8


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
    mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
    for m in _mk_msgs(n_user_assistant_pairs=4):
        await mem.commit(m)
    await mem.read()
    system, _ = adapter.requests[-1].messages
    assert [m.role for m in adapter.requests[-1].messages] == ["system", "user"]
    assert "in plain sentences with no markup" in system.text
    assert "do not work out a new one" in system.text


@pytest.mark.asyncio
async def test_the_transcript_labels_observations_and_corrections_by_provenance():
    from fairlib.core.message import (
        Provenance,
    )

    adapter = FakeAdapter(_SUMMARY)
    fake_llm = ChatModel(adapter)
    mem = summarizing_log(fake_llm, max_history_length=6, messages_to_keep_at_end=2)
    for message in (
        Message.user("What is 2 + 3?"),
        Message.user(
            "Your previous response could not be used:\nReply with the JSON object.",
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
        await mem.commit(message)
    await mem.read()
    transcript = adapter.requests[-1].messages[1].text
    assert "observation: Observation: 5" in transcript
    assert "correction: Your previous response could not be used:" in transcript
    assert "user: What is 2 + 3?" in transcript
    assert "system:" not in transcript


@pytest.mark.asyncio
async def test_a_cut_directly_after_an_observation_keeps_alternation():
    """A user-role observation right before the kept tail is a user turn for placement."""
    mem = summarizing_log(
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
        await mem.commit(message)
    out = await mem.read()
    roles = [m.role for m in out]
    assert all(not (a == b == "assistant") for a, b in zip(roles, roles[1:])), roles
    assert out[-1].text == "A2"


@pytest.mark.asyncio
async def test_a_cut_directly_before_an_observation_keeps_the_run_whole():
    """The tail never starts on an observation cut from its assistant call."""
    mem = summarizing_log(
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
        await mem.commit(message)
    out = await mem.read()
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
    mem = summarizing_log(
        llm,
        max_history_length=6,
        messages_to_keep_at_end=2,
        generation_options={"max_tokens": 300, "temperature": 0},
    )
    for m in _mk_msgs(n_user_assistant_pairs=4):
        await mem.commit(m)
    await mem.read()
    assert dict(adapter.requests[-1].options) == {"max_tokens": 300, "temperature": 0}


def test_the_summarizer_refuses_an_option_outside_the_vocabulary():
    with pytest.raises(ConfigurationError, match="provider-neutral"):
        SummarizingCompactor(
            ChatModel(FakeAdapter(_SUMMARY)), generation_options={"extra_body": {}}
        )


@pytest.mark.asyncio
async def test_a_run_s_options_reach_the_summarizer_and_its_own_win_per_name():
    from fairlib.core.generation_options import generation_options_scope

    adapter = FakeAdapter(_SUMMARY)
    mem = summarizing_log(
        ChatModel(adapter),
        max_history_length=6,
        messages_to_keep_at_end=2,
        generation_options={"max_tokens": 300},
    )
    for m in _mk_msgs(n_user_assistant_pairs=4):
        await mem.commit(m)
    with generation_options_scope({"max_tokens": 50, "seed": 9}):
        await mem.read()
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
    bus.subscribe(CompactionFailedEvent, events.append)
    mem = summarizing_log(
        llm, max_history_length=6, messages_to_keep_at_end=2, events=bus
    )
    for m in msgs:
        await mem.commit(m)
    out = await mem.read()
    return mem, out, events


@pytest.mark.asyncio
async def test_a_summary_cut_off_by_its_output_budget_keeps_the_history_verbatim():
    msgs = _turn_with_steps()
    mem, out, events = await _compact(
        ChatModel(FakeAdapter(_cut("The earlier turns wer"))), msgs
    )
    assert mem.view == msgs
    assert out == msgs
    assert [(type(e), e.error_type) for e in events] == [
        (CompactionFailedEvent, "DegradedResponse")
    ]


@pytest.mark.asyncio
async def test_a_blank_summary_keeps_the_history_verbatim():
    msgs = _turn_with_steps()
    mem, out, events = await _compact(ChatModel(FakeAdapter(_whole("  \n "))), msgs)
    assert mem.view == msgs
    assert out == msgs
    assert [(type(e), e.error_type) for e in events] == [
        (CompactionFailedEvent, "DegradedResponse")
    ]


@pytest.mark.asyncio
async def test_a_cut_steps_summary_keeps_both_sides_verbatim():
    msgs = _turn_with_steps()
    adapter = FakeAdapter([_whole("Earlier turns."), _cut("The steps so f")])
    llm = ChatModel(adapter)
    mem, out, events = await _compact(llm, msgs)
    # Both summaries are asked for before the history changes, and one bad
    # summary of the two keeps both sides verbatim.
    assert len(adapter.requests) == 2
    assert mem.view == msgs
    assert [(type(e), e.error_type) for e in events] == [
        (CompactionFailedEvent, "DegradedResponse")
    ]


@pytest.mark.asyncio
async def test_a_summary_without_usage_is_judged_by_its_content():
    msgs = _turn_with_steps()
    reply = Message.assistant("A whole summary.")
    mem, out, events = await _compact(ChatModel(FakeAdapter(reply)), msgs)
    assert len(mem.view) < len(msgs)
    assert events
    assert all(
        isinstance(e, MemorySummarizedEvent) and e.cause == "compaction" for e in events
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
    failed = []
    bus.subscribe(CapabilityDeniedEvent, denials.append)
    bus.subscribe(MemorySummarizedEvent, summarized.append)
    bus.subscribe(CompactionFailedEvent, failed.append)
    llm.bind_event_bus(bus)
    mem = summarizing_log(
        llm, max_history_length=6, messages_to_keep_at_end=2, events=bus
    )
    for message in _mk_msgs(n_user_assistant_pairs=4):
        await mem.commit(message)
    with security_manager_scope(
        SecurityManager(LocalWorkspace(), capability_bag=CapabilityBag())
    ):
        await mem.read()

    assert [(d.grant_kind, d.resource) for d in denials] == [
        ("model", "summarizer-model")
    ]
    assert summarized == []
    assert [e.error_type for e in failed] == ["CapabilityDeniedError"]
    assert len(adapter.requests) == 0


class TestPriorSummaryIsProvenance:
    @pytest.mark.parametrize(
        ("preceding_role", "following_role"),
        [(None, None), ("assistant", None), ("user", None), ("user", "assistant")],
    )
    def test_every_turn_of_a_real_exchange_is_a_prior_summary(
        self, preceding_role, following_role
    ) -> None:
        compactor = SummarizingCompactor(ChatModel(FakeAdapter(_SUMMARY)))
        exchange, _ = compactor._exchange("body", preceding_role, following_role)
        assert all(turn.provenance is Provenance.SUMMARY for turn in exchange)

    @pytest.mark.asyncio
    async def test_a_middle_of_typed_prompts_is_summarized_rather_than_stalled(
        self,
    ) -> None:
        adapter = FakeAdapter(_SUMMARY)
        llm = ChatModel(adapter)
        mem = summarizing_log(
            llm, max_history_length=50, messages_to_keep_at_end=2, max_context_tokens=30
        )
        for _ in range(3):
            await mem.commit(Message.user(comp_mod._SUMMARY_USER_PROMPT))
        await mem.commit(Message.assistant("a" * 400))
        await mem.commit(Message.user("the request"))
        await mem.read()
        assert len(adapter.requests) == 1
