# fairlib.modules.memory/summarization.py
"""
Memory implementation that compresses long conversations via LLM summarization
to manage the context window. Honors the Message.importance="pinned" signal where
pinned messages survive summarization verbatim and are reinserted into the returned
history at their original relative positions.

Consumers observe summarization by subscribing MemorySummarizedEvent on an
event bus passed via the events kwarg. Subscriber exceptions are caught and
logged by the bus so a misbehaving consumer cannot break the agent loop.

The framework emits a one-time edge-triggered warning when the pinned message
count reaches 80 percent of max_history_length. Caller still owns the
context-budget responsibility; the framework does not silently drop pinned
messages even when over-pinning would defeat compression.
"""
import logging
from dataclasses import replace
from typing import List, Optional

from fairlib.core.errors import AdapterError, ConfigurationError
from fairlib.core.events import MemorySummarizedEvent, SummarizationReason
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.message import Message, OBSERVATION_MARKER_KEY, OBSERVATION_PREFIX

_logger = logging.getLogger(__name__)

_PINNING_WARNING_FRACTION = 0.8

# The framework observation marker, shared from core.message so the planners
# that write it (format_observation_for_memory) and the sanitation that keys
# on it can never drift. The trailing space is part of the marker: a system
# message such as "Observation:nospace" is not a framework observation.
_OBSERVATION_PREFIX = OBSERVATION_PREFIX


def _is_observation(msg: Message) -> bool:
    """Whether msg is a tool observation, whatever shape it was stored in.

    Structural recognition first: every observation built by
    format_observation_for_memory carries the OBSERVATION_MARKER_KEY metadata
    entry, whatever role it uses (role="system" text shapes and role="tool"
    keyed shapes alike). The legacy role=system + "Observation: " prefix
    check stays as the key for histories stored before the marker existed.
    """
    if msg.metadata.get(OBSERVATION_MARKER_KEY):
        return True
    return msg.role == "system" and msg.content.startswith(_OBSERVATION_PREFIX)


def _sanitize_history(messages: List[Message]) -> List[Message]:
    """Return a sanitized copy of messages with orphaned observations dropped.

    An 'Observation:' system message is orphaned when it is not part of a
    contiguous run of observations immediately following an assistant
    message (the planner's tool-call turn). A multi-action turn commits one
    assistant message followed by N observations in call order, so every
    observation in that run is paired, not orphaned. Orphans are removed;
    the rest of the sequence is preserved in order, unchanged.
    """
    cleaned: List[Message] = []
    prev_kept_observation = False
    for msg in messages:
        if _is_observation(msg):
            follows_assistant = bool(cleaned) and cleaned[-1].role == "assistant"
            if not (follows_assistant or prev_kept_observation):
                # Orphaned observation - no preceding assistant tool-call
                # message and not a continuation of a kept observation run.
                # Dropping it prevents the next planner from parsing a
                # malformed history shape.
                continue
            prev_kept_observation = True
        else:
            prev_kept_observation = False
        cleaned.append(msg)
    return cleaned


class SummarizingMemory(AbstractMemory):
    """
    A memory class that automatically summarizes the conversation history
    when it exceeds a specified length.

    This strategy helps manage the token count sent to the LLM, enabling longer
    conversations while saving on costs and preventing context window overflow.
    It works by keeping the first message, the most recent messages, and a
    generated summary of the messages in between. Messages with
    importance="pinned" survive summarization verbatim.
    """

    def __init__(
        self,
        llm: AbstractChatModel,
        max_history_length: int = 10,
        messages_to_keep_at_end: int = 4,
        *,
        events: Optional[AbstractEventBus] = None,
    ):
        """
        Initializes the SummarizingMemory.

        Args:
            llm: An initialized chat model to be used for generating summaries.
            max_history_length: The number of messages to hold before summarization
                                is triggered.
            messages_to_keep_at_end: The number of recent messages to preserve
                                     verbatim, ensuring recent context is not lost.
            events: Optional event bus. When provided, every
                MemorySummarizedEvent is emitted on the bus so multi-
                subscriber consumers can observe summarization through the
                same surface they observe SimpleAgent events. Callers wiring
                a shared bus should pass the same AbstractEventBus instance
                here and to SimpleAgent so memory and agent events surface on
                one stream.
        """
        # The LLM is a dependency, as it's required to perform the summarization.
        self.llm = llm
        self.history: List[Message] = []
        self.max_history_length = max_history_length
        self.messages_to_keep_at_end = messages_to_keep_at_end
        self.events = events

        # Edge-triggered latch for the 80 percent pinning warning. Tracks
        # whether the warning has already been emitted for the current
        # over-threshold streak. Resets when the pinned count drops back below.
        self._pinning_warning_active: bool = False

        # Ensure the number of messages to keep is less than the max history.
        if self.messages_to_keep_at_end >= self.max_history_length:
            raise ConfigurationError("messages_to_keep_at_end must be less than max_history_length")

    def add_message(self, message: Message) -> None:
        """Adds a message to the conversation history."""
        self.history.append(message)
        self._check_pinning_threshold()

    def _check_pinning_threshold(self) -> None:
        """Edge-triggered check for the 80 percent pinning warning.

        Fires once when pinned count crosses from below to at-or-above the
        threshold. Resets when count drops back below so a subsequent crossing
        emits again.
        """
        pinned_count = sum(1 for m in self.history if m.importance == "pinned")
        threshold = _PINNING_WARNING_FRACTION * self.max_history_length
        is_over = pinned_count >= threshold
        if is_over and not self._pinning_warning_active:
            _logger.warning(
                "Pinned message count (%d) reached 80%% of max_history_length (%d). ",
                pinned_count,
                self.max_history_length,
            )
            self._pinning_warning_active = True
        elif not is_over and self._pinning_warning_active:
            self._pinning_warning_active = False

    def _verbatim_tail_start(self) -> int:
        """The index where the verbatim keep-at-end tail begins.

        Never lets the tail begin inside a turn: if the naive slice would
        start on an observation message, the assistant message that owns it
        (and, for a multi-action turn, the run's earlier observations) would
        be cut away, and sanitation would then drop the whole surviving run -
        silently losing the most recent tool results. The boundary walks back
        to the observations' assistant head instead. Index 0 stays reserved
        for the [first] message. Only meaningful when
        messages_to_keep_at_end > 0.
        """
        start = len(self.history) - self.messages_to_keep_at_end
        while start > 1 and _is_observation(self.history[start]):
            start -= 1
        return start

    def get_history(self) -> List[Message]:
        """
        Retrieves the conversation history.

        If the history is too long, this method returns a placeholder layout
        without actually performing summarization. The async aget_history is
        the supported summarization surface and is the only path that honors
        Message.importance="pinned". Sync callers are warned and should migrate
        to the async path.

        Return value is passed through _sanitize_history so orphaned
        observation messages are dropped before the caller sees them. The
        underlying self.history is not mutated.
        """
        # This is a simplified, blocking version. The async version is preferred.
        # A real-world sync implementation might use asyncio.run(self.aget_history()).
        if len(self.history) <= self.max_history_length:
            return _sanitize_history(self.history)
        # The async version contains the full, correct logic. The sync
        # path returns a fixed placeholder layout and does not honor
        # pinning; consumers needing pinning support must call aget_history.
        _logger.warning(
            "get_history() called on SummarizingMemory with an over-limit history; "
            "sync mode is not fully implemented and pinning is not honored. Use aget_history()."
        )
        n = self.messages_to_keep_at_end
        # Same turn-boundary rule as the async path: the tail must not start
        # inside an assistant + observation-run turn, or sanitation drops the
        # run from the placeholder layout.
        tail = self.history[self._verbatim_tail_start():] if n > 0 else []
        placeholder_layout = (
            self.history[:1] + [Message(role="system", content="...summary...")] + tail
        )
        return _sanitize_history(placeholder_layout)

    async def aget_history(self) -> List[Message]:
        """
        Asynchronously retrieves the conversation history, summarizing it if
        necessary.

        Honors Message.importance="pinned": pinned messages are excluded from
        the summarization input and reinserted into the returned history at
        their original relative positions. If an event bus is wired, emits
        exactly one MemorySummarizedEvent per summarization.

        On AdapterError from the summarization LLM, returns the verbatim
        history (no compression that round) and fires the event with a
        placeholder summary message and reason="adapter_failure_fallback".

        Every return value is passed through _sanitize_history so orphaned
        observation messages are removed before the caller (typically the
        agent's next planner step) sees the history. self.history itself
        is left unsanitized; the sanitation is the read-side view.
        """
        if len(self.history) <= self.max_history_length:
            return _sanitize_history(self.history)

        # Layout: [first] + middle + [last_n]. The summarization slice is the
        # subset of middle whose messages are NOT pinned. Pinned messages in
        # middle are excluded from the summary input and reinserted in order
        # between [first] and [summary].
        # Note: self.history[-0:] returns the full list, not an empty slice,
        # so messages_to_keep_at_end == 0 must be handled explicitly.
        first = self.history[0]
        n = self.messages_to_keep_at_end
        if n > 0:
            # The tail must not begin inside an assistant + observation-run
            # turn (see _verbatim_tail_start); the walk-back keeps the run
            # with its head at the cost of a longer-than-n tail.
            start = self._verbatim_tail_start()
            last_n = self.history[start:]
            middle = self.history[1:start]
        else:
            last_n = []
            middle = self.history[1:]

        pinned_middle = [m for m in middle if m.importance == "pinned"]
        summarizable = [m for m in middle if m.importance != "pinned"]

        # Convergence guard: compression must strictly shrink the history.
        # When the walk-back leaves the tail covering nearly everything (one
        # turn wider than the keep-at-end window), the summarizable slice can
        # collapse to just the previous summary message - invoking the LLM
        # then replaces that summary with a summary-of-itself on every read:
        # a wasted call and an emitted event per agent step, compounding
        # information loss, with the history never dropping under the limit.
        # Keep the over-long tail verbatim instead and skip compression until
        # new turns push the run out of the tail.
        prospective_len = 1 + len(pinned_middle) + 1 + len(last_n)
        if prospective_len >= len(self.history):
            return _sanitize_history(self.history)

        if not summarizable:
            # All messages in the summarizable slice are pinned. No
            # summarization occurs (and no event fires), but the return
            # still goes through _sanitize_history like every other path
            # out of this method - an orphaned observation in a fully
            # pinned history must not reach the planner just because no
            # compression happened this round.
            return _sanitize_history(self.history)

        # Format the summarizable slice for the LLM.
        summarization_content = "\n".join(
            f"{m.role}: {m.content}" for m in summarizable
        )
        summarization_prompt = [
            Message(
                role="system",
                content="You are a conversation summarizer. Please provide a concise summary of the following exchange.",
            ),
            Message(role="user", content=summarization_content),
        ]

        try:
            summary_message = await self.llm.ainvoke(summarization_prompt)
        except AdapterError as exc:
            # Phase D recovery: do not compress this round. Return the verbatim
            # history. Fire the event with a typed placeholder so consumers can
            # observe the failed compression without inferring it.
            _logger.warning(
                "Summarization LLM failed (provider=%s): %s. Returning verbatim history.",
                getattr(exc, "provider", "unknown"),
                exc,
            )
            placeholder = Message(
                role="system",
                content="<summarization unavailable: adapter failure>",
            )
            # On the failure path, no compression occurred; the entire verbatim
            # history is preserved. event.kept therefore contains every message,
            # which differs in shape from the success path's
            # (first, *pinned_middle, *last_n). Subscribers iterating event.kept
            # to find anchors must tolerate both shapes.
            # Shallow-copy each kept Message so a subscriber that mutates
            # event.kept[i].content (or any other field) cannot bleed back
            # into self.history. Message is a mutable dataclass; the frozen
            # event payload cannot protect the inner Message's fields.
            self._emit_summarized_event(
                dropped=(),
                kept=tuple(replace(m) for m in self.history),
                summary=placeholder,
                reason=SummarizationReason.ADAPTER_FAILURE_FALLBACK,
            )
            return _sanitize_history(self.history)

        # Wrap the summary content with the existing format markers.
        summary_message.content = (
            "--- Start of Summarized Conversation ---\n"
            f"{summary_message.content}\n"
            "--- End of Summarized Conversation ---"
        )
        # Treat the summary as a system message in the reconstructed history.
        summary_message.role = "system"

        # Reconstruct: [first] + pinned-in-original-order + [summary] + last_n
        new_history = [first] + pinned_middle + [summary_message] + last_n
        self.history = new_history

        # Pass shallow copies of every kept Message and the summary into the
        # event so subscriber field mutation cannot bleed back into
        # self.history. Message is a mutable dataclass; the frozen event
        # payload cannot protect the inner Message's fields. dropped is safe
        # without copying - those messages were just removed from
        # self.history and have no remaining alias.
        self._emit_summarized_event(
            dropped=tuple(summarizable),
            kept=tuple(replace(m) for m in (first, *pinned_middle, *last_n)),
            summary=replace(summary_message),
            reason=SummarizationReason.MAX_HISTORY_LENGTH_EXCEEDED,
        )

        return _sanitize_history(self.history)

    def _emit_summarized_event(
        self,
        dropped: tuple[Message, ...],
        kept: tuple[Message, ...],
        summary: Message,
        reason: SummarizationReason,
    ) -> None:
        """Construct and emit the summarization event on the bus.

        No-op when no bus is wired. The bus handles subscriber-exception
        isolation itself, so a misbehaving consumer cannot break the agent loop.
        """
        if self.events is None:
            return
        event = MemorySummarizedEvent(
            dropped=dropped,
            kept=kept,
            summary=summary,
            reason=reason,
        )
        self.events.emit(event)

    def clear(self) -> None:
        """Clears the conversation history."""
        self.history = []
        self._pinning_warning_active = False
