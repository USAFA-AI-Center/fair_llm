"""
Typed event payloads emitted by fairlib memory and (in P1.3) agent surfaces.

Events are frozen dataclasses. Subscribers receive a value type they cannot
mutate, so a misbehaving subscriber cannot affect what other subscribers see
or what the framework does on subsequent calls.

The first event type defined here is MemorySummarizedEvent, the canonical
observability hook for SummarizingMemory. P1.3's event bus on SimpleAgent will
route this same payload through a generic subscription API. For P1.1 it is
consumed through SummarizingMemory's on_summarize callback hook.

See ADR-0001 (docs/adr/0001-message-pinning-and-summarization-events.md).
"""

from dataclasses import dataclass
from typing import Literal

from fairlib.core.message import Message

__all__ = ["MemorySummarizedEvent"]


@dataclass(frozen=True)
class MemorySummarizedEvent:
    """
    Payload describing a single summarization pass on a memory implementation.

    Fired exactly once per summarization. dropped contains the messages that
    were compressed into the summary and removed from the verbatim history.
    kept contains the messages preserved verbatim across the boundary, which
    includes pinned messages (importance="pinned") and the recent-window
    anchor messages a concrete memory implementation chooses to keep.
    summary is the LLM-generated summary message that takes the dropped
    messages' place in the returned history. reason names the trigger; the
    default covers the normal case and the Phase D recovery path uses
    "adapter_failure_fallback".
    """

    dropped: tuple[Message, ...]
    kept: tuple[Message, ...]
    summary: Message
    reason: Literal[
        "max_history_length_exceeded",
        "adapter_failure_fallback",
    ] = "max_history_length_exceeded"
