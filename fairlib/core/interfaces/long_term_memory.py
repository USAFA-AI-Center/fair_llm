# <REVIEWED_APPROVED>
# fairlib/core/interfaces/long_term_memory.py
"""The contract of a long-term memory: messages kept across sessions and recalled by a query."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from fairlib.core.message import Message

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus


class AbstractLongTermMemory(abc.ABC):
    """Keeps messages beyond a session and recalls those nearest a query.

    A tool or a context provider calls it; no agent drives it. Every member
    that can do I/O is async, and an implementation hands blocking work off
    the event loop. Concurrent calls lose no message. Metadata follows the
    document rule of fairlib.core.metadata_filter and forget reads its filter
    vocabulary, so a message is forgotten by the keys it was remembered with.
    fairlib.conformance.LongTermMemoryCase proves all of it.
    """

    @abc.abstractmethod
    async def remember(self, message: Message) -> None:
        """Keep message's text and metadata, so a later recall can answer them.

        Read the metadata through checked_document_metadata: a value outside its
        rules raises ConfigurationError and keeps nothing, and an enum member is
        kept as its value. A message with no text raises ConfigurationError, since
        nothing could recall it. Role, importance, provenance and every block but
        text are not kept.
        """

    @abc.abstractmethod
    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        """Return at most top_k remembered messages, nearest the query first.

        Each is a user Message holding one remembered text and its metadata
        whole, so a context provider can hand it on. A query equal to a
        remembered text recalls that message first. A top_k below 1, an empty
        query or nothing remembered answers an empty sequence.
        """

    @abc.abstractmethod
    async def forget(self, metadata_filter: Mapping[str, Any]) -> int:
        """Remove every remembered message whose metadata matches, and return how many.

        Read the filter through checked_metadata_filter with required=True: None,
        an empty mapping or a filter outside the vocabulary raises
        ConfigurationError and removes nothing. A forgotten message is never
        recalled. Emptying the whole memory is its operator's call, not this one.
        """

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Route this memory's own events to events; None detaches them.

        It replaces any bus bound before and does no I/O. A model call it makes
        in a run reaches that run's bus without it, so it never binds a bus to a
        model. A memory that emits nothing keeps this default, which does nothing.
        """
