# <REVIEWED_APPROVED>
# fairlib/modules/memory/long_term.py
"""Long-term memory over a vector store, and the context provider that recalls from any long-term memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.long_term_memory import AbstractLongTermMemory
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import checked, limit
from fairlib.core.message import Message
from fairlib.core.types import Document
from fairlib.modules.memory._compaction_text import clean_untrusted_body

if TYPE_CHECKING:
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.session_log import TranscriptView


def recalled_text(messages: Sequence[Message]) -> str:
    """A header telling the model what the facts are and which wins, then each text on one line, bounded and cleaned as untrusted."""
    cap = limit("limits", "observation", "max_result_chars")
    lines = [clean_untrusted_body(" ".join(m.text.split()), cap) for m in messages]
    header = (
        "Facts kept from earlier (they may be out of date; "
        "if this conversation says otherwise, it wins):"
    )
    return "\n- ".join([header, *lines])


class VectorLongTermMemory(AbstractLongTermMemory):
    """A long-term memory kept as documents in a vector store.

    Each remembered message is one document, its text the content and its
    metadata the document's, so the store embeds and ranks: recall is its
    similarity search and forget its delete. One store, or one collection,
    holds one person's or one tenant's memory, since forget's filter is the
    only scope there is; emptying the memory is the store's aclear.
    """

    def __init__(self, store: AbstractVectorStore) -> None:
        self._store = checked(store, AbstractVectorStore, "VectorLongTermMemory")

    async def remember(self, message: Message) -> None:
        if not message.text:
            raise ConfigurationError(
                "VectorLongTermMemory keeps a message's text; this one holds none."
            )
        document = Document(message.text, dict(message.metadata))
        await self._store.aadd_documents([document])

    async def recall(self, query: str, top_k: int = 5) -> Sequence[Message]:
        hits = await self._store.asimilarity_search(query, k=top_k)
        return [Message.user(hit.page_content, metadata=hit.metadata) for hit in hits]

    async def forget(self, metadata_filter: Mapping[str, Any]) -> int:
        return await self._store.adelete(metadata_filter)


class RecallContextProvider(ContextProvider):
    """Adds what a long-term memory recalls for the turn's request to each model request.

    It recalls by the request's text and answers one user message: a line
    saying what follows are facts kept from earlier, which may
    be out of date and give way to this conversation, then one line per
    recalled text, bounded to limits.observation.max_result_chars and cleaned
    as untrusted text. With no request or nothing recalled it adds nothing.
    The agent counts the message untrusted, so a run that recalls anything is
    tainted from its first step, and an authorizer that refuses mutating calls
    in a tainted run refuses RememberTool there. Every model request recalls
    once, so a memory that embeds its query embeds once per request.

    Args:
        memory: The memory to recall from.
        top_k: The most messages one request recalls.
        id: The provider's name on its events and its errors.
    """

    def __init__(
        self, memory: AbstractLongTermMemory, *, top_k: int = 3, id: str = "recall"
    ) -> None:
        owner = "RecallContextProvider"
        self._memory = checked(memory, AbstractLongTermMemory, owner)
        self._top_k = checked(top_k, int, f"{owner}'s top_k")
        self._id = checked(id, str, f"{owner}'s id")

    @property
    def id(self) -> str:
        return self._id

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        if request is None or not request.text:
            return ()
        recalled = await self._memory.recall(request.text, self._top_k)
        return (Message.user(recalled_text(recalled)),) if recalled else ()

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        self._memory.bind_event_bus(events)
