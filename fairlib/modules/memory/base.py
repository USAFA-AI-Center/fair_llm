# memory/base.py

from typing import Any, Dict, List, Optional, Union

from fairlib.core.interfaces.memory import AbstractMemory, AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.core.types import Document

logger = get_logger(__name__)


class WorkingMemory(AbstractMemory):
    """
    Manages the short-term, in-context memory for an agent's reasoning loop.
    This is essentially the conversation history.
    """

    def __init__(self, max_size: int = 20):
        self.history: List[Message] = []
        self.max_size = max_size

    def add_message(self, message: Message):
        """Adds a message to the history and trims if it exceeds max_size.

        Messages with importance="pinned" are kept preferentially so a pin
        cannot be silently dropped by the simple overflow trim.
        """
        self.history.append(message)
        if len(self.history) <= self.max_size:
            return
        system = self.history[:1]
        rest = self.history[1:]
        pinned = [m for m in rest if getattr(m, "importance", "normal") == "pinned"]
        unpinned = [m for m in rest if getattr(m, "importance", "normal") != "pinned"]
        # Keep system + as many pins as fit, then the newest unpinned tail.
        # budget==0 must keep nothing from rest: pinned[-0:] is the full list.
        budget = max(0, self.max_size - len(system))
        if budget == 0:
            kept = []
        elif len(pinned) >= budget:
            kept = pinned[-budget:]
        else:
            keep_unpinned = budget - len(pinned)
            kept = pinned + unpinned[-keep_unpinned:]
        self.history = system + kept

    def get_history(self) -> List[Message]:
        """Returns the current conversation history."""
        return self.history

    def clear(self):
        """Clears the memory."""
        self.history = []


class LongTermMemory(AbstractMemory):
    """
    Manages the long-term, retrievable memory for an agent using a vector store.
    Used for Retrieval-Augmented Generation (RAG).
    """

    def __init__(self, vector_store: AbstractVectorStore):
        self.vector_store = vector_store

    def add_document(
        self, content: Union[str, List[str]], metadata: Optional[Dict[str, Any]] = None
    ):
        """Adds a document to the long-term memory (vector store).

        Accepts plain text for convenience and wraps it into Document objects, which are the
        currency of the AbstractVectorStore contract. The vector store handles embedding and
        indexing.
        """
        if isinstance(content, str):
            content = [content]
        self.vector_store.add_documents(
            [Document(page_content=c, metadata=metadata or {}) for c in content]
        )

    def retrieve_relevant_chunks(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Retrieves the most relevant document chunks for a query, as plain text."""
        if metadata_filter is None:
            hits = self.vector_store.similarity_search(query, k=top_k)
        else:
            hits = self.vector_store.similarity_search(
                query,
                k=top_k,
                metadata_filter=metadata_filter,
            )
        return [doc.page_content for doc in hits]

    # These methods are part of the AbstractMemory interface but are less relevant
    # for a pure RAG store. They could be implemented to log queries, for example.
    def add_message(self, message: Message):
        pass

    def get_history(self) -> List[Message]:
        return []

    def clear(self):
        # Clearing a long-term memory is a destructive action, handle with care.
        logger.warning("Clearing long-term memory is not implemented by default.")
        pass
