# memory/base.py

from typing import Any, Dict, List, Optional, Sequence, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractMemory, AbstractVectorStore
from fairlib.core.limits import exact_isinstance, type_name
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
        """Hold at most max_size messages.

        Raises:
            ConfigurationError: max_size is not a whole number of at least 2,
                the smallest window that holds the request of the turn in
                progress and the newest message after it.
        """
        if type(max_size) is not int:
            raise ConfigurationError(
                f"WorkingMemory max_size must be an int, got a "
                f"{type(max_size).__name__}."
            )
        if max_size < 2:
            raise ConfigurationError(
                f"WorkingMemory max_size must be at least 2, got {max_size}: "
                "the window keeps the request of the turn in progress and the "
                "newest message after it."
            )
        self.history: List[Message] = []
        self.max_size = max_size

    def add_message(self, message: Message):
        """Adds a message to the history and trims if it exceeds max_size.

        Trimming drops the oldest messages but never the request of the turn
        in progress: it stays at the head of the kept window, followed by the
        newest messages.
        """
        self.history.append(message)
        if len(self.history) <= self.max_size:
            return
        request_at = self.current_request_index(self.history)
        newest_start = len(self.history) - self.max_size
        if request_at is None or request_at >= newest_start:
            self.history = self.history[newest_start:]
            return
        self.history = [self.history[request_at]] + self.history[newest_start + 1 :]

    def get_history(self) -> List[Message]:
        """Returns the current conversation history."""
        return self.history

    def stored_history(self) -> List[Message]:
        """Return a copy of the stored history."""
        return list(self.history)

    def replace_history(self, messages: Sequence[Message]) -> None:
        """Replace the stored history with messages, as given (no trimming)."""
        history = list(messages)
        for index, item in enumerate(history):
            if not exact_isinstance(item, Message):
                raise ConfigurationError(
                    f"replace_history entry {index} is {type_name(item)}, not a Message."
                )
        self.history = history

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
