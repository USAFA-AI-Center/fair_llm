"""
Abstract interfaces for the framework's memory components. Each contract
supports both sync and async operations so memory systems and their
sub-components are interchangeable.
"""

import abc
import asyncio
from typing import Any, List, Mapping, Optional, Sequence

from ..message import (
    OBSERVATION_MARKER_KEY,
    RE_GROUND_MARKER_KEY,
    SUMMARY_MARKER_KEY,
    Message,
)
from ..types import Document
from .embedder import AbstractEmbedder as AbstractEmbedder


class AbstractMemory(abc.ABC):
    """
    A high-level interface for an agent's conversational memory.

    An implementation that bounds its history (trimming, summarizing, or any
    other compaction) keeps the request of the turn in progress verbatim, at
    its place in the returned history: the planner reads the history to find
    what it is answering, so a request compacted away mid-turn makes it
    answer an older one. current_request_index names that message, so every
    implementation recognizes it alike.
    """

    @staticmethod
    def current_request_index(messages: Sequence[Message]) -> Optional[int]:
        """Return the index of the request of the turn in progress, or None.

        The request is the latest user message the conversation itself
        supplied. Messages a memory or planner writes in the user role (a
        compaction summary exchange, a re-grounded artifact, a keyed tool
        observation) carry a framework marker and are never the request.
        """
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.role != "user":
                continue
            metadata = message.metadata
            if (
                metadata.get(SUMMARY_MARKER_KEY)
                or metadata.get(RE_GROUND_MARKER_KEY)
                or metadata.get(OBSERVATION_MARKER_KEY)
            ):
                continue
            return index
        return None

    @abc.abstractmethod
    def add_message(self, message: Message):
        """Adds a message to the memory."""
        ...

    async def aadd_message(self, message: Message):
        """Asynchronously adds a message to the memory."""
        return self.add_message(message)

    @abc.abstractmethod
    def get_history(self) -> List[Message]:
        """Retrieves the full conversational history."""
        ...

    async def aget_history(self) -> List[Message]:
        """Asynchronously retrieves the full conversational history."""
        return self.get_history()

    @abc.abstractmethod
    def clear(self):
        """Clears the memory of all messages."""
        ...


class AbstractArtifactReGrounder(abc.ABC):
    """
    Re-reads ground-truth artifacts after a destructive memory compaction.

    SummarizingMemory calls refresh after a successful compaction so external
    facts (source files an agent is editing, notes on disk) are re-injected as
    pinned messages instead of trusting the summary to have retained them.
    Implementations must not raise across the memory boundary for routine IO
    failure; they return what they could refresh.
    """

    @abc.abstractmethod
    def refresh(self) -> Sequence[Message]:
        """Return pinned messages carrying fresh artifact content."""
        ...

    async def arefresh(self) -> Sequence[Message]:
        """Asynchronously return pinned messages carrying fresh artifact content."""
        return await asyncio.to_thread(self.refresh)


class AbstractVectorStore(abc.ABC):
    """
    An interface for a vector database that stores documents and their
    embeddings for efficient similarity searching.
    """

    @abc.abstractmethod
    def add_documents(self, documents: List[Document]):
        """
        Adds documents to the vector store. The implementation should handle
        embedding the documents before storage.
        """
        ...

    @abc.abstractmethod
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Synchronously finds the k most similar document chunks to a given
        query string. The implementation should handle embedding the query.
        """
        ...

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """
        Asynchronously finds the k most similar document chunks to a query.
        """
        return await asyncio.to_thread(
            self.similarity_search,
            query,
            k=k,
            metadata_filter=metadata_filter,
            **kwargs,
        )


class AbstractRetriever(abc.ABC):
    """
    An interface for retrieving relevant documents from a vector store.
    This acts as a bridge between the agent's tools and the vector store.
    """

    @abc.abstractmethod
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        """Synchronously retrieves the top_k relevant documents for a query."""
        ...

    @abc.abstractmethod
    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        """Asynchronously retrieves the top_k relevant documents for a query."""
        ...
