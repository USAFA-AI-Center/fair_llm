"""
Abstract interfaces for the framework's memory components. Each contract
supports both sync and async operations so memory systems and their
sub-components are interchangeable.
"""

import abc
import asyncio
from typing import Any, List, Mapping, Optional, Sequence

from ..message import Message
from ..types import Document


class AbstractMemory(abc.ABC):
    """
    A high-level interface for an agent's conversational memory.
    """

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


class AbstractEmbedder(abc.ABC):
    """
    An interface for a class that can convert text into numerical vectors.
    """

    @abc.abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Synchronously embeds a list of documents."""
        ...

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """Asynchronously embeds a list of documents."""
        return await asyncio.to_thread(self.embed_documents, texts)

    @abc.abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Synchronously embeds a single query text."""
        ...

    async def aembed_query(self, text: str) -> List[float]:
        """Asynchronously embeds a single query text."""
        return await asyncio.to_thread(self.embed_query, text)


class AbstractVectorStore(abc.ABC):
    """
    An interface for a vector database that stores documents and their
    embeddings for efficient similarity searching.
    """

    supports_hybrid_search: bool = False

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

    def hybrid_search(
        self,
        query: str,
        *,
        dense_k: int = 50,
        sparse_k: int = 50,
        fused_k: int = 40,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Dense+sparse fusion search; optional per backend."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement hybrid_search"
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
