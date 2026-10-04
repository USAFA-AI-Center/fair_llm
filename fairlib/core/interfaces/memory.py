"""
Abstract interfaces for the framework's memory components. Each contract
supports both sync and async operations so memory systems and their
sub-components are interchangeable.
"""

import abc
import asyncio
from typing import (
    Any,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    SupportsFloat,
)

from ..errors import ConfigurationError
from ..limits import type_name
from ..message import FRAMEWORK_MARKER_KEYS, Message, has_marker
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
        supplied. Messages the framework writes in the user role (a tool
        observation, an agent correction, a compaction summary exchange, a
        re-grounded artifact) carry a framework marker, read through
        has_marker, and are never the request.
        """
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.role != "user":
                continue
            if any(has_marker(message, key) for key in FRAMEWORK_MARKER_KEYS):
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

    def stored_history(self) -> List[Message]:
        """Return a copy of every message this memory stores, in order.

        This is the stored list, not the planner's view: get_history may
        drop, compact or replace messages for the next model call, while
        stored_history returns exactly what replace_history would restore.
        Checkpointing, rewinding and saving an agent read the history here,
        so a memory that implements it can be checkpointed and saved. The
        default refuses.

        Raises:
            ConfigurationError: When the memory does not implement it.
        """
        raise ConfigurationError(
            f"{type_name(self)} does not implement stored_history, so its "
            "history cannot be checkpointed or saved; implement stored_history "
            "and replace_history on the memory."
        )

    def replace_history(self, messages: Sequence[Message]) -> None:
        """Replace every message this memory stores with messages, in order.

        After the call stored_history returns messages. Rewinding to a
        checkpoint and restoring a saved session write the history here. The
        default refuses.

        Raises:
            ConfigurationError: When the memory does not implement it, or a
                messages entry is not a Message.
        """
        raise ConfigurationError(
            f"{type_name(self)} does not implement replace_history, so its "
            "history cannot be rewound or restored; implement stored_history "
            "and replace_history on the memory."
        )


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


class CrossEncoderScorer(Protocol):
    """Scores (query, passage) pairs for a reranking retriever.

    A protocol rather than an ABC because the scorers adopters pass are
    third-party classes, sentence-transformers' CrossEncoder among them,
    which satisfies it as written. predict takes the pairs positionally and
    returns one finite real number per pair, in order: a Python or numpy int
    or float (a numpy array of float32 conforms). A str, a bool, a numpy
    bool, an array row or a tensor is not a score; a scorer that returns
    tensors returns tensor.tolist(). The retriever reads at most one score
    past the pairs and refuses any other result with ConfigurationError
    naming the index.
    """

    def predict(self, pairs: list[tuple[str, str]], /) -> Iterable[SupportsFloat]:
        """Return one score per pair, in the pairs' order."""
        ...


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
