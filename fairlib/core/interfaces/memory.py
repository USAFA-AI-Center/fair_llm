# <NOT_REVIEWED>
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
from ._metadata_filter import checked_filter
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

    metadata_filter has one meaning on every store. It maps a str key to a
    value; a document matches when every key matches. A value is a scalar
    (the document's metadata value equals it) or a list, tuple, set or
    frozenset of scalars (it equals one of them; an empty one matches
    nothing, and one membership may mix value types). A scalar is a str, a
    bool, an enum member (compared as its value), or an int or finite float
    from -2**63 up to, but not reaching, 2**63 as a float, so the 512
    largest ints below 2**63, whose nearest float is 2**63, are refused. A
    bool matches only a bool; an int and a float compare by value (1
    matches 1.0, 1.5 matches neither 1 nor 2, and 2**53 + 1 does not match
    the float 2.0**53). Python merges equal set members before a store
    sees them (1 and True are one member), so a set or frozenset holding a
    bool beside an int or a float is refused; write it as a list. A key
    that is not a str, starts with $ or holds a lone surrogate, and a value
    of any other kind (None, a mapping, a callable, NaN, a number outside
    the range, a str holding a lone surrogate) is refused with
    ConfigurationError naming the key. An implementation reads the filter
    through checked_metadata_filter before it searches, and the shipped
    suite fairlib.conformance.vector_stores proves it answers alike.
    """

    @staticmethod
    def checked_metadata_filter(
        metadata_filter: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Return metadata_filter as plain values, or refuse it.

        None and an empty mapping return an empty dict (no filter). A
        membership comes back as a tuple of scalars and an enum member as
        its value, so a store translates only str, int, float and bool.

        Raises:
            ConfigurationError: Naming the key, for anything outside the
                vocabulary the class docstring states.
        """
        return checked_filter(metadata_filter)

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
        query string. The implementation should handle embedding the query,
        and reads metadata_filter through checked_metadata_filter, so a
        filter outside the vocabulary is refused with ConfigurationError
        before any search.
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
