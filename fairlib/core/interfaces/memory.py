# <NOT_REVIEWED>
"""The contracts of the framework's memory components."""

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
from ..message import Message
from ..types import Document


class AbstractMemory(abc.ABC):
    """
    A high-level interface for an agent's conversational memory.

    An implementation that bounds its history (trimming, summarizing, or any
    other compaction) keeps the request of the turn in progress verbatim, at
    its place in the returned history: the planner reads the history to find
    what it is answering, so a request compacted away mid-turn makes it
    answer an older one. The function fairlib.core.message.current_request_index
    names that message, so every implementation recognizes it alike.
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
    """Stores documents with their embeddings and answers similarity searches.

    Every member is async, and an implementation hands blocking work off the
    event loop. It embeds through the two members of AbstractEmbedder and reads
    nothing else of its embedder. A document's metadata maps str keys to
    scalars only: the implementation reads it through
    fairlib.core.metadata_filter.checked_document_metadata before it stores
    anything, so a call holding a non-scalar stores nothing and raises
    ConfigurationError. metadata_filter has one meaning on every store, stated
    in fairlib.core.metadata_filter: the implementation reads it through
    checked_metadata_filter, and a failure of its embedder reaches the caller
    as that FairlibError. fairlib.conformance.VectorStoreCase proves all of it.
    """

    @abc.abstractmethod
    async def aadd_documents(self, documents: List[Document]) -> None:
        """Store documents, embedding them, each kept even when texts repeat.

        A document comes back with its content and metadata unchanged, except
        that an enum member in metadata is stored as its value. An embedder answer
        that is not one vector per document, all of one length and the length the
        store holds, raises ConfigurationError and stores nothing, so no document
        is lost and no ranking runs over part of a vector. The implementation reads
        the answer through checked_embedding_batch and checked_vector_length, in
        fairlib.core.vector_checks.
        """
        ...

    @abc.abstractmethod
    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return at most k documents matching metadata_filter, nearest first.

        A k below 1, an empty query or an empty store answers an empty list. A
        filter outside the vocabulary raises ConfigurationError before any search.
        A query vector of another length than the store holds raises it too: the
        implementation reads it through checked_vector_length, in
        fairlib.core.vector_checks.
        """
        ...

    @abc.abstractmethod
    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        """Remove every document matching metadata_filter and return how many.

        The filter is read through checked_metadata_filter with required=True:
        None and an empty mapping raise ConfigurationError, so no call removes
        everything by leaving the filter out. A document with no metadata matches
        no filter; aclear is what removes it.
        """
        ...

    @abc.abstractmethod
    async def aclear(self) -> None:
        """Remove every document, those with no metadata included.

        This is the operator's explicit call, the one way to empty a store. What
        the implementation saved goes too, so nothing it removed comes back, and
        the store takes documents afterwards.
        """
        ...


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
    """Finds the documents relevant to a query, for the agent's tools.

    Callers pass every argument by the keywords aretrieve names. Blocking work
    goes off the event loop, and a failure raises a FairlibError.
    supports_metadata_filter declares whether aretrieve honors metadata_filter;
    a retriever that declares False raises ConfigurationError when it is given
    one. fairlib.conformance.RetrieverCase proves all of it.
    """

    supports_metadata_filter: bool = False

    @abc.abstractmethod
    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return at most top_k documents for query, nearest first, metadata whole.

        Whole means nothing lost: a retriever may add a key, such as a score, and
        never drops or changes one. No result is an empty list. A top_k below 1
        answers an empty list.
        """
        ...
