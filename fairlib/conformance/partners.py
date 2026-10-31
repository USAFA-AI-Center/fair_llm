# <NOT_REVIEWED>
"""The minimal partners a conformance suite runs a subject against.

A partner is the least a contract allows, so a component that passes beside
it asks for nothing beyond the contract. Each one subclasses its interface
directly and implements only what the interface requires, declares the least
it can, and refuses with a typed error anything beyond the contract. It
imports nothing from fairlib.modules, adds no public member its interface
does not declare, takes no keyword catch-all, never asks a peer what it is,
and does nothing a shipped class does as a courtesy. They are public, so an
adopter's own test can use them too.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.interfaces.tools import AbstractTool, ToolSource
from fairlib.core.metadata_filter import (
    checked_document_metadata,
    checked_metadata_filter,
    metadata_matches,
)
from fairlib.core.types import Document, ToolSourceContext
from fairlib.core.vector_checks import checked_embedding_batch, checked_vector_length


class MinimalEmbedder(AbstractEmbedder):
    """A fixed embedding per text, so every store sees the same vectors.

    It holds no dimension attribute, so a store that wants one fails.
    """

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return [await self.aembed_query(text) for text in texts]

    async def aembed_query(self, text: str) -> List[float]:
        codes = [ord(c) for c in text] or [0]
        return [1.0, len(text) / 16.0, (sum(codes) % 97) / 97.0, 0.5]


class MinimalVectorStore(AbstractVectorStore):
    """Documents and their vectors in a list, nearest by squared distance."""

    def __init__(self, embedder: AbstractEmbedder) -> None:
        self._embedder = embedder
        self._entries: List[Tuple[Document, List[float]]] = []

    async def aadd_documents(self, documents: List[Document]) -> None:
        checked = [
            Document(
                document.page_content, checked_document_metadata(document.metadata)
            )
            for document in documents
        ]
        vectors = checked_embedding_batch(
            await self._embedder.aembed_documents(
                [document.page_content for document in checked]
            ),
            len(checked),
        )
        if checked and self._entries:
            checked_vector_length(vectors[0], len(self._entries[0][1]))
        self._entries.extend(zip(checked, vectors))

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        checked = checked_metadata_filter(metadata_filter)
        if not query or k < 1 or not self._entries:
            return []
        wanted = checked_vector_length(
            await self._embedder.aembed_query(query), len(self._entries[0][1])
        )
        matching = [
            (sum((x - y) ** 2 for x, y in zip(wanted, vector)), document)
            for document, vector in self._entries
            if metadata_matches(document.metadata, checked)
        ]
        matching.sort(key=lambda scored: scored[0])
        return [document for _, document in matching[:k]]

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        checked = checked_metadata_filter(metadata_filter, required=True)
        kept = [
            entry
            for entry in self._entries
            if not metadata_matches(entry[0].metadata, checked)
        ]
        removed = len(self._entries) - len(kept)
        self._entries = kept
        return removed

    async def aclear(self) -> None:
        self._entries = []


class MinimalRetriever(AbstractRetriever):
    """Answers from the store it was given, and declares no filter."""

    def __init__(self, store: AbstractVectorStore) -> None:
        self._store = store

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        if metadata_filter is not None:
            raise ConfigurationError(
                "MinimalRetriever declares supports_metadata_filter False, so it "
                "refuses a metadata_filter."
            )
        return await self._store.asimilarity_search(query, k=top_k)


class MinimalToolSource(ToolSource):
    """The tools it was given, the same at every step; it opens and closes nothing."""

    def __init__(self, tools: Sequence[AbstractTool] = ()) -> None:
        self.id = "minimal"
        self._tools = tuple(tools)

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        return self._tools


__all__ = [
    "MinimalEmbedder",
    "MinimalRetriever",
    "MinimalToolSource",
    "MinimalVectorStore",
]
