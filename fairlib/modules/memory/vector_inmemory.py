# <REVIEWED_APPROVED>
# fairlib/modules/memory/vector_inmemory.py

"""In-memory implementation of the AbstractVectorStore interface.

A lightweight, non-persistent store for quick prototyping, tests, and learning how
vector stores fit into a RAG pipeline, without standing up an external database. It
keeps each document beside its embedding in a list and ranks a search by cosine
similarity over all of them.
"""

import asyncio
import math
from typing import Any, List, Mapping, Optional, Tuple

from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.metadata_filter import (
    checked_document_metadata,
    checked_metadata_filter,
    metadata_matches,
)
from fairlib.core.types import Document
from fairlib.core.vector_checks import checked_embedding_batch, checked_vector_length

logger = get_logger(__name__)

_Entry = Tuple[Document, List[float]]


def _cosine(first: List[float], second: List[float]) -> float:
    norms = math.sqrt(sum(x * x for x in first)) * math.sqrt(sum(y * y for y in second))
    return sum(x * y for x, y in zip(first, second)) / norms if norms else 0.0


def _matching(entries: List[_Entry], wanted: Mapping[str, Any]) -> List[_Entry]:
    """The entries whose metadata matches the checked filter."""
    return [entry for entry in entries if metadata_matches(entry[0].metadata, wanted)]


def _ranked(entries: List[_Entry], wanted: List[float]) -> List[Document]:
    """The entries' documents, nearest to wanted first."""
    ordered = sorted(entries, key=lambda entry: _cosine(wanted, entry[1]), reverse=True)
    return [document for document, _ in ordered]


class InMemoryVectorStore(AbstractVectorStore):
    """
    A simple in-memory vector store. Useful for testing, demos, or understanding how
    vector stores work without using an external DB.

    Limitation: no persistence (data is lost when process exits).
    """

    def __init__(self, embedder: AbstractEmbedder) -> None:
        self._embedder = embedder
        self._entries: List[_Entry] = []

    async def aadd_documents(self, documents: List[Document]) -> None:
        """Embed documents and keep them, each beside its vector."""
        checked = [
            Document(
                document.page_content, checked_document_metadata(document.metadata)
            )
            for document in documents
        ]
        if not checked:
            return
        vectors = checked_embedding_batch(
            await self._embedder.aembed_documents(
                [document.page_content for document in checked]
            ),
            len(checked),
        )
        if self._entries:
            checked_vector_length(vectors[0], len(self._entries[0][1]))
        self._entries.extend(zip(checked, vectors))
        logger.info(f"Added {len(checked)} documents to in-memory store.")

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return the k stored documents nearest to query that match the filter."""
        checked = checked_metadata_filter(metadata_filter)
        if not query or k < 1:
            return []
        # A large store is many Python comparisons, so they go off the loop.
        matching = await asyncio.to_thread(_matching, list(self._entries), checked)
        if not matching:
            return []
        wanted = checked_vector_length(
            await self._embedder.aembed_query(query), len(matching[0][1])
        )
        ranked = await asyncio.to_thread(_ranked, matching, wanted)
        return ranked[:k]

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        """Remove every document matching metadata_filter and return how many."""
        checked = checked_metadata_filter(metadata_filter, required=True)
        # This stays on the loop: an await here would lose a concurrent add.
        kept = [
            entry
            for entry in self._entries
            if not metadata_matches(entry[0].metadata, checked)
        ]
        removed = len(self._entries) - len(kept)
        self._entries = kept
        return removed

    async def aclear(self) -> None:
        """Remove every document."""
        self._entries = []
