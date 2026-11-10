# <NOT_REVIEWED>
# fairlib/modules/memory/vector_chroma.py

"""ChromaDB-backed implementation of the AbstractVectorStore interface.

A production-ready vector store using ChromaDB's native Python client for embedding
storage and similarity search in a RAG pipeline. ChromaDB is an optional dependency,
imported lazily so the rest of the framework does not require it. Honours the
AbstractVectorStore contract (Documents in, Documents out); ChromaDB's string payloads
and metadata dicts are mapped to and from Document objects at the boundary.
"""

import asyncio
import math
import uuid
from enum import Enum
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import exception_text
from fairlib.core.metadata_filter import (
    checked_document_metadata,
    checked_metadata_filter,
)
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.types import Document
from fairlib.core.vector_checks import checked_embedding_batch

_ANOTHER_LENGTH: Tuple[Type[Exception], ...] = ()
try:
    import chromadb  # noqa: F401
    from chromadb.errors import InvalidArgumentError

    # What a collection raises on a vector of another length than it holds.
    _ANOTHER_LENGTH = (InvalidArgumentError,)
except ImportError:
    chromadb = None

# A statement's ids are SQL variables to Chroma's backend, which refuses a
# delete of several thousand at once.
_REMOVAL_BATCH = 1000


class ChromaDBVectorStore(AbstractVectorStore):
    """
    A full-featured vector store implementation backed by ChromaDB.

    ChromaDB is a high-performance, open-source vector database that supports
    similarity search, filtering, and more. This implementation uses ChromaDB's
    native Python client.

    Typical usage in a RAG pipeline:
        - Embed incoming documents
        - Add them to ChromaDB
        - At query time, embed the query
        - Run similarity search against stored vectors
    """

    def __init__(
        self,
        embedder: AbstractEmbedder,
        client: Any,
        collection_name: str = "fair_llm_collection",
    ):
        """
        Constructor for ChromaDBVectorStore.

        Args:
            embedder: The AbstractEmbedder that embeds documents and queries.
            client: A ChromaDB client object (typically from chromadb.Client()).
            collection_name: Name of the ChromaDB collection to use or create.
        """
        if chromadb is None:
            missing_extra_error(
                extra="rag", purpose="ChromaDBVectorStore", package="chromadb"
            )

        self.embedder = embedder
        self.client = client
        self.collection = self.client.get_or_create_collection(name=collection_name)

    async def aadd_documents(self, documents: List[Document]) -> None:
        """Embed documents and add them to the ChromaDB collection.

        Each document gets its own id, so a repeated text is kept. ChromaDB
        refuses an empty metadata dict, so a document with none is written with
        None and reads back empty.
        """
        metadatas = [checked_document_metadata(doc.metadata) for doc in documents]
        if not documents:
            return

        texts = [doc.page_content for doc in documents]
        embeddings = checked_embedding_batch(
            await self.embedder.aembed_documents(texts), len(texts)
        )
        try:
            await asyncio.to_thread(
                self.collection.add,
                embeddings=embeddings,
                documents=texts,
                metadatas=[metadata or None for metadata in metadatas],
                ids=[uuid.uuid4().hex for _ in documents],
            )
        except _ANOTHER_LENGTH as exc:
            raise _another_length(exc) from exc

    async def asimilarity_search(
        self,
        query: str,
        k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """
        Performs semantic similarity search against the ChromaDB collection and
        returns the matches as Document objects (content plus any stored metadata).

        Args:
            query: Search text to embed and query against the collection.
            k: Maximum number of matching documents to return.
            metadata_filter: The store-neutral filter fairlib.core.metadata_filter
                states, translated to Chroma's where clause; a membership
                that is empty matches nothing and sends no query.
        """
        checked = checked_metadata_filter(metadata_filter)
        if not query or k <= 0:
            return []
        where = _where(checked)
        if where is _NOTHING:
            return []

        query_embedding = await self.embedder.aembed_query(query)
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": k,
        }
        if where is not None:
            query_kwargs["where"] = where
        try:
            results = await asyncio.to_thread(self.collection.query, **query_kwargs)
        except _ANOTHER_LENGTH as exc:
            raise _another_length(exc) from exc

        docs = results["documents"][0] if results and results.get("documents") else []
        meta_lists = results.get("metadatas") if results else None
        metas = meta_lists[0] if meta_lists else []
        return [
            Document(
                page_content=text,
                metadata=(metas[i] if i < len(metas) and metas[i] else {}),
            )
            for i, text in enumerate(docs)
        ]

    async def adelete(self, metadata_filter: Mapping[str, Any]) -> int:
        """Remove every document matching metadata_filter and return how many."""
        where = _where(checked_metadata_filter(metadata_filter, required=True))
        if where is _NOTHING:
            return 0
        return await asyncio.to_thread(self._delete, where)

    async def aclear(self) -> None:
        """Remove every document, those with no metadata included."""
        await asyncio.to_thread(self._delete, None)

    def _delete(self, where: Optional[Dict[str, Any]]) -> int:
        removed = 0
        while True:
            batch = self.collection.get(where=where, limit=_REMOVAL_BATCH, include=[])
            if not batch["ids"]:
                return removed
            self.collection.delete(ids=batch["ids"])
            removed += len(batch["ids"])


def _another_length(exc: Exception) -> ConfigurationError:
    """The typed refusal of what the collection said about a vector's length."""
    return ConfigurationError(
        f"The embedder answered a vector this collection refuses: {exception_text(exc)}"
    )


class _NoMatch(Enum):
    """The translation of a filter no document can match."""

    # A filter with an empty membership: the store answers [] without a query.
    NOTHING = "nothing"


_NOTHING = _NoMatch.NOTHING


def _where(
    checked: Mapping[str, Any],
) -> Union[None, Dict[str, Any], Literal[_NoMatch.NOTHING]]:
    """Translate a checked metadata filter into a Chroma where clause.

    None means no filter and _NOTHING a filter no document can match. One
    key is its own clause and several are joined by $and. The translation
    keeps the store-neutral meaning on chromadb 1.0.13, which it was
    verified against through the vector-store conformance suite: Chroma
    refuses a $in whose values mix types, so a membership is grouped by
    exact type and the groups joined by $or (never a one-branch $or, which
    Chroma refuses); it compares a non-integral float filter value against
    a stored int by truncating toward zero, so a float group excludes the
    truncations no requested number equals with $nin; and it compares an
    int filter value against a stored float through the int's float image,
    so an int that no float represents goes in a branch of its own that
    excludes that image.
    """
    clauses = []
    for key, value in checked.items():
        clause = _key_clause(key, value)
        if clause is None:
            return _NOTHING
        clauses.append(clause)
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _key_clause(key: str, value: Any) -> Optional[Dict[str, Any]]:
    """The clause for one key, or None for an empty membership."""
    single = type(value) is not tuple
    values = [value] if single else list(value)
    if not values:
        return None
    texts = [v for v in values if type(v) is str]
    flags = [v for v in values if type(v) is bool]
    ints = [v for v in values if type(v) is int]
    exact_ints = [n for n in ints if float(n) == n]
    inexact_ints = [n for n in ints if float(n) != n]
    floats = [v for v in values if type(v) is float]

    branches = []
    for group in (texts, flags, exact_ints):
        if group:
            branches.append({key: group[0]} if single else {key: {"$in": group}})
    if inexact_ints:
        images = list(dict.fromkeys(float(n) for n in inexact_ints))
        branches.append(
            {"$and": [{key: {"$in": inexact_ints}}, {key: {"$nin": images}}]}
        )
    if floats:
        partners = ints + floats
        guards = list(
            dict.fromkeys(
                math.trunc(f)
                for f in floats
                if f != math.trunc(f) and not any(p == math.trunc(f) for p in partners)
            )
        )
        member = {key: {"$in": floats}}
        branches.append(
            {"$and": [member, {key: {"$nin": guards}}]} if guards else member
        )
    return branches[0] if len(branches) == 1 else {"$or": branches}
