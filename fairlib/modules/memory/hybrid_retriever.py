"""Dense+sparse hybrid retriever over Qdrant."""

from __future__ import annotations

import asyncio
from typing import Any, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.types import Document
from fairlib.modules.memory.vector_qdrant import QdrantVectorStore


class HybridDenseSparseRetriever(AbstractRetriever):
    """Retrieve via Qdrant dense+sparse prefetch and RRF fusion."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        *,
        dense_candidates: int = 50,
        sparse_candidates: int = 50,
        fused_candidates: int = 40,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.dense_candidates = dense_candidates
        self.sparse_candidates = sparse_candidates
        self.fused_candidates = fused_candidates
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> list[Document]:
        docs = self.vector_store.hybrid_search(
            query,
            dense_k=self.dense_candidates,
            sparse_k=self.sparse_candidates,
            fused_k=max(self.fused_candidates, top_k),
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            metadata_filter=metadata_filter,
        )
        return docs[:top_k]

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> list[Document]:
        return await asyncio.to_thread(
            self.retrieve,
            query,
            top_k,
            metadata_filter=metadata_filter,
            **kwargs,
        )
