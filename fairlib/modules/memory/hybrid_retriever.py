"""Dense+sparse hybrid retriever with backend-agnostic vector store."""

from __future__ import annotations

import asyncio
from typing import Any, List, Mapping, Optional

from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.log import get_logger
from fairlib.core.types import Document

logger = get_logger(__name__)


class HybridDenseSparseRetriever(AbstractRetriever):
    """Retrieve via dense+sparse prefetch and RRF fusion when supported."""

    def __init__(
        self,
        vector_store: AbstractVectorStore,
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
    ) -> List[Document]:
        try:
            docs = self.vector_store.hybrid_search(
                query,
                dense_k=self.dense_candidates,
                sparse_k=self.sparse_candidates,
                fused_k=max(self.fused_candidates, top_k),
                dense_weight=self.dense_weight,
                sparse_weight=self.sparse_weight,
                metadata_filter=metadata_filter,
            )
        except NotImplementedError:
            logger.debug(
                "%s has no hybrid_search; falling back to dense similarity_search",
                type(self.vector_store).__name__,
            )
            docs = self.vector_store.similarity_search(
                query,
                k=max(self.fused_candidates, top_k),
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
    ) -> List[Document]:
        return await asyncio.to_thread(
            self.retrieve,
            query,
            top_k,
            metadata_filter=metadata_filter,
            **kwargs,
        )
