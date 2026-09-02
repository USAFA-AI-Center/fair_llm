# fairlib/modules/memory/retriever_rerank.py

from __future__ import annotations

import asyncio
from typing import List

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.reranker import AbstractReranker, CrossEncoderReranker
from fairlib.core.types import Document


class CrossEncoderRerankingRetriever(AbstractRetriever):
    """
    Wraps another retriever and re-ranks its candidates with a CrossEncoder
    or any AbstractReranker.
    """

    def __init__(
        self,
        base: AbstractRetriever,
        cross_encoder=None,
        rerank_k: int = 20,
        *,
        reranker: AbstractReranker | None = None,
    ):
        self.base = base
        self.rerank_k = int(rerank_k)
        self._cross_encoder = cross_encoder
        if reranker is not None:
            self.reranker = reranker
        elif cross_encoder is not None:
            self.reranker = CrossEncoderReranker(cross_encoder)
        else:
            raise ConfigurationError("cross_encoder or reranker is required")

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        candidates: List[Document] = (
            self.base.retrieve(query, top_k=self.rerank_k, **kwargs) or []
        )
        if not candidates:
            return []
        if self._cross_encoder is not None:
            pairs = [(query, doc.page_content) for doc in candidates]
            scores = self._cross_encoder.predict(pairs)
            order = sorted(
                range(len(candidates)), key=lambda i: float(scores[i]), reverse=True
            )
            return [candidates[i] for i in order[:top_k]]
        ranked = asyncio.get_event_loop().run_until_complete(
            self.reranker.rerank(query, candidates, top_k)
        )
        return [item.document for item in ranked]

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        candidates: List[Document] = await self.base.aretrieve(
            query, top_k=self.rerank_k, **kwargs
        )
        if not candidates:
            return []
        ranked = await self.reranker.rerank(query, candidates, top_k)
        return [item.document for item in ranked]
