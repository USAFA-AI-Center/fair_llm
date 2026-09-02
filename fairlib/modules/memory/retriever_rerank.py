# fairlib/modules/memory/retriever_rerank.py

from __future__ import annotations

from typing import List

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.interfaces.reranker import AbstractReranker
from fairlib.core.types import Document
from fairlib.modules.memory.reranker import CrossEncoderReranker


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
        ranked = self.reranker.rerank(query, candidates, top_k)
        docs = [item.document for item in ranked]
        bus = getattr(self, "_event_bus", None)
        if bus is not None:
            from fairlib.core.events import ResearchRerankCompletedEvent

            bus.emit(
                ResearchRerankCompletedEvent(
                    query=query,
                    selected_ids=tuple(
                        str(d.metadata.get("id") or d.metadata.get("chunk_id") or i)
                        for i, d in enumerate(docs)
                    ),
                )
            )
        return docs

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        candidates: List[Document] = await self.base.aretrieve(
            query, top_k=self.rerank_k, **kwargs
        )
        if not candidates:
            return []
        ranked = await self.reranker.arerank(query, candidates, top_k)
        docs = [item.document for item in ranked]
        bus = getattr(self, "_event_bus", None)
        if bus is not None:
            from fairlib.core.events import ResearchRerankCompletedEvent

            bus.emit(
                ResearchRerankCompletedEvent(
                    query=query,
                    selected_ids=tuple(
                        str(d.metadata.get("id") or d.metadata.get("chunk_id") or i)
                        for i, d in enumerate(docs)
                    ),
                )
            )
        return docs
