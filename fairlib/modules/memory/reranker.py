"""Concrete reranker adapters (core holds only AbstractReranker)."""

from __future__ import annotations

from typing import Sequence

from fairlib.core.interfaces.reranker import AbstractReranker, RankedDocument
from fairlib.core.types import Document


class CrossEncoderReranker(AbstractReranker):
    """Local sentence-transformers CrossEncoder adapter."""

    def __init__(self, cross_encoder) -> None:
        self.cross_encoder = cross_encoder

    def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.cross_encoder.predict(pairs)
        order = sorted(
            range(len(documents)), key=lambda i: float(scores[i]), reverse=True
        )
        ranked: list[RankedDocument] = []
        for rank, idx in enumerate(order[:top_k], start=1):
            ranked.append(
                RankedDocument(
                    document=documents[idx],
                    score=float(scores[idx]),
                    rank=rank,
                )
            )
        return ranked


class IdentityReranker(AbstractReranker):
    """Pass-through reranker for tests / when no cross-encoder is configured."""

    def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        del query
        return [
            RankedDocument(document=doc, score=float(len(documents) - i), rank=i + 1)
            for i, doc in enumerate(documents[:top_k])
        ]
