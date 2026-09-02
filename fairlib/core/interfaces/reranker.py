"""Reranker contracts and adapters for retrieve-wide / rerank-narrow."""

from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass
from typing import Sequence

from fairlib.core.types import Document


@dataclass(frozen=True)
class RankedDocument:
    document: Document
    score: float
    rank: int


class AbstractReranker(abc.ABC):
    @abc.abstractmethod
    async def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        raise NotImplementedError


class CrossEncoderReranker(AbstractReranker):
    """Local sentence-transformers CrossEncoder adapter."""

    def __init__(self, cross_encoder) -> None:
        self.cross_encoder = cross_encoder

    async def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        scores = await asyncio.to_thread(self.cross_encoder.predict, pairs)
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

    async def rerank(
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
