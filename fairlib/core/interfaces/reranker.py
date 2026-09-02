"""Reranker contracts for retrieve-wide / rerank-narrow."""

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
    """Sync-first reranker; async callers use arerank."""

    @abc.abstractmethod
    def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        raise NotImplementedError

    async def arerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_k: int,
    ) -> list[RankedDocument]:
        return await asyncio.to_thread(self.rerank, query, documents, top_k)
