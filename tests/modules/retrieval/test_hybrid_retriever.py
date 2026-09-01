"""Tests for HybridDenseSparseRetriever."""

from __future__ import annotations

from fairlib.core.types import Document
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever


class _FakeStore:
    def hybrid_search(self, query, **kwargs):
        return [
            Document("result one", {"url": "https://a.example"}),
            Document("result two", {"url": "https://b.example"}),
            Document("result three", {"url": "https://c.example"}),
        ]


def test_hybrid_retriever_returns_top_k():
    retriever = HybridDenseSparseRetriever(_FakeStore(), fused_candidates=3)
    docs = retriever.retrieve("query", top_k=2)
    assert len(docs) == 2
    assert docs[0].page_content == "result one"
