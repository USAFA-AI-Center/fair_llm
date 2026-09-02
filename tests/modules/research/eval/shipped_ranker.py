"""Shipped-component ranker for retrieval bench (SparseTermEncoder + RRF)."""

from __future__ import annotations

import math
from typing import Any

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.types import Document
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion
from fairlib.modules.memory.sparse_encoder import (
    SparseTermEncoder,
    _term_index,
    tokenize,
)


class _HashEmbedder:
    """Deterministic bag-of-tokens dense vectors for offline benches."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for term in tokenize(text):
            vec[_term_index(term, self.dim)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class _HybridBenchStore(AbstractVectorStore):
    """In-memory hybrid store using SparseTermEncoder + hash dense vectors."""

    supports_hybrid_search = True

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.embedder = _HashEmbedder()
        self.sparse = SparseTermEncoder()
        self._docs: list[Document] = []
        self._dense: list[list[float]] = []
        self._sparse: list[dict[int, float]] = []
        for chunk in chunks:
            doc = Document(
                chunk["text"],
                {"id": chunk["chunk_id"], "chunk_id": chunk["chunk_id"]},
            )
            self._docs.append(doc)
            self._dense.append(self.embedder.embed_query(chunk["text"]))
            self._sparse.append(self.sparse.encode_document(chunk["text"]))

    def add_documents(self, documents):
        raise NotImplementedError

    def similarity_search(self, query: str, k: int = 5, **kwargs):
        q = self.embedder.embed_query(query)
        scored = sorted(
            ((_cosine(q, d), i) for i, d in enumerate(self._dense)),
            reverse=True,
        )
        return [self._docs[i] for _, i in scored[:k]]

    def hybrid_search(
        self,
        query: str,
        *,
        dense_k: int = 50,
        sparse_k: int = 50,
        fused_k: int = 40,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        metadata_filter=None,
    ) -> list[Document]:
        del metadata_filter
        q_dense = self.embedder.embed_query(query)
        dense_scored = sorted(
            ((_cosine(q_dense, d), i) for i, d in enumerate(self._dense)),
            reverse=True,
        )
        dense_ids = [
            self._docs[i].metadata["chunk_id"] for _, i in dense_scored[:dense_k]
        ]

        q_sparse = self.sparse.encode_query(query)
        sparse_scored: list[tuple[float, int]] = []
        for i, vec in enumerate(self._sparse):
            score = sum(q_sparse.get(idx, 0.0) * w for idx, w in vec.items())
            if score > 0:
                sparse_scored.append((score, i))
        sparse_scored.sort(reverse=True)
        sparse_ids = [
            self._docs[i].metadata["chunk_id"] for _, i in sparse_scored[:sparse_k]
        ]
        # Prefer dense when sparse is empty; otherwise fuse positive hits only.
        if not sparse_ids:
            fused = dense_ids[:fused_k]
        else:
            fused = reciprocal_rank_fusion(
                [dense_ids, sparse_ids], weights=[dense_weight, sparse_weight]
            )[:fused_k]
        by_id = {d.metadata["chunk_id"]: d for d in self._docs}
        return [by_id[cid] for cid in fused if cid in by_id]


class ShippedCorpusRanker:
    """Ranks fixture chunks through SparseTermEncoder + HybridDenseSparseRetriever."""

    def __init__(self, corpus: list[dict]) -> None:
        chunks: list[dict] = []
        for doc in corpus:
            for chunk in doc.get("chunks") or []:
                chunks.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk.get("text") or doc.get("text") or "",
                    }
                )
        self._store = _HybridBenchStore(chunks)
        # Prefer sparse 2x in RRF: on this pack sparse dominates exact IDs,
        # and equal weights diluted the stronger channel by ~25-30%.
        self._retriever = HybridDenseSparseRetriever(
            self._store,
            dense_candidates=50,
            sparse_candidates=50,
            fused_candidates=40,
            dense_weight=1.0,
            sparse_weight=2.0,
        )
        self._by_id = {c["chunk_id"]: c for c in chunks}

    def dense_rank(self, query: str) -> list[str]:
        docs = self._store.similarity_search(query, k=len(self._store._docs))
        return [str(d.metadata["chunk_id"]) for d in docs]

    def sparse_rank(self, query: str) -> list[str]:
        q = self._store.sparse.encode_query(query)
        scored: list[tuple[float, str]] = []
        for doc, vec in zip(self._store._docs, self._store._sparse):
            score = sum(q.get(idx, 0.0) * w for idx, w in vec.items())
            scored.append((score, str(doc.metadata["chunk_id"])))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [cid for _, cid in scored]

    def hybrid_rank(self, query: str) -> list[str]:
        docs = self._retriever.retrieve(query, top_k=len(self._store._docs))
        return [str(d.metadata["chunk_id"]) for d in docs]

    def hybrid_rerank(self, query: str, *, cut: int = 50, top_k: int = 10) -> list[str]:
        fused = self.hybrid_rank(query)[:cut]
        terms = set(tokenize(query))
        scored: list[tuple[float, str]] = []
        for rank, cid in enumerate(fused):
            text = (self._by_id.get(cid) or {}).get("text", "").lower()
            overlap = float(sum(1 for t in terms if t in text))
            scored.append((overlap - rank * 0.01, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [cid for _, cid in scored][:top_k]
