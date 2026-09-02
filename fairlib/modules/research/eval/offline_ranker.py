"""Offline corpus ranking helpers for retrieval ablations."""

from __future__ import annotations

from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion
from fairlib.modules.memory.sparse_encoder import tokenize


class OfflineCorpusRanker:
    """Deterministic dense/sparse proxies over offline fixture chunks."""

    def __init__(self, corpus: list[dict]) -> None:
        self.chunks: list[dict] = []
        for doc in corpus:
            for chunk in doc.get("chunks") or []:
                self.chunks.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "doc_id": doc["doc_id"],
                        "text": chunk.get("text") or doc.get("text") or "",
                        "url": doc.get("url") or "",
                    }
                )

    def dense_rank(self, query: str) -> list[str]:
        terms = tokenize(query)
        scored: list[tuple[float, str]] = []
        for chunk in self.chunks:
            text = chunk["text"].lower()
            # Term frequency sum (not query-in-doc cheat: query string not required)
            score = float(sum(text.count(t) for t in terms))
            scored.append((score, chunk["chunk_id"]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [cid for _, cid in scored]

    def sparse_rank(self, query: str) -> list[str]:
        terms = set(tokenize(query))
        scored: list[tuple[float, str]] = []
        for chunk in self.chunks:
            text = chunk["text"].lower()
            # Presence of exact tokens (good for identifiers)
            score = float(sum(1 for t in terms if t in text))
            scored.append((score, chunk["chunk_id"]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [cid for _, cid in scored]

    def hybrid_rank(self, query: str) -> list[str]:
        return reciprocal_rank_fusion([self.dense_rank(query), self.sparse_rank(query)])

    def hybrid_rerank(self, query: str, *, cut: int = 50, top_k: int = 10) -> list[str]:
        """Mock cross-encoder: boost chunks sharing more query tokens among fused top."""
        fused = self.hybrid_rank(query)[:cut]
        terms = set(tokenize(query))
        by_id = {c["chunk_id"]: c for c in self.chunks}
        scored: list[tuple[float, str]] = []
        for rank, cid in enumerate(fused):
            text = (by_id.get(cid) or {}).get("text", "").lower()
            overlap = float(sum(1 for t in terms if t in text))
            scored.append((overlap - rank * 0.01, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [cid for _, cid in scored][:top_k]
