"""Retrieval baseline eval over fixture queries."""

from __future__ import annotations

import json
from pathlib import Path

from fairlib.core.types import Document
from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion

FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "research_retrieval_eval.jsonl"
)


def _load_cases():
    cases = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def _recall_at_k(retrieved_urls: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for url in retrieved_urls[:k] if url in relevant)
    return hits / len(relevant)


class _EvalCorpus:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.by_url = {d.metadata["url"]: d for d in docs}

    def dense_rank(self, query: str) -> list[str]:
        terms = set(query.lower().split())
        scored = []
        for doc in self.docs:
            text = doc.page_content.lower()
            score = sum(text.count(t) for t in terms)
            scored.append((score, doc.metadata["url"]))
        scored.sort(reverse=True)
        return [url for _, url in scored]

    def sparse_rank(self, query: str) -> list[str]:
        terms = set(query.lower().split())
        scored = []
        for doc in self.docs:
            text = doc.page_content.lower()
            score = sum(1 for t in terms if t in text)
            scored.append((score, doc.metadata["url"]))
        scored.sort(reverse=True)
        return [url for _, url in scored]


def test_retrieval_eval_rrf_beats_dense_only_baseline():
    cases = _load_cases()
    assert len(cases) >= 5
    docs = []
    for case in cases:
        for url in case["relevant_urls"]:
            docs.append(
                Document(
                    f"{case['query']} detailed content for {case['query_type']}",
                    {"url": url},
                )
            )
        docs.append(
            Document(
                "unrelated filler document about cooking recipes",
                {"url": f"https://noise.example/{case['query_type']}"},
            )
        )
    corpus = _EvalCorpus(docs)

    dense_recalls = []
    rrf_recalls = []
    for case in cases:
        relevant = set(case["relevant_urls"])
        dense = corpus.dense_rank(case["query"])
        sparse = corpus.sparse_rank(case["query"])
        fused = reciprocal_rank_fusion([dense, sparse])
        dense_recalls.append(_recall_at_k(dense, relevant, 5))
        rrf_recalls.append(_recall_at_k(fused, relevant, 5))

    assert sum(rrf_recalls) >= sum(dense_recalls)
