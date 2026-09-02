"""Offline retrieval evaluation metrics (stdlib only)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / k


def mrr(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for i, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def citation_precision(cited: Sequence[str], supporting: set[str]) -> float:
    if not cited:
        return 0.0
    return sum(1 for c in cited if c in supporting) / len(cited)


def citation_recall(cited: Sequence[str], supporting: set[str]) -> float:
    if not supporting:
        return 0.0
    cited_set = set(cited)
    return sum(1 for s in supporting if s in cited_set) / len(supporting)


def faithfulness(supported_claims: int, total_claims: int) -> float:
    if total_claims <= 0:
        return 1.0
    return supported_claims / total_claims


def source_diversity(urls: Iterable[str]) -> float:
    items = list(urls)
    if not items:
        return 0.0
    return len({u for u in items}) / len(items)


def answer_coverage(answered_questions: int, total_questions: int) -> float:
    if total_questions <= 0:
        return 1.0
    return answered_questions / total_questions


__all__ = [
    "answer_coverage",
    "citation_precision",
    "citation_recall",
    "faithfulness",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "source_diversity",
]
