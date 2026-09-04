"""Reciprocal rank fusion for hybrid retrieval."""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Sequence


def reciprocal_rank_fusion_scores(
    ranked_lists: Sequence[Sequence[Hashable]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[Hashable, float]:
    """Return RRF scores keyed by item id (sum of weight/(k+rank))."""
    if not ranked_lists:
        return {}
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[Hashable, float] = defaultdict(float)
    for weight, ranked in zip(weights, ranked_lists):
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] += weight * (1.0 / (k + rank))
    return dict(scores)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Hashable]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[Hashable]:
    """Fuse multiple ranked id lists with optional per-list weights."""
    scores = reciprocal_rank_fusion_scores(ranked_lists, k=k, weights=weights)
    return sorted(scores.keys(), key=lambda item: scores[item], reverse=True)
