"""Tests for reciprocal rank fusion."""

from __future__ import annotations

from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion


def test_rrf_fuses_two_lists():
    dense = ["a", "b", "c"]
    sparse = ["b", "d", "a"]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert fused[0] in {"a", "b"}
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_respects_weights():
    list_a = ["x", "y"]
    list_b = ["y", "x"]
    equal = reciprocal_rank_fusion([list_a, list_b])
    weighted = reciprocal_rank_fusion([list_a, list_b], weights=[1.0, 0.1])
    assert equal[0] in {"x", "y"}
    assert weighted[0] == "x"


def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []
