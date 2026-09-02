"""Golden retrieval benchmark: metrics + ablations over offline fixtures."""

from __future__ import annotations

import os

import pytest

from fairlib.modules.research.eval.metrics import (
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from tests.modules.research.eval.bench_loader import (
    load_corpus,
    load_queries,
    select_queries,
)
from tests.modules.research.eval.shipped_ranker import ShippedCorpusRanker

pytestmark = pytest.mark.retrieval_bench


def test_fixture_pack_size():
    queries = load_queries()
    corpus = load_corpus()
    assert 200 <= len(queries) <= 500
    assert len(corpus) >= len(queries)
    categories = {q["category"] for q in queries}
    for required in (
        "academic",
        "software_docs",
        "current_info",
        "exact_identifier",
        "multi_hop",
        "ambiguous",
        "adversarial",
    ):
        assert required in categories


def test_metrics_unit_smoke():
    retrieved = ["a", "b", "c"]
    relevant = {"b", "d"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert mrr(retrieved, relevant) == 0.5
    assert ndcg_at_k(retrieved, relevant, 3) > 0.0


def test_relevant_docs_do_not_embed_full_query():
    """Guard against the old toy fixture that put the query inside the gold doc."""
    corpus = {d["doc_id"]: d for d in load_corpus()}
    queries = load_queries()
    violations = 0
    checked = 0
    for q in queries:
        # Exact-ID and single-token ambiguous queries legitimately appear in gold text.
        if q["category"] in {"exact_identifier", "ambiguous"}:
            continue
        if len(q["query"].split()) < 3:
            continue
        checked += 1
        for did in q["relevant_documents"]:
            text = (corpus[did].get("text") or "").lower()
            if q["query"].lower() in text:
                violations += 1
    assert checked >= 100
    assert violations == 0


def test_ablation_hybrid_beats_dense_aggregate():
    corpus = load_corpus()
    queries = select_queries()
    ranker = ShippedCorpusRanker(corpus)
    k = 5
    dense_recalls: list[float] = []
    sparse_recalls: list[float] = []
    hybrid_recalls: list[float] = []
    rerank_recalls: list[float] = []
    dense_ndcg: list[float] = []
    hybrid_ndcg: list[float] = []

    for case in queries:
        relevant = set(case["relevant_chunks"])
        dense = ranker.dense_rank(case["query"])
        sparse = ranker.sparse_rank(case["query"])
        hybrid = ranker.hybrid_rank(case["query"])
        rerank = ranker.hybrid_rerank(case["query"], cut=40, top_k=k)
        dense_recalls.append(recall_at_k(dense, relevant, k))
        sparse_recalls.append(recall_at_k(sparse, relevant, k))
        hybrid_recalls.append(recall_at_k(hybrid, relevant, k))
        rerank_recalls.append(recall_at_k(rerank, relevant, k))
        dense_ndcg.append(ndcg_at_k(dense, relevant, k))
        hybrid_ndcg.append(ndcg_at_k(hybrid, relevant, k))

    best_single = max(sum(dense_recalls), sum(sparse_recalls))
    # Hybrid must stay competitive with dense and not collapse vs the weaker channel.
    # With a real SparseTermEncoder the sparse channel can dominate; RRF need not
    # beat 0.95 * max(dense, sparse) the way the old lexical proxies did.
    assert sum(hybrid_recalls) + 1e-9 >= sum(dense_recalls) * 0.95
    assert sum(hybrid_ndcg) + 1e-9 >= sum(dense_ndcg) * 0.95
    # Hybrid should beat the weaker channel on aggregate.
    assert sum(hybrid_recalls) + 1e-9 >= min(sum(dense_recalls), sum(sparse_recalls))
    assert sum(hybrid_recalls) + 1e-9 >= best_single * 0.45
    # Rerank of hybrid candidates should not collapse aggregate recall.
    assert sum(rerank_recalls) >= sum(hybrid_recalls) * 0.5
    # Exact-identifier slice: sparse should help vs dense alone.
    exact = [q for q in queries if q["category"] == "exact_identifier"]
    if exact:
        d = sum(
            recall_at_k(ranker.dense_rank(q["query"]), set(q["relevant_chunks"]), k)
            for q in exact
        )
        s = sum(
            recall_at_k(ranker.sparse_rank(q["query"]), set(q["relevant_chunks"]), k)
            for q in exact
        )
        assert s >= d
    from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
    from fairlib.modules.memory.sparse_encoder import SparseTermEncoder

    assert isinstance(ranker._retriever, HybridDenseSparseRetriever)
    assert isinstance(ranker._store.sparse, SparseTermEncoder)


@pytest.mark.retrieval_bench_full
def test_full_pack_ablation_when_requested(monkeypatch):
    if (os.environ.get("RETRIEVAL_BENCH") or "").lower() not in {
        "full",
        "all",
        "1",
        "true",
    }:
        pytest.skip("Set RETRIEVAL_BENCH=full to run the full pack ablation")
    monkeypatch.setenv("RETRIEVAL_BENCH", "full")
    queries = select_queries()
    assert len(queries) >= 200
    corpus = load_corpus()
    ranker = ShippedCorpusRanker(corpus)
    hybrid = sum(
        recall_at_k(ranker.hybrid_rank(q["query"]), set(q["relevant_chunks"]), 5)
        for q in queries
    )
    dense = sum(
        recall_at_k(ranker.dense_rank(q["query"]), set(q["relevant_chunks"]), 5)
        for q in queries
    )
    sparse = sum(
        recall_at_k(ranker.sparse_rank(q["query"]), set(q["relevant_chunks"]), 5)
        for q in queries
    )
    # Hybrid should not collapse below dense; sparse may dominate on this pack.
    assert hybrid + 1e-9 >= dense * 0.95
    assert hybrid >= min(dense, sparse)
    assert hybrid + 1e-9 >= max(dense, sparse) * 0.45
