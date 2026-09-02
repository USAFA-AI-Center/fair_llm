"""Load offline retrieval benchmark fixtures."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_FIXTURE_DIR = (
    Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "retrieval_bench"
)


def fixture_dir() -> Path:
    override = os.environ.get("RETRIEVAL_BENCH_DIR")
    return Path(override) if override else DEFAULT_FIXTURE_DIR


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_corpus(directory: Path | None = None) -> list[dict[str, Any]]:
    root = directory or fixture_dir()
    return load_jsonl(root / "corpus.jsonl")


def load_queries(directory: Path | None = None) -> list[dict[str, Any]]:
    root = directory or fixture_dir()
    return load_jsonl(root / "queries.jsonl")


def stratified_subset(
    queries: list[dict[str, Any]],
    *,
    per_category: int = 8,
) -> list[dict[str, Any]]:
    """Take up to per_category queries from each category (stable order)."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_cat[str(q.get("category") or "other")].append(q)
    selected: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        selected.extend(by_cat[cat][:per_category])
    return selected


def select_queries(
    queries: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Full pack when RETRIEVAL_BENCH=full, else stratified CI subset."""
    all_queries = queries if queries is not None else load_queries()
    mode = (os.environ.get("RETRIEVAL_BENCH") or "").strip().lower()
    if mode in {"full", "all", "1", "true"}:
        return all_queries
    return stratified_subset(all_queries, per_category=8)
