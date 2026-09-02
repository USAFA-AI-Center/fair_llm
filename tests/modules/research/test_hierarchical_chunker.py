"""Hierarchical chunker windowing regressions."""

from __future__ import annotations

from fairlib.modules.research.structural_chunker import (
    HierarchicalChunker as ResearchHierarchicalChunker,
)
from fairlib.utils.chunking import HierarchicalChunker as UtilsHierarchicalChunker


def test_headingless_long_page_round_trips_research_chunker():
    body = ("alpha beta gamma delta epsilon zeta. " * 900).strip()
    assert len(body) >= 30_000
    chunks = ResearchHierarchicalChunker().split_hierarchical(body, max_chars=2000)
    indexed = "".join(c.text for c in chunks)
    # Successive parent windows keep nearly all input characters.
    assert len(indexed) >= int(len(body) * 0.9)
    assert len({c.parent_index for c in chunks}) > 1


def test_headingless_long_page_round_trips_utils_chunker():
    body = ("alpha beta gamma delta epsilon zeta. " * 900).strip()
    assert len(body) >= 30_000
    chunks = UtilsHierarchicalChunker().split_hierarchical(body, max_chars=2000)
    indexed = "".join(c.text for c in chunks)
    assert len(indexed) >= int(len(body) * 0.9)
    assert len({c.parent_index for c in chunks}) > 1
