"""Tests for research memory deduplication."""

from __future__ import annotations

from fairlib.modules.memory.research_memory import (
    ResearchMemoryStore,
    documents_from_acquired_source,
)
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.utils.chunking import SemanticChunker


def test_research_memory_skips_duplicate_content():
    store = ResearchMemoryStore(InMemoryVectorStore())
    url = "https://example.com/doc"
    text = "Same content body for indexing."
    assert store.should_index(url, text) is True
    store.mark_indexed(url, text)
    assert store.should_index(url, text) is False


def test_documents_from_acquired_source_includes_quality_metadata():
    docs = documents_from_acquired_source(
        url="https://example.com/a",
        text="Paragraph one. Paragraph two with more detail.",
        query="topic",
        acquisition_provider="provider_content",
        chunker=SemanticChunker(),
        quality={"total": 9.0, "authority": 3.0},
    )
    assert docs
    assert docs[0].metadata["url"] == "https://example.com/a"
    assert docs[0].metadata["quality"]["total"] == 9.0
    assert "content_hash" in docs[0].metadata
