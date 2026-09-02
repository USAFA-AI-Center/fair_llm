"""Regression tests for research workflow tools."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    InlineProviderContent,
)
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.evidence_grader import EvidenceGrader
from fairlib.modules.research.query_planner import ResearchPlan
from fairlib.modules.research.research_tools import (
    ResearchAcquireIngestTool,
    ResearchAcquireInput,
    docs_to_evidence,
)
from fairlib.utils.chunking import SemanticChunker


@pytest.mark.asyncio
async def test_inline_acquire_validates_blocked_url():
    """Inline raw_content must still pass validate_fetch_url (Bugbot PR169)."""
    router = ContentAcquisitionRouter([InlineProviderContent()])
    store = ResearchMemoryStore(InMemoryVectorStore())
    tool = ResearchAcquireIngestTool(
        router,
        store,
        ResearchContext(),
        chunker=SemanticChunker(),
    )
    with pytest.raises(ToolInvocationError):
        await tool.acall(
            ResearchAcquireInput(
                url="http://127.0.0.1/internal",
                raw_content="content that bypassed fetch if URL is unchecked",
            )
        )


def test_docs_to_evidence_preserves_metadata_chunk_id():
    """F-005: stable metadata chunk_id must not be overwritten by rank index."""
    plan = ResearchPlan(original_query="q", sub_questions=["q"])
    docs = [
        Document(
            page_content="Hybrid retrieval helps exact identifiers with BM25.",
            metadata={
                "chunk_id": "STABLEHASH42",
                "url": "https://example.com/a",
                "title": "A",
                "quality": {"relevance": 0.9, "total": 4.0},
            },
        )
    ]
    items = docs_to_evidence(docs, plan, EvidenceGrader())
    assert items[0].chunk_id == "STABLEHASH42"
