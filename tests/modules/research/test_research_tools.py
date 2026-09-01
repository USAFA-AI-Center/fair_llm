"""Regression tests for research workflow tools."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    InlineProviderContent,
)
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.research_tools import (
    ResearchAcquireIngestTool,
    ResearchAcquireInput,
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
