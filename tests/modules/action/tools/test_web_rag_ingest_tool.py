"""Integration tests for WebRAGIngestTool."""

import asyncio
import json

import pytest

from fairlib.modules.action.tools.rag_tool import RAGQueryInput, RAGQueryTool
from fairlib.modules.action.tools.web_rag_ingest_tool import (
    WebRAGIngestInput,
    WebRAGIngestTool,
)
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.memory.web_ingest import WebRAGIngestor
from fairlib.utils.chunking import SemanticChunker


@pytest.fixture(autouse=True)
def _no_live_dns_for_web_rag(monkeypatch):
    from fairlib.modules.security.url_policy import validate_url_syntax

    monkeypatch.setattr(
        "fairlib.modules.research.content_acquisition.validate_fetch_url",
        validate_url_syntax,
    )


class _FakeSearcher:
    network_egress = (("api.tavily.com", 443),)

    def __init__(self, results):
        self._results = results

    def search_results(self, query, *, search_type="general", extract_content=False):
        return self._results


class _FakeRetriever:
    def __init__(self, documents):
        self._documents = documents

    async def aretrieve(self, query, top_k=5, **kwargs):
        return self._documents[:top_k]

    def retrieve(self, query, top_k=5, **kwargs):
        return self._documents[:top_k]


def test_web_rag_ingest_tool_side_effect_and_egress():
    searcher = _FakeSearcher([])
    ingestor = WebRAGIngestor(
        searcher, InMemoryVectorStore(), chunker=SemanticChunker()
    )
    tool = WebRAGIngestTool(ingestor)

    from fairlib.core.interfaces.tools import SideEffect

    assert tool.side_effect is SideEffect.MUTATING
    assert tool.network_egress == (("api.tavily.com", 443),)


def test_web_rag_ingest_tool_returns_report():
    searcher = _FakeSearcher(
        [
            {
                "title": "Source",
                "url": "https://example.com/doc",
                "raw_content": "Evidence about agentic RAG systems.",
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=SemanticChunker())
    tool = WebRAGIngestTool(ingestor)

    output = asyncio.run(tool.acall(WebRAGIngestInput(query="agentic rag")))
    payload = json.loads(output.render())

    assert payload["indexed_sources"] == 1
    assert payload["indexed_chunks"] >= 1


def test_web_rag_ingest_tool_partial_failure_returns_report(monkeypatch):
    """Partial index + per-URL failures must return report JSON, not raise."""
    from fairlib.modules.memory.web_ingest import WebIngestionReport

    searcher = _FakeSearcher([])
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=SemanticChunker())
    tool = WebRAGIngestTool(ingestor)

    async def _partial(_query, *, search_type="general"):
        return WebIngestionReport(
            query="q",
            discovered=2,
            indexed_sources=1,
            indexed_chunks=2,
            failures=["http://127.0.0.1/x: Network egress denied"],
        )

    monkeypatch.setattr(ingestor, "aingest", _partial)
    output = asyncio.run(tool.acall(WebRAGIngestInput(query="q")))
    payload = json.loads(output.render())
    assert payload["indexed_sources"] == 1
    assert payload["indexed_chunks"] == 2
    assert payload["failures"]


def test_web_rag_ingest_tool_raises_when_nothing_indexed(monkeypatch):
    """Total failure (zero indexed + failures) still raises ToolInvocationError."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.memory.web_ingest import WebIngestionReport

    searcher = _FakeSearcher([])
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=SemanticChunker())
    tool = WebRAGIngestTool(ingestor)

    async def _empty(_query, *, search_type="general"):
        return WebIngestionReport(
            query="q",
            discovered=1,
            indexed_sources=0,
            failures=["search failed"],
        )

    monkeypatch.setattr(ingestor, "aingest", _empty)
    with pytest.raises(ToolInvocationError, match="search failed"):
        asyncio.run(tool.acall(WebRAGIngestInput(query="q")))


def test_web_rag_ingest_tool_raises_when_nothing_useful(monkeypatch):
    """Zero indexed and no failures is still a hard tool failure."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.memory.web_ingest import WebIngestionReport

    searcher = _FakeSearcher([])
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=SemanticChunker())
    tool = WebRAGIngestTool(ingestor)

    async def _noop(_query, *, search_type="general"):
        return WebIngestionReport(query="q", discovered=0, indexed_sources=0)

    monkeypatch.setattr(ingestor, "aingest", _noop)
    with pytest.raises(ToolInvocationError, match="No sources indexed"):
        asyncio.run(tool.acall(WebRAGIngestInput(query="q")))


def test_ingest_then_rag_query_grounds_web_url():
    url = "https://example.com/agentic-rag"
    body = "Agentic RAG combines retrieval with autonomous agents."
    searcher = _FakeSearcher(
        [
            {
                "title": "Agentic RAG",
                "url": url,
                "raw_content": body,
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=SemanticChunker())
    asyncio.run(
        WebRAGIngestTool(ingestor).acall(WebRAGIngestInput(query="agentic rag"))
    )

    docs = list(store.documents.values())
    retriever = _FakeRetriever(docs)
    rag = RAGQueryTool(retriever, top_k=1)
    rag.reset_grounding()

    output = asyncio.run(rag.acall(RAGQueryInput(query="agentic rag")))
    rendered = output.render()

    assert "[S1]" in rendered
    ctx = rag.grounded_context
    assert ctx is not None
    source = ctx.source_by_index(1)
    assert source is not None
    assert source.locator == url or source.metadata.get("url") == url
