"""Regression tests for research workflow tools."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.retriever import SimpleRetriever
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
    ResearchRetrieveEvidenceTool,
    ResearchRetrieveInput,
    docs_to_evidence,
)
from fairlib.utils.chunking import SemanticChunker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/internal",
        "http://127.1/",
        "http://2130706433/",
        "http://0x7f000001/",
    ],
)
async def test_inline_acquire_validates_blocked_url(url):
    """inline raw_content must fail exotic loopback aliases too."""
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
                url=url,
                raw_content="content that bypassed fetch if URL is unchecked",
            )
        )


def test_docs_to_evidence_preserves_metadata_chunk_id():
    """stable metadata chunk_id must not be overwritten by rank index."""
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


def test_deep_research_input_rejects_out_of_range_max_iterations():
    """max_iterations override must be bounded (reject 0 / negative / huge)."""
    from pydantic import ValidationError

    from fairlib.modules.research.deep_research_tool import DeepResearchInput

    with pytest.raises(ValidationError):
        DeepResearchInput(query="q", max_iterations=0)
    with pytest.raises(ValidationError):
        DeepResearchInput(query="q", max_iterations=-1)
    ok_large = DeepResearchInput(query="q", max_iterations=10**9)
    assert ok_large.max_iterations == 10**9
    ok = DeepResearchInput(query="q", max_iterations=4)
    assert ok.max_iterations == 4
    assert DeepResearchInput(query="q").max_iterations is None


@pytest.mark.asyncio
async def test_deep_research_tool_excludes_draft_from_observation():
    """tool JSON must not expose draft / unverified raw_answer."""
    import json

    from fairlib.modules.research.claim_support import AnswerDraft
    from fairlib.modules.research.deep_research_tool import (
        DeepResearchInput,
        DeepResearchTool,
    )
    from fairlib.modules.research.models import DeepResearchReport

    class _Orch:
        async def run(self, query, **kwargs):
            del kwargs
            return DeepResearchReport(
                query=query,
                stop_reason="COMPLETED",
                answer="Verified summary only.",
                sources_acquired=1,
                evidence_items=1,
                draft=AnswerDraft(raw_answer="UNVERIFIED_RAW_ANSWER_SECRET"),
            )

    tool = DeepResearchTool(_Orch(), network_egress=())  # type: ignore[arg-type]
    out = await tool.acall(DeepResearchInput(query="topic"))
    payload = json.loads(out.result)
    assert "draft" not in payload
    assert "UNVERIFIED_RAW_ANSWER_SECRET" not in out.result


@pytest.mark.asyncio
async def test_retrieve_failure_after_acquire_is_not_tool_success():
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.research.deep_research_tool import (
        DeepResearchInput,
        DeepResearchTool,
    )
    from fairlib.modules.research.models import DeepResearchReport

    class _Orch:
        async def run(self, query, **kwargs):
            del kwargs
            return DeepResearchReport(
                query=query,
                stop_reason="PROVIDER_FAILURE",
                sources_acquired=1,
                evidence_items=0,
                answer="Insufficient verified evidence.",
            )

    tool = DeepResearchTool(_Orch(), network_egress=())  # type: ignore[arg-type]
    with pytest.raises(ToolInvocationError, match="PROVIDER_FAILURE"):
        await tool.acall(DeepResearchInput(query="topic"))


@pytest.mark.asyncio
async def test_contradicted_report_is_not_empty_synthesis():
    import json

    from fairlib.modules.research.deep_research_tool import (
        DeepResearchInput,
        DeepResearchTool,
    )
    from fairlib.modules.research.models import DeepResearchReport

    class _Orch:
        async def run(self, query, **kwargs):
            del kwargs
            return DeepResearchReport(
                query=query,
                stop_reason="COMPLETED",
                answer="Evidence contradicts key claims; no verified answer is available.",
                evidence_items=1,
                contradictions=1,
            )

    tool = DeepResearchTool(_Orch(), network_egress=())  # type: ignore[arg-type]
    out = await tool.acall(DeepResearchInput(query="topic"))
    payload = json.loads(out.result)
    assert "contradict" in payload["answer"].lower()
    assert payload["contradictions"] == 1


@pytest.mark.asyncio
async def test_federated_search_failure_does_not_charge_network_budget():
    from fairlib.modules.research.research_tools import (
        ResearchFederatedSearchTool,
        ResearchSearchInput,
    )

    class _FailFederated:
        providers = [
            type("P", (), {"name": str(i), "network_egress": ()})() for i in range(3)
        ]

        def select_providers(self, names=None):
            del names
            return self.providers

        async def search(self, *args, **kwargs):
            del args, kwargs
            raise ToolInvocationError("fail", tool_name="stub")

    ctx = ResearchContext()
    tool = ResearchFederatedSearchTool(_FailFederated(), ctx)  # type: ignore[arg-type]
    with pytest.raises(ToolInvocationError):
        await tool.acall(ResearchSearchInput(query="q"))
    assert ctx.network_requests == 0


@pytest.mark.asyncio
async def test_federated_search_success_charges_selected_providers():
    from fairlib.modules.research.research_tools import (
        ResearchFederatedSearchTool,
        ResearchSearchInput,
    )

    class _OkFederated:
        providers = [
            type("P", (), {"name": str(i), "network_egress": ()})() for i in range(2)
        ]

        def select_providers(self, names=None):
            del names
            return self.providers

        async def search(self, *args, **kwargs):
            del args, kwargs
            return []

    ctx = ResearchContext()
    tool = ResearchFederatedSearchTool(_OkFederated(), ctx)  # type: ignore[arg-type]
    await tool.acall(ResearchSearchInput(query="q"))
    assert ctx.network_requests == 2


@pytest.mark.asyncio
async def test_federated_search_tool_scrubs_exception_detail():
    """Provider failure detail must redact api_key= and Google key shapes."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ResearchProviderFailureEvent
    from fairlib.modules.research.research_tools import (
        ResearchFederatedSearchTool,
        ResearchSearchInput,
    )

    class _Boom:
        def select_providers(self, names=None):
            del names
            return []

        async def search(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError(
                "upstream fail api_key=LEAK AIzaSySECRETKEY1234567890123456789012"
            )

    bus = AgentEventBus()
    failures: list[ResearchProviderFailureEvent] = []
    bus.subscribe(ResearchProviderFailureEvent, failures.append)
    tool = ResearchFederatedSearchTool(
        _Boom(),  # type: ignore[arg-type]
        ResearchContext(),
        event_bus=bus,
    )
    with pytest.raises(ToolInvocationError) as ei:
        await tool.acall(ResearchSearchInput(query="q"))
    msg = str(ei.value)
    assert "LEAK" not in msg
    assert "AIzaSy" not in msg
    assert failures
    detail = failures[0].detail
    assert "LEAK" not in detail
    assert "AIzaSy" not in detail


@pytest.mark.asyncio
async def test_acquire_ingest_oserror_scrubs_exception_text():
    """Acquire OSError path must scrub api_key= and Google key shapes."""

    class _BoomRouter:
        async def acquire(self, *args, **kwargs):
            del args, kwargs
            raise OSError(
                "fetch failed api_key=LEAK AIzaSySECRETKEY1234567890123456789012"
            )

    tool = ResearchAcquireIngestTool(
        _BoomRouter(),  # type: ignore[arg-type]
        ResearchMemoryStore(InMemoryVectorStore()),
        ResearchContext(),
        chunker=SemanticChunker(),
    )
    with pytest.raises(ToolInvocationError) as ei:
        await tool.acall(ResearchAcquireInput(url="https://example.com/page"))
    msg = str(ei.value)
    assert "LEAK" not in msg
    assert "AIzaSy" not in msg


@pytest.mark.asyncio
async def test_acquire_success_stores_canonical_url():
    """Stored/display URLs use canonicalize_url (valid, no secrets, no REDACTED)."""
    from fairlib.modules.security.url_policy import validate_url_syntax

    secret_url = "https://user:SECRETpass@example.com/page?api_key=LEAKKEY"
    expected = "https://example.com/page"
    ctx = ResearchContext()
    store = ResearchMemoryStore(InMemoryVectorStore())
    tool = ResearchAcquireIngestTool(
        ContentAcquisitionRouter([InlineProviderContent()]),
        store,
        ctx,
        chunker=SemanticChunker(),
    )
    out = await tool.acall(
        ResearchAcquireInput(
            url=secret_url,
            raw_content="Acquired page body with enough text to chunk.",
        )
    )
    assert expected in out.result
    assert "SECRETpass" not in out.result
    assert "LEAKKEY" not in out.result
    assert "[REDACTED]" not in out.result
    assert ctx.acquired_sources
    assert ctx.acquired_sources[0]["url"] == expected
    validate_url_syntax(ctx.acquired_sources[0]["url"])
    doc = next(iter(store.vector_store.documents.values()))
    assert doc.metadata.get("url") == expected
    assert doc.metadata.get("source") == expected
    assert "[REDACTED]" not in doc.metadata.get("url", "")
    validate_url_syntax(doc.metadata["url"])


@pytest.mark.asyncio
async def test_acquire_indexes_final_redirect_url():
    """Same-host redirect final URL must be stored for citation/dedup/domain."""
    from fairlib.modules.research.content_acquisition import AcquiredDocument

    seed = "https://example.com/seed"
    landed = "https://example.com/landed"
    ctx = ResearchContext()
    store = ResearchMemoryStore(InMemoryVectorStore())

    class _RedirectRouter:
        async def acquire(self, url, **kwargs):
            del kwargs
            assert url == seed
            return AcquiredDocument(
                url=landed,
                markdown="Redirected page body with enough text to chunk into docs.",
                acquisition_provider="crawl4ai",
                title="Landed",
            )

    tool = ResearchAcquireIngestTool(
        _RedirectRouter(),  # type: ignore[arg-type]
        store,
        ctx,
        chunker=SemanticChunker(),
    )
    out = await tool.acall(ResearchAcquireInput(url=seed))
    assert landed in out.result
    assert ctx.acquired_sources
    assert ctx.acquired_sources[0]["url"] == landed
    assert "example.com" in ctx.domain_counts
    doc = next(iter(store.vector_store.documents.values()))
    assert doc.metadata.get("url") == landed
    assert doc.metadata.get("source") == landed
    assert ctx.network_requests == 1


@pytest.mark.asyncio
async def test_acquire_counts_network_provider_not_inline():
    """Oversized/present inline that failovers to a network provider must count."""
    from fairlib.modules.research.content_acquisition import AcquiredDocument

    ctx = ResearchContext()
    store = ResearchMemoryStore(InMemoryVectorStore())

    class _NetRouter:
        async def acquire(self, url, **kwargs):
            del url
            assert kwargs.get("raw_content")
            return AcquiredDocument(
                url="https://example.com/page",
                markdown="Network fetched body with enough text to index as a page.",
                acquisition_provider="firecrawl",
            )

    tool = ResearchAcquireIngestTool(
        _NetRouter(),  # type: ignore[arg-type]
        store,
        ctx,
        chunker=SemanticChunker(),
    )
    await tool.acall(
        ResearchAcquireInput(
            url="https://example.com/page",
            raw_content="x" * 50,
        )
    )
    assert ctx.network_requests == 1

    ctx2 = ResearchContext()
    inline = ResearchAcquireIngestTool(
        ContentAcquisitionRouter([InlineProviderContent()]),
        ResearchMemoryStore(InMemoryVectorStore()),
        ctx2,
        chunker=SemanticChunker(),
    )
    await inline.acall(
        ResearchAcquireInput(
            url="https://example.com/ok",
            raw_content="Inline page body with enough text to chunk into the store.",
        )
    )
    assert ctx2.network_requests == 0


@pytest.mark.asyncio
async def test_retrieve_skips_documents_from_other_runs():
    """Retrieve must not surface chunks stamped for a different research run."""
    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document(
                page_content="alpha unique token corpus from the first query",
                metadata={
                    "source": "https://a.example/x",
                    "url": "https://a.example/x",
                    "run_id": "run-a",
                    "chunk_id": "c1",
                },
            ),
            Document(
                page_content="beta unique token corpus from the second query",
                metadata={
                    "source": "https://b.example/y",
                    "url": "https://b.example/y",
                    "run_id": "run-b",
                    "chunk_id": "c2",
                },
            ),
        ]
    )
    ctx = ResearchContext()
    ctx.run_id = "run-b"
    ctx.plan = ResearchPlan(original_query="beta unique token")
    tool = ResearchRetrieveEvidenceTool(SimpleRetriever(store), ctx)
    await tool.acall(ResearchRetrieveInput(query="beta unique token"))
    urls = [item.source_url for item in ctx.evidence]
    assert "https://b.example/y" in urls
    assert "https://a.example/x" not in urls


@pytest.mark.asyncio
async def test_overlapping_url_skip_does_not_admit_foreign_run():
    """Acquired URL must not pull in a chunk stamped for another run."""
    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document(
                page_content="shared page body with enough text to retrieve",
                metadata={
                    "source": "https://example.com/shared",
                    "url": "https://example.com/shared",
                    "run_id": "run-a",
                    "chunk_id": "old",
                },
            )
        ]
    )
    memory = ResearchMemoryStore(store)
    memory.mark_indexed(
        "https://example.com/shared",
        "shared page body with enough text to retrieve",
    )
    ctx = ResearchContext()
    ctx.run_id = "run-b"
    ctx.plan = ResearchPlan(original_query="shared page")
    acquire = ResearchAcquireIngestTool(
        ContentAcquisitionRouter([InlineProviderContent()]),
        memory,
        ctx,
        chunker=SemanticChunker(),
    )
    out = await acquire.acall(
        ResearchAcquireInput(
            url="https://example.com/shared",
            raw_content="shared page body with enough text to retrieve",
        )
    )
    assert "skipped duplicate" in out.result
    tool = ResearchRetrieveEvidenceTool(SimpleRetriever(store), ctx)
    await tool.acall(ResearchRetrieveInput(query="shared page"))
    urls = [item.source_url for item in ctx.evidence]
    assert "https://example.com/shared" not in urls


@pytest.mark.asyncio
async def test_unstamped_acquired_url_is_visible_to_current_run():
    """Docs without run_id may be admitted when the URL is on the allowlist."""
    store = InMemoryVectorStore()
    store.add_documents(
        [
            Document(
                page_content="shared page body with enough text to retrieve",
                metadata={
                    "source": "https://example.com/shared",
                    "url": "https://example.com/shared",
                    "chunk_id": "legacy",
                },
            )
        ]
    )
    ctx = ResearchContext()
    ctx.run_id = "run-b"
    ctx.acquired_sources = [{"url": "https://example.com/shared", "provider": "inline"}]
    ctx.plan = ResearchPlan(original_query="shared page")
    tool = ResearchRetrieveEvidenceTool(SimpleRetriever(store), ctx)
    await tool.acall(ResearchRetrieveInput(query="shared page"))
    urls = [item.source_url for item in ctx.evidence]
    assert "https://example.com/shared" in urls


@pytest.mark.asyncio
async def test_retrieve_filters_by_run_id_when_store_is_crowded():
    """Foreign top-k hits must not starve the current run's own chunks."""
    store = InMemoryVectorStore()
    docs = [
        Document(
            page_content=f"old foreign chunk {i} unique token corpus padding",
            metadata={
                "source": f"https://old.example/{i}",
                "url": f"https://old.example/{i}",
                "run_id": "run-a",
                "chunk_id": f"old-{i}",
            },
        )
        for i in range(60)
    ]
    docs.append(
        Document(
            page_content="new run unique token corpus padding for retrieve",
            metadata={
                "source": "https://new.example/1",
                "url": "https://new.example/1",
                "run_id": "run-b",
                "chunk_id": "new-1",
            },
        )
    )
    store.add_documents(docs)
    ctx = ResearchContext()
    ctx.run_id = "run-b"
    ctx.plan = ResearchPlan(original_query="unique token")
    tool = ResearchRetrieveEvidenceTool(SimpleRetriever(store), ctx)
    await tool.acall(ResearchRetrieveInput(query="unique token"))
    urls = [item.source_url for item in ctx.evidence]
    assert "https://new.example/1" in urls


@pytest.mark.asyncio
async def test_duplicate_skip_counts_once_against_acquired_sources():
    ctx = ResearchContext()
    store = ResearchMemoryStore(InMemoryVectorStore())
    store.mark_indexed("https://example.com/a", "body")
    tool = ResearchAcquireIngestTool(
        ContentAcquisitionRouter([InlineProviderContent()]),
        store,
        ctx,
        chunker=SemanticChunker(),
    )
    for _ in range(3):
        out = await tool.acall(
            ResearchAcquireInput(
                url="https://example.com/a",
                raw_content="body",
            )
        )
        assert "skipped duplicate" in out.result
    assert len(ctx.acquired_sources) == 1
    assert ctx.pages_acquired == 0


def test_docs_to_evidence_drops_non_numeric_quality():
    plan = ResearchPlan(original_query="q")
    doc = Document(
        "text about the query with enough body",
        {"url": "https://a.example", "quality": {"relevance": [], "total": "x"}},
    )
    items = docs_to_evidence([doc], plan, EvidenceGrader())
    assert items[0].relevance_score == 0.0
    assert items[0].source_quality_score == 0.0


def test_action_tools_sources_do_not_import_research():
    from pathlib import Path

    root = (
        Path(__file__).resolve().parents[3] / "fairlib" / "modules" / "action" / "tools"
    )
    hits = [
        str(path.relative_to(root.parents[3]))
        for path in root.rglob("*.py")
        if "fairlib.modules.research" in path.read_text()
    ]
    assert hits == []


@pytest.mark.asyncio
async def test_failed_network_acquire_counts_as_request():
    from fairlib.core.errors import ToolInvocationError

    class _Fail:
        last_network_attempts = 1

        async def acquire(self, url, **kwargs):
            raise ToolInvocationError("firecrawl down", tool_name="firecrawl")

    ctx = ResearchContext()
    tool = ResearchAcquireIngestTool(
        _Fail(),  # type: ignore[arg-type]
        ResearchMemoryStore(InMemoryVectorStore()),
        ctx,
        chunker=SemanticChunker(),
    )
    with pytest.raises(ToolInvocationError):
        await tool.acall(ResearchAcquireInput(url="https://example.com/a"))
    assert ctx.network_requests == 1
