"""Regression tests for research event wiring, scrubbing, and retrieval merge."""

from __future__ import annotations

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.query_planner import ResearchPlan, ResearchQueryPlanner
from fairlib.modules.research.research_tools import (
    ResearchAcquireIngestTool,
    ResearchAcquireInput,
    ResearchRetrieveEvidenceTool,
    ResearchRetrieveInput,
)
from fairlib.modules.research.workflow_planner import ResearchWorkflowPlanner
from fairlib.utils.chunking import HierarchicalChunker


def test_workflow_planner_bind_event_bus_stores_bus():
    """bind_event_bus must store the bus (not AbstractPlanner no-op)."""
    ctx = ResearchContext()
    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))
    bus = AgentEventBus()
    planner.bind_event_bus(bus)
    assert getattr(planner, "_event_bus", None) is bus


def test_scrub_provider_text_redacts_header_and_bearer():
    """Header Api-Key / Bearer / api_key: forms must be redacted."""
    from fairlib.core.limits import scrub_provider_text

    class E(Exception):
        pass

    assert "SECRETKEY123" not in scrub_provider_text(E("X-Goog-Api-Key: SECRETKEY123"))
    assert "sk-SECRET" not in scrub_provider_text(E("Authorization: Bearer sk-SECRET"))
    assert "sk-leaked" not in scrub_provider_text(E("api_key: sk-leaked"))
    scrubbed = scrub_provider_text(E("Authorization: Bearer sk-SECRET"))
    assert "REDACTED" in scrubbed


def test_scrub_provider_text_redacts_dict_repr_and_path_keys():
    """Dict-repr header dumps and /keys/ path segments must be redacted."""
    from fairlib.core.limits import scrub_provider_text

    class E(Exception):
        pass

    dump = (
        "headers={'X-Goog-Api-Key': 'SEC_HDR', 'x-api-key': 'SEC_XAPI', "
        '"Authorization": "Bearer SEC_BEARER"}'
    )
    scrubbed = scrub_provider_text(E(dump))
    assert "SEC_HDR" not in scrubbed
    assert "SEC_XAPI" not in scrubbed
    assert "SEC_BEARER" not in scrubbed
    assert "REDACTED" in scrubbed
    path_scrubbed = scrub_provider_text(E("/v1/keys/SEC_PATHKEY/foo"))
    assert "SEC_PATHKEY" not in path_scrubbed
    assert "/keys/[REDACTED]" in path_scrubbed
    bare = scrub_provider_text(E("token exchange failed: bearer bare-secret-99"))
    assert "bare-secret-99" not in bare
    aws = scrub_provider_text("failed AKIAIOSFODNN7EXAMPLE")
    assert "AKIAIOSFODNN7EXAMPLE" not in aws
    assert "REDACTED" in aws


def test_qdrant_embedder_valueerror_not_wrapped_as_qdrant_client_error(monkeypatch):
    """Embedder ValueError must not be labeled Qdrant client error."""
    import enum
    import sys
    import types

    from fairlib.modules.memory.vector_qdrant import QdrantVectorStore

    class _BadEmbedder:
        def embed_query(self, text: str) -> list[float]:
            raise ValueError("bad embedding dim")

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(t) for t in texts]

    http_exc = types.ModuleType("qdrant_client.http.exceptions")

    class ApiException(Exception):
        pass

    http_exc.ApiException = ApiException
    http_pkg = types.ModuleType("qdrant_client.http")
    http_pkg.exceptions = http_exc

    class _OkClient:
        def __init__(self, *args, **kwargs):
            pass

        def collection_exists(self, name):
            del name
            return True

    fake_mod = types.ModuleType("qdrant_client")
    fake_mod.QdrantClient = _OkClient
    models = types.ModuleType("qdrant_client.models")

    class _Distance(enum.Enum):
        COSINE = "Cosine"

    class _Modifier(enum.Enum):
        IDF = "idf"

    models.Distance = _Distance
    models.Modifier = _Modifier
    models.SparseVectorParams = lambda **kw: kw
    models.VectorParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_mod)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", models)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", http_pkg)
    monkeypatch.setitem(sys.modules, "qdrant_client.http.exceptions", http_exc)

    with pytest.raises(ValueError, match="bad embedding dim"):
        QdrantVectorStore(_BadEmbedder(), url="http://localhost:6333")


@pytest.mark.asyncio
async def test_retrieve_merges_evidence_by_chunk_id():
    """Retrieve must merge by chunk_id, not wipe prior evidence."""

    class _PhaseRetriever:
        def __init__(self):
            self.calls = 0

        async def aretrieve(self, query, top_k=10, **kwargs):
            del query, top_k, kwargs
            self.calls += 1
            if self.calls == 1:
                return [
                    Document(
                        "Hybrid retrieval helps exact identifiers with BM25.",
                        {
                            "chunk_id": "old-a",
                            "url": "https://example.com/a",
                            "title": "A",
                            "quality": {"relevance": 0.5, "total": 1.0},
                        },
                    )
                ]
            if self.calls == 2:
                # Disjoint top-k: prior old-a must survive the wipe.
                return [
                    Document(
                        "Sparse signals recover rare tokens in agentic rag.",
                        {
                            "chunk_id": "new-b",
                            "url": "https://example.com/b",
                            "title": "B",
                            "quality": {"relevance": 0.9, "total": 2.0},
                        },
                    )
                ]
            # Same id with higher quality/score replaces the prior copy.
            return [
                Document(
                    "Hybrid retrieval helps exact identifiers with BM25 upgraded.",
                    {
                        "chunk_id": "old-a",
                        "url": "https://example.com/a",
                        "title": "A",
                        "quality": {"relevance": 0.99, "total": 5.0},
                    },
                )
            ]

    ctx = ResearchContext()
    ctx.plan = ResearchPlan(
        original_query="hybrid retrieval",
        sub_questions=["hybrid retrieval identifiers", "sparse signals tokens"],
    )
    tool = ResearchRetrieveEvidenceTool(_PhaseRetriever(), ctx)  # type: ignore[arg-type]
    await tool.acall(ResearchRetrieveInput(query="hybrid retrieval"))
    assert {e.chunk_id for e in ctx.evidence} == {"old-a"}
    first = {e.chunk_id: e for e in ctx.evidence}["old-a"]
    await tool.acall(ResearchRetrieveInput(query="hybrid retrieval"))
    assert {e.chunk_id for e in ctx.evidence} == {"old-a", "new-b"}
    await tool.acall(ResearchRetrieveInput(query="hybrid retrieval"))
    by_id = {e.chunk_id: e for e in ctx.evidence}
    assert set(by_id) == {"old-a", "new-b"}
    assert by_id["old-a"].relevance_score >= first.relevance_score
    assert "upgraded" in by_id["old-a"].text


@pytest.mark.asyncio
async def test_acquire_empty_chunks_does_not_burn_dedupe():
    """Empty chunker output must not mark_indexed / burn budget."""
    from fairlib.modules.research.content_acquisition import (
        ContentAcquisitionRouter,
        InlineProviderContent,
    )

    router = ContentAcquisitionRouter([InlineProviderContent()])
    store = ResearchMemoryStore(InMemoryVectorStore())
    ctx = ResearchContext()
    tool = ResearchAcquireIngestTool(
        router,
        store,
        ctx,
        chunker=HierarchicalChunker(),
    )
    url = "https://example.com/heading-only"
    out = await tool.acall(
        ResearchAcquireInput(
            url=url,
            raw_content="# Only Heading\n",
            title="Only Heading",
        )
    )
    assert (
        "0" in out.result.lower()
        or "skip" in out.result.lower()
        or "empty" in out.result.lower()
    )
    assert ctx.pages_acquired == 0
    assert ctx.acquired_sources == []
    assert store.should_index(url, "# Only Heading\n") is True


@pytest.mark.asyncio
async def test_llm_plan_string_list_fields_not_character_split():
    """LLM JSON string list fields must stay one entry, not character-split."""
    import json

    from fairlib.core.message import Message

    class _StringListLLM:
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            payload = {
                "sub_questions": "What is known about topic?",
                "search_queries": "topic latest research",
                "required_evidence": "primary source citation",
                "preferred_source_types": "academic",
                "freshness_required": False,
                "primary_source_required": False,
                "academic_required": True,
                "exact_identifier_query": False,
            }
            return Message(role="assistant", content=json.dumps(payload))

    plan = await ResearchQueryPlanner(_StringListLLM()).plan(  # type: ignore[arg-type]
        "topic"
    )
    assert plan.search_queries == ["topic latest research"]
    assert plan.sub_questions == ["What is known about topic?"]
    assert plan.required_evidence == ["primary source citation"]
    assert plan.preferred_source_types == ["academic"]
    assert all(len(q) > 1 for q in plan.search_queries)


@pytest.mark.asyncio
async def test_llm_plan_string_false_is_not_true():
    """JSON string 'false' must not become True via bool()."""
    import json

    from fairlib.core.message import Message

    class _FalseStringLLM:
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            payload = {
                "sub_questions": ["q"],
                "search_queries": ["q"],
                "required_evidence": ["e"],
                "preferred_source_types": ["academic"],
                "freshness_required": "false",
                "primary_source_required": "false",
                "academic_required": "true",
                "exact_identifier_query": "false",
            }
            return Message(role="assistant", content=json.dumps(payload))

    plan = await ResearchQueryPlanner(_FalseStringLLM()).plan(  # type: ignore[arg-type]
        "topic"
    )
    assert plan.freshness_required is False
    assert plan.primary_source_required is False
    assert plan.academic_required is True
    assert plan.exact_identifier_query is False


@pytest.mark.asyncio
async def test_llm_plan_bad_list_types_fall_back_to_heuristic():
    """Non-list, non-str list fields fall back to heuristic plan values."""
    import json

    from fairlib.core.message import Message

    class _BadTypesLLM:
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            payload = {
                "sub_questions": 123,
                "search_queries": {"q": "x"},
                "required_evidence": None,
                "preferred_source_types": True,
                "freshness_required": False,
                "primary_source_required": False,
                "academic_required": False,
                "exact_identifier_query": False,
            }
            return Message(role="assistant", content=json.dumps(payload))

    query = "agentic RAG benchmarks"
    planner = ResearchQueryPlanner(_BadTypesLLM())  # type: ignore[arg-type]
    plan = await planner.plan(query)
    heuristic = planner._plan_heuristic(query, freshness_required=False)
    assert plan.search_queries == heuristic.search_queries
    assert plan.sub_questions == heuristic.sub_questions
    assert plan.required_evidence == heuristic.required_evidence
    assert plan.preferred_source_types == heuristic.preferred_source_types


@pytest.mark.asyncio
async def test_failed_retrieve_emits_provider_failure_event():
    """A failed retrieve stop must emit the same provider-failure event as search."""
    from fairlib.core.events import ResearchProviderFailureEvent
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier

    ctx = ResearchContext()
    bus = AgentEventBus()
    captured: list[ResearchProviderFailureEvent] = []
    bus.subscribe(ResearchProviderFailureEvent, captured.append)
    verifier = ResearchGapActionVerifier(ctx, event_bus=bus)
    await verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="retrieve failed redis://user:SECRET@cache/0",
            succeeded=False,
        )
    )
    assert ctx.stop_reason == "PROVIDER_FAILURE"
    assert len(captured) == 1
    assert captured[0].tool_name == "research_retrieve_evidence"
    assert "SECRET" not in captured[0].detail


@pytest.mark.asyncio
async def test_acquire_tool_emits_provider_failure_event():
    """Acquire ToolInvocationError must emit ResearchProviderFailureEvent."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.core.events import ResearchProviderFailureEvent
    from fairlib.modules.research.research_tools import (
        ResearchAcquireIngestTool,
        ResearchAcquireInput,
    )
    from fairlib.utils.chunking import SemanticChunker

    class _BoomAcquire:
        last_network_attempts = 1

        async def acquire(self, url, **kwargs):
            del url, kwargs
            raise ToolInvocationError(
                "All providers failed: https://x.example/?api_key=SECRET99",
                tool_name="research_acquire_ingest",
            )

    ctx = ResearchContext()
    bus = AgentEventBus()
    captured: list[ResearchProviderFailureEvent] = []
    bus.subscribe(ResearchProviderFailureEvent, captured.append)
    tool = ResearchAcquireIngestTool(
        _BoomAcquire(),  # type: ignore[arg-type]
        ResearchMemoryStore(InMemoryVectorStore()),
        ctx,
        chunker=SemanticChunker(),
        event_bus=bus,
    )
    with pytest.raises(ToolInvocationError):
        await tool.acall(
            ResearchAcquireInput(url="https://example.com/page", raw_content=None)
        )
    assert len(captured) == 1
    assert captured[0].tool_name == "research_acquire_ingest"
    assert "SECRET99" not in captured[0].detail
    # Single-URL fail must not force a terminal stop_reason by itself.
    assert ctx.stop_reason != "PROVIDER_FAILURE"


@pytest.mark.asyncio
async def test_acquire_tool_emits_provider_failure_on_oserror():
    """OSError/Timeout on acquire must emit ResearchProviderFailureEvent."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.core.events import ResearchProviderFailureEvent
    from fairlib.modules.research.research_tools import (
        ResearchAcquireIngestTool,
        ResearchAcquireInput,
    )
    from fairlib.utils.chunking import SemanticChunker

    class _BoomAcquire:
        last_network_attempts = 1

        async def acquire(self, url, **kwargs):
            del url, kwargs
            raise OSError("connection reset")

    ctx = ResearchContext()
    bus = AgentEventBus()
    captured: list[ResearchProviderFailureEvent] = []
    bus.subscribe(ResearchProviderFailureEvent, captured.append)
    tool = ResearchAcquireIngestTool(
        _BoomAcquire(),  # type: ignore[arg-type]
        ResearchMemoryStore(InMemoryVectorStore()),
        ctx,
        chunker=SemanticChunker(),
        event_bus=bus,
    )
    with pytest.raises(ToolInvocationError):
        await tool.acall(
            ResearchAcquireInput(url="https://example.com/page", raw_content=None)
        )
    assert len(captured) == 1
    assert captured[0].tool_name == "research_acquire_ingest"
