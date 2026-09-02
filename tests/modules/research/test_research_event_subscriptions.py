"""Subscription coverage for research event producers wired via factories."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import (
    ResearchBudgetExhaustedEvent,
    ResearchClaimVerifiedEvent,
    ResearchDenseCandidatesEvent,
    ResearchGapDetectedEvent,
    ResearchIterationStartedEvent,
    ResearchProviderFailureEvent,
    ResearchRerankCompletedEvent,
    ResearchRRFCompletedEvent,
    ResearchSearchFusedEvent,
    ResearchSearchQueryIssuedEvent,
    ResearchSourceAcquiredEvent,
    ResearchSparseCandidatesEvent,
)
from fairlib.core.interfaces.action_verifier import VerificationContext
from fairlib.core.types import Document
from fairlib.modules.mal.null_chat_model import NullChatModel
from fairlib.modules.memory.reranker import IdentityReranker
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.memory.sparse_encoder import SparseTermEncoder
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.research.agent_factory import (
    DeepResearchOrchestrator,
    build_deep_research_agent,
)
from fairlib.modules.research.claim_support import (
    AnswerDraft,
    DraftClaim,
    LexicalClaimAssessor,
)
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    InlineProviderContent,
)
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.evidence_grader import EvidenceItem
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.gap_analysis import ResearchGapReport
from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier
from fairlib.modules.research.query_planner import ResearchPlan
from fairlib.modules.research.research_tools import (
    ResearchAcquireInput,
    ResearchSearchInput,
)
from fairlib.utils.chunking import SemanticChunker

_RESEARCH_EVENTS = (
    ResearchIterationStartedEvent,
    ResearchSourceAcquiredEvent,
    ResearchBudgetExhaustedEvent,
    ResearchProviderFailureEvent,
    ResearchSearchQueryIssuedEvent,
    ResearchSearchFusedEvent,
    ResearchDenseCandidatesEvent,
    ResearchSparseCandidatesEvent,
    ResearchRRFCompletedEvent,
    ResearchRerankCompletedEvent,
    ResearchClaimVerifiedEvent,
    ResearchGapDetectedEvent,
)


class _OkProvider:
    name = "stub"
    network_egress = ()

    def search(self, query: str, **kwargs: Any):
        del query, kwargs
        return [
            {
                "title": "t",
                "url": "https://example.com/a",
                "snippet": "s",
                "raw_content": "enough body text for indexing a research chunk here",
                "source_provider": "stub",
            }
        ]


class _FailProvider:
    name = "fail"
    network_egress = ()

    def search(self, query: str, **kwargs: Any):
        del query, kwargs
        raise RuntimeError("provider down")


class _BaseRetriever:
    def retrieve(self, query, top_k=5, **kwargs):
        del query, kwargs
        return [
            Document("alpha", {"id": "1"}),
            Document("beta", {"id": "2"}),
        ][:top_k]

    async def aretrieve(self, query, top_k=5, **kwargs):
        return self.retrieve(query, top_k=top_k, **kwargs)


class _FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _FakeQdrantClient:
    def __init__(self):
        self.points = []

    def collection_exists(self, name: str) -> bool:
        return True

    def upsert(self, *, collection_name: str, points: list) -> None:
        self.points.extend(points)

    def query_points(self, **kwargs):
        limit = kwargs.get("limit", 5)
        selected = self.points[:limit]
        return SimpleNamespace(
            points=[SimpleNamespace(id=p.id, payload=p.payload) for p in selected]
        )


@pytest.mark.asyncio
async def test_factory_wired_research_events_deliver_to_subscribers(monkeypatch):
    """Every Research*Event reaches a subscriber when producers use factory wiring."""
    bus = AgentEventBus()
    seen: dict[type, list] = {etype: [] for etype in _RESEARCH_EVENTS}
    for etype in _RESEARCH_EVENTS:
        bus.subscribe(etype, seen[etype].append)

    federated = FederatedSearch([_OkProvider()])
    acquisition = ContentAcquisitionRouter([InlineProviderContent()])
    memory = ResearchMemoryStore(InMemoryVectorStore())
    chunker = SemanticChunker()
    agent, _context = build_deep_research_agent(
        federated,
        acquisition,
        memory,
        _BaseRetriever(),
        chunker=chunker,
        llm=NullChatModel(),
        events=bus,
    )
    tools = agent.tool_executor.tool_registry.get_all_tools()

    await tools["research_federated_search"].acall(ResearchSearchInput(query="q1"))
    await tools["research_acquire_ingest"].acall(
        ResearchAcquireInput(
            url="https://example.com/a",
            raw_content="enough body text for indexing a research chunk here",
            search_query="q1",
        )
    )

    fail_tool = type(tools["research_federated_search"])(
        FederatedSearch([_FailProvider()]),
        ResearchContext(),
        event_bus=bus,
    )
    with pytest.raises(ToolInvocationError):
        await fail_tool.acall(ResearchSearchInput(query="boom"))

    class _Gap:
        def analyze(self, *args, **kwargs):
            return ResearchGapReport(
                evidence_sufficient=False,
                coverage=0.1,
                new_queries=["more"],
                unsupported_questions=["need"],
                weak_questions=[],
                evidence_matrix={},
                stop_reason="NEED_MORE",
            )

    gap_ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q1",
            search_queries=["q1"],
            required_evidence=["need"],
        ),
        iteration=1,
        evidence=[],
    )
    # Same ctor shape as build_deep_research_agent (event_bus=).
    gap_verifier = ResearchGapActionVerifier(
        gap_ctx, _Gap(), max_iterations=4, event_bus=bus
    )
    await gap_verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )

    budget_ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["q"],
            required_evidence=["e"],
        ),
        iteration=4,
        evidence=[],
    )
    budget_verifier = ResearchGapActionVerifier(
        budget_ctx, _Gap(), max_iterations=4, event_bus=bus
    )
    await budget_verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )

    pytest.importorskip("qdrant_client")
    from fairlib.modules.memory.vector_qdrant import QdrantVectorStore

    # Same ctor shape as build_research_stack (event_bus=).
    store = QdrantVectorStore(
        _FakeEmbedder(),
        client=_FakeQdrantClient(),
        sparse_encoder=SparseTermEncoder(),
        event_bus=bus,
    )
    store.add_documents(
        [
            Document(
                "agentic rag hybrid",
                {"url": "https://example.com/x", "chunk_id": "c1"},
            )
        ]
    )
    store.hybrid_search("agentic", dense_k=5, sparse_k=5, fused_k=5)

    retriever = CrossEncoderRerankingRetriever(
        _BaseRetriever(),
        reranker=IdentityReranker(),
        rerank_k=2,
        event_bus=bus,
    )
    retriever.retrieve("q", top_k=1)

    def _fake_build(*args, **kwargs):
        del args, kwargs
        ctx = ResearchContext(
            evidence=[
                EvidenceItem(
                    text="support text about hybrid retrieval",
                    source_url="https://example.com/a",
                    source_title="A",
                    relevance_score=1.0,
                    source_quality_score=1.0,
                    retrieved_by=["stub"],
                    chunk_id="c1",
                    supports_question=True,
                )
            ],
            iteration=1,
            stop_reason="COMPLETED",
        )

        class _Agent:
            async def arun(self, query: str):
                del query
                return None

        return _Agent(), ctx

    async def _draft(*args, **kwargs):
        del args, kwargs
        return AnswerDraft(
            claims=[DraftClaim(text="Hybrid retrieval helps.", evidence_ids=["c1"])],
            raw_answer="Hybrid retrieval helps.",
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _draft,
    )
    runner = DeepResearchOrchestrator(
        federated,
        acquisition,
        memory,
        _BaseRetriever(),
        chunker=chunker,
        llm=NullChatModel(),
        claim_assessor=LexicalClaimAssessor(),
        events=bus,
    )
    await runner.run("q1")

    missing = [etype.__name__ for etype, bucket in seen.items() if not bucket]
    assert not missing, f"undelivered research events: {missing}"
