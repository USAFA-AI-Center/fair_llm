"""Regression tests for research loop budget, sync paths, ingest, and errors."""

from __future__ import annotations

import asyncio

import pytest

from fairlib.core.types import Document
from fairlib.modules.memory.reranker import IdentityReranker
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.memory.web_ingest import WebRAGIngestor
from fairlib.modules.research.agent_factory import _combined_egress
from fairlib.modules.research.content_acquisition import ContentAcquisitionRouter
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.federated_search import FederatedSearchResult
from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier
from fairlib.modules.research.query_planner import ResearchPlan, ResearchQueryPlanner
from fairlib.modules.research.workflow_planner import ResearchWorkflowPlanner
from fairlib.utils.chunking import SemanticChunker


class _BaseRetriever:
    def retrieve(self, query, top_k=5, **kwargs):
        return [
            Document("a", {"id": "1"}),
            Document("b", {"id": "2"}),
        ][:top_k]

    async def aretrieve(self, query, top_k=5, **kwargs):
        return self.retrieve(query, top_k=top_k, **kwargs)


@pytest.mark.asyncio
async def test_sync_rerank_and_plan_inside_running_loop():
    """Sync paths must not call run_until_complete."""
    retriever = CrossEncoderRerankingRetriever(
        _BaseRetriever(), reranker=IdentityReranker(), rerank_k=2
    )
    docs = retriever.retrieve("q", top_k=1)
    assert len(docs) == 1

    ctx = ResearchContext()
    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))
    step = planner.plan([], user_input="sync plan query")
    assert step is not None
    assert ctx.original_query == "sync plan query"


def test_page_budget_falls_through_to_retrieve():
    """Acquire page budget hits retrieve, not finalize."""
    ctx = ResearchContext(
        phase="acquire",
        original_query="q",
        pages_acquired=3,
        pending_acquire=[
            FederatedSearchResult(
                title="t",
                url="https://example.com/x",
                snippet="s",
                raw_content="body",
                source_provider="tavily",
            )
        ],
        acquire_index=0,
        acquired_sources=[{"url": "https://example.com/prior"}],
    )
    planner = ResearchWorkflowPlanner(
        ctx, ResearchQueryPlanner(None), max_total_pages=3
    )
    step = planner._next_step()
    assert ctx.phase == "gap_check"
    assert step.actions[0].tool_name == "research_retrieve_evidence"


def test_acquire_tool_input_scrubs_url_secrets():
    """Acquire URL must drop secrets and still pass validate_url_syntax."""
    from fairlib.modules.security.url_policy import validate_url_syntax

    secret_url = "https://user:SECRETpass@example.com/x?api_key=LEAKKEY"
    ctx = ResearchContext(
        phase="acquire",
        original_query="q",
        pending_acquire=[
            FederatedSearchResult(
                title="t",
                url=secret_url,
                snippet="s",
                raw_content="inline body",
                source_provider="tavily",
            )
        ],
        acquire_index=0,
    )
    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))
    step = planner._next_step()
    assert step.actions[0].tool_name == "research_acquire_ingest"
    tool_input = step.actions[0].tool_input
    assert "SECRETpass" not in tool_input.url
    assert "LEAKKEY" not in tool_input.url
    assert "[REDACTED]" not in tool_input.url
    validate_url_syntax(tool_input.url)
    assert "SECRETpass" not in step.thought.text
    assert "LEAKKEY" not in step.thought.text


def test_drain_pending_searches_before_retrieve():
    """After acquire batch, more pending searches run before retrieve."""
    ctx = ResearchContext(
        phase="acquire",
        original_query="q",
        pending_search_queries=["q2"],
        pending_acquire=[],
        acquire_index=0,
        search_queries_run=["q1"],
    )
    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))
    step = planner._next_step()
    assert step.actions[0].tool_name == "research_federated_search"
    assert step.actions[0].tool_input.query == "q2"


@pytest.mark.asyncio
async def test_gap_followups_prepended():
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.gap_analysis import ResearchGapReport

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["planned"],
            required_evidence=["e"],
        ),
        pending_search_queries=["leftover-plan"],
        search_queries_run=["planned"],
        iteration=1,
        evidence=[],
    )

    class _Gap:
        def analyze(self, *args, **kwargs):
            return ResearchGapReport(
                evidence_sufficient=False,
                coverage=0.1,
                new_queries=["follow-up-a"],
                unsupported_questions=["e"],
                weak_questions=[],
                evidence_matrix={},
                stop_reason="NEED_MORE",
            )

    verifier = ResearchGapActionVerifier(ctx, _Gap(), max_iterations=4)
    result = await verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )
    assert not result.passed
    assert ctx.pending_search_queries[0] == "follow-up-a"
    assert "leftover-plan" in ctx.pending_search_queries


@pytest.mark.asyncio
async def test_gap_continue_keeps_string_stop_reason():
    """Gap follow-up scheduling must leave stop_reason a non-None str.

    Trigger: analyzer returns new_queries with stop_reason=None.
    Expected: after continue, stop_reason is str; DeepResearchReport builds.
    """
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.evidence_grader import EvidenceGrade, EvidenceItem
    from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
    from fairlib.modules.research.models import DeepResearchReport

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            sub_questions=["What is known about: q?"],
            required_evidence=["What is known about: q?"],
            search_queries=["q"],
        ),
        search_queries_run=["q"],
        iteration=1,
        phase="gap_check",
        evidence=[
            EvidenceItem(
                text="unrelated fluff about cats and dogs only",
                source_url="https://example.com",
                chunk_id="c1",
                grade=EvidenceGrade.IRRELEVANT,
            )
        ],
    )
    await ResearchGapActionVerifier(
        ctx, ResearchGapAnalyzer(), max_iterations=4
    ).averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )
    assert isinstance(ctx.stop_reason, str)
    assert ctx.stop_reason
    assert ctx.phase == "search"

    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))
    ctx.phase = "retrieve"
    planner._next_step()
    step = planner.plan([])
    from fairlib.core.message import FinalAnswer

    assert isinstance(step, FinalAnswer)
    assert isinstance(ctx.stop_reason, str)
    assert ctx.stop_reason
    report = DeepResearchReport(query="q", stop_reason=ctx.stop_reason)
    assert report.stop_reason == ctx.stop_reason


def test_context_resets_on_new_user_input():
    ctx = ResearchContext(
        pages_acquired=9,
        network_requests=9,
        search_queries_run=["old"],
        stop_reason="BUDGET_EXHAUSTED",
        freshness_required=True,
    )
    planner = ResearchWorkflowPlanner(
        ctx, ResearchQueryPlanner(None), max_search_queries=12
    )
    planner.plan([], user_input="fresh question")
    assert ctx.pages_acquired == 0
    assert ctx.network_requests == 0
    assert ctx.search_queries_run == []
    assert ctx.freshness_required is True
    assert ctx.original_query == "fresh question"
    assert ctx.phase == "search"


def test_indexed_sources_only_after_add_succeeds(monkeypatch):
    class _FailStore(InMemoryVectorStore):
        def add_documents(self, documents):
            raise RuntimeError("disk full")

    class _Searcher:
        def search_results(self, query, **kwargs):
            return [
                {
                    "title": "t",
                    "url": "https://example.com/a",
                    "raw_content": "enough text to chunk into a document body here",
                    "source_provider": "tavily",
                }
            ]

    # Ingest validates via url_policy.validate_fetch_egress.
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_egress",
        lambda url, tool_name=None, security_manager=None: ("example.com", 443),
    )
    report = asyncio.run(
        WebRAGIngestor(_Searcher(), _FailStore(), chunker=SemanticChunker()).aingest(
            "q"
        )
    )
    assert report.indexed_sources == 0
    assert report.indexed_chunks == 0
    assert report.failures


def test_tavily_error_body_bounded():
    from fairlib.modules.action.tools.builtin_tools.web_searcher import (
        TavilySearchProvider,
    )

    provider = TavilySearchProvider(api_key="k")
    huge = "x" * 3_000_000

    class _Resp:
        status_code = 500
        text = huge

        def json(self):
            raise ValueError("not json")

    class _Session:
        def post(self, *args, **kwargs):
            return _Resp()

    provider.session = _Session()
    with provider._session_lock:
        pass
    from fairlib.core.errors import ToolInvocationError

    with pytest.raises(ToolInvocationError) as ei:
        provider.search("q")
    assert len(str(ei.value)) < 2000


def test_tavily_and_exa_json_error_bodies_bounded():
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.action.tools.builtin_tools.web_searcher import (
        ExaSearchProvider,
        TavilySearchProvider,
    )

    class _TavilyResp:
        status_code = 500
        text = "{}"

        def json(self):
            return {"detail": "d" * 3_000_000}

    class _ExaResp:
        status_code = 500
        text = "{}"

        def json(self):
            return {"error": {"msg": "e" * 3_000_000}}

    tavily = TavilySearchProvider(api_key="k")
    tavily.session = type("S", (), {"post": lambda self, *a, **k: _TavilyResp()})()
    with pytest.raises(ToolInvocationError) as ti:
        tavily.search("q")
    assert len(str(ti.value)) < 2000

    exa = ExaSearchProvider(api_key="k")
    exa.session = type("S", (), {"post": lambda self, *a, **k: _ExaResp()})()
    with pytest.raises(ToolInvocationError) as ei:
        exa.search("q")
    assert len(str(ei.value)) < 2000


def test_tavily_json_detail_scrubs_api_key():
    """Dict detail echoing an API key must not appear in the raised message."""
    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.action.tools.builtin_tools.web_searcher import (
        TavilySearchProvider,
    )

    class _Resp:
        status_code = 500
        text = "{}"

        def json(self):
            return {"detail": {"X-Goog-Api-Key": "SECRETKEY123"}}

    tavily = TavilySearchProvider(api_key="k")
    tavily.session = type("S", (), {"post": lambda self, *a, **k: _Resp()})()
    with pytest.raises(ToolInvocationError) as ei:
        tavily.search("q")
    msg = str(ei.value)
    assert "SECRETKEY123" not in msg
    assert "REDACTED" in msg


def test_combined_egress_none_when_empty():
    class _Fed:
        providers = []

    router = ContentAcquisitionRouter([])
    assert _combined_egress(_Fed(), router) is None


def test_firecrawl_wraps_request_errors(monkeypatch):
    import requests

    from fairlib.core.errors import ToolInvocationError
    from fairlib.modules.research.content_acquisition import FirecrawlContentProvider

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    def boom(*args, **kwargs):
        raise requests.ConnectionError("down")

    class _Session:
        def post(self, *args, **kwargs):
            return boom()

        headers = {}

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="Firecrawl network error"):
        provider._scrape_sync("https://example.com/x")


def test_source_cap_skips_pending_searches_and_emits_once():
    """Source cap must retrieve once, not drain leftover plan queries."""
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ResearchBudgetExhaustedEvent

    bus = AgentEventBus()
    events: list = []
    bus.subscribe(ResearchBudgetExhaustedEvent, events.append)
    pending = [
        FederatedSearchResult(
            title=f"t{i}",
            url=f"https://example.com/{i}",
            snippet="s",
            raw_content="body",
            source_provider="tavily",
        )
        for i in range(4)
    ]
    ctx = ResearchContext(
        phase="acquire",
        original_query="q",
        pending_search_queries=["q2", "q3", "q4"],
        pending_acquire=pending,
        acquire_index=0,
        acquired_sources=[{"url": "https://example.com/prior"}],
        search_queries_run=["q1"],
        pages_acquired=1,
    )
    planner = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None), max_sources=1)
    planner.bind_event_bus(bus)
    step = planner._next_step()
    assert ctx.stop_reason == "BUDGET_EXHAUSTED"
    assert len(events) == 1
    assert step.actions[0].tool_name == "research_retrieve_evidence"
    assert ctx.pending_search_queries == ["q2", "q3", "q4"]
    ctx.phase = "acquire"
    step2 = planner._next_step()
    assert len(events) == 1
    assert step2.actions[0].tool_name == "research_retrieve_evidence"


@pytest.mark.asyncio
async def test_gap_verifier_failed_retrieve_not_completed():
    """Failed evidence retrieve must not finalize under default COMPLETED."""
    from fairlib.core.interfaces.action_verifier import VerificationContext

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["q"],
            required_evidence=["e"],
        ),
        phase="gap_check",
    )
    assert ctx.stop_reason == ""
    result = await ResearchGapActionVerifier(ctx, max_iterations=4).averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="retrieve failed",
            succeeded=False,
        )
    )
    assert result.passed
    assert ctx.stop_reason == "PROVIDER_FAILURE"
    assert ctx.phase == "finalize"


@pytest.mark.asyncio
async def test_gap_verifier_failed_retrieve_overrides_need_more():
    """Retrieve failure must not finalize under NEED_MORE_EVIDENCE."""
    from fairlib.core.interfaces.action_verifier import VerificationContext

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["q"],
            required_evidence=["e"],
        ),
        phase="gap_check",
        stop_reason="NEED_MORE_EVIDENCE",
    )
    result = await ResearchGapActionVerifier(ctx, max_iterations=4).averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="retrieve failed",
            succeeded=False,
        )
    )
    assert result.passed
    assert ctx.stop_reason == "PROVIDER_FAILURE"
    assert ctx.phase == "finalize"


@pytest.mark.asyncio
async def test_gap_verifier_keeps_budget_stop_sticky():
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.gap_analysis import ResearchGapReport

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["planned"],
            required_evidence=["e"],
        ),
        stop_reason="BUDGET_EXHAUSTED",
        iteration=1,
        evidence=[],
    )

    class _Gap:
        def analyze(self, *args, **kwargs):
            return ResearchGapReport(
                evidence_sufficient=False,
                coverage=0.1,
                new_queries=["follow-up"],
                unsupported_questions=["e"],
                weak_questions=[],
                evidence_matrix={},
                stop_reason="NO_NEW_EVIDENCE",
            )

    verifier = ResearchGapActionVerifier(ctx, _Gap(), max_iterations=4)
    result = await verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )
    assert result.passed
    assert ctx.stop_reason == "BUDGET_EXHAUSTED"
    assert ctx.phase == "finalize"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caps",
    [
        {"max_network_requests": 2},
        {"max_total_pages": 2},
        {"max_sources": 2},
    ],
)
async def test_acquire_caps_emit_budget_exhausted_once(caps):
    from fairlib.core.event_bus import AgentEventBus
    from fairlib.core.events import ResearchBudgetExhaustedEvent
    from fairlib.core.types import Document
    from fairlib.modules.memory.research_memory import ResearchMemoryStore
    from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.claim_support import LexicalClaimAssessor
    from fairlib.modules.research.content_acquisition import (
        ContentAcquisitionRouter,
        InlineProviderContent,
    )
    from tests.modules.mal.null_chat_model import NullChatModel

    class _Fed:
        def __init__(self):
            self.calls = 0
            self.providers = []
            self.network_egress = ()

        def select_providers(self, provider_names=None):
            return [self]

        async def search(self, query, **kwargs):
            self.calls += 1
            return [
                FederatedSearchResult(
                    title=f"t{self.calls}-a",
                    url=f"https://example.com/{self.calls}-a",
                    snippet="body",
                    raw_content="enough content for a page about the topic",
                    source_provider="tavily",
                    providers=["tavily"],
                    quality={"total": 10.0, "relevance": 5.0},
                ),
                FederatedSearchResult(
                    title=f"t{self.calls}-b",
                    url=f"https://example.com/{self.calls}-b",
                    snippet="body",
                    raw_content="enough content for a page about the topic",
                    source_provider="tavily",
                    providers=["tavily"],
                    quality={"total": 10.0, "relevance": 5.0},
                ),
            ]

    class _Ret:
        async def aretrieve(self, query, top_k=10, **kwargs):
            return [
                Document(
                    "content about topic",
                    {
                        "url": "https://example.com/1-a",
                        "chunk_id": "c1",
                        "title": "A",
                    },
                )
            ]

    bus = AgentEventBus()
    events: list = []
    bus.subscribe(ResearchBudgetExhaustedEvent, events.append)
    plan = ResearchPlan(
        original_query="topic",
        sub_questions=["q1", "q2", "q3"],
        search_queries=["q1", "q2", "q3", "q4", "q5"],
        required_evidence=["What is known about: topic?"],
    )
    planner = ResearchQueryPlanner(None)

    async def _fixed(query, freshness_required=False):
        return plan

    planner.plan = _fixed  # type: ignore[method-assign]
    runner = DeepResearchOrchestrator(
        _Fed(),
        ContentAcquisitionRouter([InlineProviderContent()]),
        ResearchMemoryStore(InMemoryVectorStore()),
        _Ret(),
        chunker=SemanticChunker(),
        planner=planner,
        llm=NullChatModel(),
        claim_assessor=LexicalClaimAssessor(),
        max_iterations=4,
        max_search_queries=12,
        events=bus,
        **caps,
    )
    report = await runner.run("topic")
    assert report.stop_reason == "BUDGET_EXHAUSTED"
    assert len(events) == 1


def test_already_run_pending_queries_do_not_recurse():
    ctx = ResearchContext(
        phase="search",
        search_queries_run=["q"],
        pending_search_queries=["q"] * 1500,
    )
    step = ResearchWorkflowPlanner(ctx, ResearchQueryPlanner(None))._next_step()
    assert step is not None
