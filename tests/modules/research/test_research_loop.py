"""Deterministic deep research loop scenarios."""

from __future__ import annotations

import pytest

from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.research.claim_support import (
    ClaimSupportStatus,
    assess_claim_support,
)
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    InlineProviderContent,
)
from fairlib.modules.research.evidence_grader import (
    EvidenceGrade,
    EvidenceGrader,
    EvidenceItem,
)
from fairlib.modules.research.federated_search import FederatedSearchResult
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
from fairlib.utils.chunking import SemanticChunker

_CHUNKER = SemanticChunker()
from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
from fairlib.modules.research.query_planner import ResearchPlan, ResearchQueryPlanner
from tests.modules.mal.null_chat_model import NullChatModel


class _FakeFederatedSearch:
    def __init__(
        self,
        batches: list[list[FederatedSearchResult]] | None = None,
        *,
        fail: bool = False,
        fail_exc: BaseException | None = None,
    ):
        self.batches = batches or []
        self.fail = fail
        self.fail_exc = fail_exc
        self.calls = 0
        self.providers = []
        self.network_egress = ()

    def select_providers(self, provider_names=None):
        return [self]

    async def search(self, query, **kwargs):
        self.calls += 1
        if self.fail_exc is not None:
            raise self.fail_exc
        if self.fail:
            raise RuntimeError("providers down")
        if not self.batches:
            return []
        return self.batches.pop(0)


class _FakeRetriever:
    def __init__(
        self,
        docs: list[Document] | None = None,
        *,
        batches: list[list[Document]] | None = None,
    ):
        self.docs = docs or []
        self.batches = batches or []
        self.calls = 0

    async def aretrieve(self, query, top_k=10, **kwargs):
        self.calls += 1
        if self.batches:
            batch = self.batches[min(self.calls - 1, len(self.batches) - 1)]
            return batch[:top_k]
        return self.docs[:top_k]


def _result(url: str, text: str, *, providers=None) -> FederatedSearchResult:
    return FederatedSearchResult(
        title="Doc",
        url=url,
        snippet=text[:120],
        raw_content=text,
        source_provider=(providers or ["tavily"])[0],
        providers=providers or ["tavily"],
        quality={"total": 10.0, "relevance": 5.0},
    )


def _orchestrator(
    *,
    federated: _FakeFederatedSearch,
    retriever: _FakeRetriever,
    max_iterations: int = 4,
    max_search_queries: int = 12,
    plan: ResearchPlan | None = None,
    llm=None,
) -> DeepResearchOrchestrator:
    planner = ResearchQueryPlanner(None)
    if plan is not None:

        async def _fixed_plan(query, freshness_required=False):
            return plan

        planner.plan = _fixed_plan  # type: ignore[method-assign]

    return DeepResearchOrchestrator(
        federated,
        ContentAcquisitionRouter([InlineProviderContent()]),
        ResearchMemoryStore(InMemoryVectorStore()),
        retriever,
        chunker=_CHUNKER,
        planner=planner,
        llm=llm or NullChatModel(),
        max_iterations=max_iterations,
        max_search_queries=max_search_queries,
        max_sources=40,
        max_total_pages=100,
        max_network_requests=100,
    )


@pytest.mark.asyncio
async def test_loop_sufficient_first_pass():
    text = (
        "Agentic RAG combines planning agents with retrieval augmented generation "
        "for grounded answers and tool use in multi-step workflows."
    )
    plan = ResearchPlan(
        original_query="agentic RAG",
        sub_questions=[
            "agentic retrieval planning",
            "retrieval augmented generation",
        ],
        search_queries=["agentic RAG"],
        required_evidence=[
            "agentic retrieval planning",
            "retrieval augmented generation",
        ],
    )
    federated = _FakeFederatedSearch([[_result("https://arxiv.org/agentic-rag", text)]])
    retriever = _FakeRetriever(
        [
            Document(
                text,
                {"url": "https://arxiv.org/agentic-rag", "quality": {"total": 10.0}},
            )
        ]
    )
    orch = _orchestrator(
        federated=federated,
        retriever=retriever,
        plan=plan,
        max_iterations=1,
    )
    report = await orch.run("agentic RAG approaches")
    assert report.stop_reason == "SYNTHESIS_EMPTY"
    assert report.sources_acquired >= 1
    assert report.evidence_items >= 1


@pytest.mark.asyncio
async def test_unverified_nonempty_draft_is_not_completed():
    from fairlib.core.message import Message
    from fairlib.modules.mal.usage_mapping import usage_from_local_counts

    class _HallucinatingChat(NullChatModel):
        def _empty_reply(self, messages):
            prompt = sum(self.estimate_token_count(m.content or "") for m in messages)
            return Message(
                role="assistant",
                content="Purple elephants invented quantum bowling yesterday.",
                usage=usage_from_local_counts(
                    prompt_tokens=prompt,
                    completion_tokens=8,
                    max_new_tokens=None,
                    model="null",
                ),
            )

    text = (
        "Agentic RAG combines planning agents with retrieval augmented generation "
        "for grounded answers and tool use in multi-step workflows."
    )
    plan = ResearchPlan(
        original_query="agentic RAG",
        sub_questions=[
            "agentic retrieval planning",
            "retrieval augmented generation",
        ],
        search_queries=["agentic RAG"],
        required_evidence=[
            "agentic retrieval planning",
            "retrieval augmented generation",
        ],
    )
    federated = _FakeFederatedSearch([[_result("https://arxiv.org/agentic-rag", text)]])
    retriever = _FakeRetriever(
        [
            Document(
                text,
                {"url": "https://arxiv.org/agentic-rag", "quality": {"total": 10.0}},
            )
        ]
    )
    orch = _orchestrator(
        federated=federated,
        retriever=retriever,
        plan=plan,
        max_iterations=1,
        llm=_HallucinatingChat(),
    )
    report = await orch.run("agentic RAG approaches")
    assert report.stop_reason == "SYNTHESIS_EMPTY"
    assert report.supported_claims == 0
    assert report.partially_supported_claims == 0


@pytest.mark.asyncio
async def test_loop_gap_iteration_adds_queries():
    weak_text = "Some tangential note about cooking recipes only."
    strong_text = (
        "Recent agentic RAG developments include planner-driven retrieval loops "
        "and hybrid dense sparse fusion for improved recall."
    )
    plan = ResearchPlan(
        original_query="agentic RAG",
        sub_questions=[
            "What is known about: agentic RAG?",
            "What recent developments exist?",
        ],
        search_queries=["agentic RAG"],
        required_evidence=[
            "What is known about: agentic RAG?",
            "What recent developments exist?",
        ],
    )
    federated = _FakeFederatedSearch(
        [
            [_result("https://noise.example/a", weak_text)],
            [
                _result(
                    "https://research.example/b",
                    strong_text,
                    providers=["tavily", "exa"],
                )
            ],
        ]
    )
    retriever = _FakeRetriever(
        batches=[
            [
                Document(
                    weak_text,
                    {"url": "https://noise.example/a", "quality": {"total": 1.0}},
                )
            ],
            [
                Document(
                    strong_text,
                    {"url": "https://research.example/b", "quality": {"total": 12.0}},
                )
            ],
        ]
    )
    orch = _orchestrator(
        federated=federated, retriever=retriever, plan=plan, max_iterations=3
    )
    report = await orch.run("agentic RAG")
    assert federated.calls >= 2
    assert report.iterations >= 2


@pytest.mark.asyncio
async def test_loop_convergence_stops_without_new_queries():
    plan = ResearchPlan(
        original_query="topic",
        sub_questions=["What is known about: topic?"],
        search_queries=["topic"],
        required_evidence=["What is known about: topic?"],
    )
    federated = _FakeFederatedSearch(
        [[_result("https://example.com/x", "unrelated content only")]]
    )
    retriever = _FakeRetriever([])
    orch = _orchestrator(
        federated=federated, retriever=retriever, plan=plan, max_iterations=4
    )
    report = await orch.run("topic")
    assert report.stop_reason in {"NO_NEW_EVIDENCE", "COMPLETED", "BUDGET_EXHAUSTED"}


@pytest.mark.asyncio
async def test_loop_budget_exhausted():
    plan = ResearchPlan(
        original_query="budget test",
        sub_questions=["q1", "q2", "q3"],
        search_queries=["q1", "q2", "q3", "q4", "q5"],
        required_evidence=["q1", "q2", "q3"],
    )
    federated = _FakeFederatedSearch(
        [[_result(f"https://example.com/{i}", f"content {i}") for i in range(3)]]
    )
    retriever = _FakeRetriever([Document("content", {"url": "https://example.com/0"})])
    orch = _orchestrator(
        federated=federated,
        retriever=retriever,
        plan=plan,
        max_iterations=10,
        max_search_queries=2,
    )
    report = await orch.run("budget test")
    assert report.stop_reason == "BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_loop_provider_failure():
    """Real FederatedSearch all-provider ConnectionError becomes PROVIDER_FAILURE."""
    from fairlib.modules.action.tools.builtin_tools.web_searcher import SearchProvider
    from fairlib.modules.research.federated_search import FederatedSearch

    class _FailProvider(SearchProvider):
        def __init__(self, name: str):
            self._name = name

        @property
        def name(self) -> str:
            return self._name

        @property
        def network_egress(self):
            return (("stub.example", 443),)

        def search(self, query: str, **kwargs):
            raise ConnectionError(f"{self._name} down")

    federated = FederatedSearch([_FailProvider("Tavily"), _FailProvider("Exa")])
    retriever = _FakeRetriever([])
    orch = _orchestrator(federated=federated, retriever=retriever)
    report = await orch.run("fail case")
    assert report.stop_reason == "PROVIDER_FAILURE"
    assert report.sources_acquired == 0


@pytest.mark.asyncio
async def test_loop_provider_failure_tool_invocation_error():
    """FederatedSearch all-fail ToolInvocationError becomes PROVIDER_FAILURE."""
    from fairlib.core.errors import ToolInvocationError

    federated = _FakeFederatedSearch(
        fail_exc=ToolInvocationError(
            "All federated search providers failed: RuntimeError: down",
            tool_name="research_federated_search",
        )
    )
    retriever = _FakeRetriever([])
    orch = _orchestrator(federated=federated, retriever=retriever)
    report = await orch.run("fail case")
    assert report.stop_reason == "PROVIDER_FAILURE"
    assert report.sources_acquired == 0


def test_claim_support_detects_unsupported():
    claim = assess_claim_support(
        "Quantum gravity unifies every force by next Tuesday",
        {"c1": "agentic rag retrieval benchmarks"},
    )
    assert claim.support_status == ClaimSupportStatus.NO_EVIDENCE


def test_evidence_grader_marks_relevant():
    item = EvidenceItem(
        text="Agentic RAG uses planners and retrieval loops for grounded synthesis.",
        source_url="https://example.com",
        source_quality_score=5.0,
    )
    graded = EvidenceGrader().grade(
        item,
        questions=[
            "What is known about agentic RAG?",
            "What recent developments exist?",
        ],
    )
    assert graded.grade in {EvidenceGrade.RELEVANT, EvidenceGrade.PARTIALLY_RELEVANT}
    assert graded.supports_question


def test_evidence_grader_ignores_substring_tokens():
    item = EvidenceItem(
        text="This information is formatted for readers.",
        source_url="https://example.com",
    )
    graded = EvidenceGrader().grade(
        item, questions=["Is the form complete for submission?"]
    )
    assert graded.grade == EvidenceGrade.IRRELEVANT
    assert graded.supports_question is False


def test_gap_analyzer_marks_sufficient_with_relevant_evidence():

    plan = ResearchPlan(
        original_query="agentic rag",
        sub_questions=["What is agentic rag?"],
        search_queries=["agentic rag"],
        required_evidence=["What is agentic rag?"],
    )
    evidence = [
        EvidenceItem(
            text=(
                "What is agentic rag: agentic rag combines agents with retrieval "
                "for grounded answers."
            ),
            source_url="https://example.com",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
        )
    ]
    report = ResearchGapAnalyzer().analyze(plan, evidence)
    assert report.evidence_sufficient is True
    assert report.stop_reason == "COMPLETED"


def test_gap_sufficient_uses_required_evidence_denominator():
    """threshold vs len(questions), not len(sub_questions)."""
    plan = ResearchPlan(
        original_query="topic",
        sub_questions=[
            "q1 unused filler alpha",
            "q2 unused filler bravo",
            "q3 unused filler charlie",
            "q4 unused filler delta",
            "q5 unused filler echo",
            "q6 unused filler foxtrot",
        ],
        search_queries=["topic"],
        required_evidence=["What is known about agentic retrieval planning?"],
    )
    evidence = [
        EvidenceItem(
            text=(
                "What is known about agentic retrieval planning uses tool-calling "
                "agents across multi-step research workflows with grounded synthesis."
            ),
            source_url="https://example.com/rag",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="c1",
        )
    ]
    report = ResearchGapAnalyzer().analyze(plan, evidence)
    assert report.supported_questions == plan.required_evidence
    assert report.evidence_sufficient is True


def test_gap_weak_majority_not_sufficient():
    """1 supported + 2 partial must not mark evidence_sufficient."""
    plan = ResearchPlan(
        original_query="multi facet topic",
        sub_questions=[
            "What is agentic retrieval architecture?",
            "How does sparse fusion ranking work?",
            "Where are quantitative hallucination metrics?",
        ],
        search_queries=["topic"],
        required_evidence=[
            "What is agentic retrieval architecture?",
            "How does sparse fusion ranking work?",
            "Where are quantitative hallucination metrics?",
        ],
    )
    evidence = [
        EvidenceItem(
            text=(
                "Agentic retrieval architecture combines tool-calling agents with "
                "retrieval pipelines for grounded multi-step research answers."
            ),
            source_url="https://example.com/support",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="c-support",
        ),
        # Single-term overlap only -> partial (not support via overlap>=2).
        EvidenceItem(
            text="Sparse methods appear in discussions briefly.",
            source_url="https://example.com/partial-a",
            grade=EvidenceGrade.PARTIALLY_RELEVANT,
            supports_question=True,
            chunk_id="c-partial-a",
        ),
        EvidenceItem(
            text="Quantitative studies appear incomplete here.",
            source_url="https://example.com/partial-b",
            grade=EvidenceGrade.PARTIALLY_RELEVANT,
            supports_question=True,
            chunk_id="c-partial-b",
        ),
    ]
    report = ResearchGapAnalyzer().analyze(plan, evidence)
    assert len(report.supported_questions) == 1
    assert len(report.weak_questions) == 2
    assert report.evidence_sufficient is False
    assert report.stop_reason != "COMPLETED"


def test_gap_relevant_interrogative_overlap_not_false_support():
    """RELEVANT + 'where' overlap must not mark Q3 supported / COMPLETED."""
    plan = ResearchPlan(
        original_query="multi facet topic",
        sub_questions=[
            "What is agentic retrieval architecture?",
            "How does sparse fusion ranking work?",
            "Where are quantitative hallucination metrics?",
        ],
        search_queries=["topic"],
        required_evidence=[
            "What is agentic retrieval architecture?",
            "How does sparse fusion ranking work?",
            "Where are quantitative hallucination metrics?",
        ],
    )
    evidence = [
        EvidenceItem(
            text=(
                "Agentic retrieval architecture and sparse fusion ranking work "
                "together where tool-calling agents refine multi-step research."
            ),
            source_url="https://example.com/hybrid-where",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="c-hybrid-where",
        ),
    ]
    report = ResearchGapAnalyzer().analyze(plan, evidence)
    q3 = "Where are quantitative hallucination metrics?"
    assert q3 not in report.supported_questions
    assert report.evidence_sufficient is False
    assert report.stop_reason != "COMPLETED"


@pytest.mark.asyncio
async def test_gap_verifier_stores_unsupported_questions_on_context():
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier

    ctx = ResearchContext()
    ctx.plan = ResearchPlan(
        original_query="agentic rag evaluation",
        sub_questions=[
            "What is agentic rag?",
            "quantum cryptography breakthroughs 2099",
        ],
        search_queries=["agentic rag"],
        required_evidence=[
            "What is agentic rag?",
            "quantum cryptography breakthroughs 2099",
        ],
    )
    ctx.evidence = [
        EvidenceItem(
            text="Agentic rag combines agents with retrieval for grounded answers.",
            source_url="https://example.com/rag",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="c1",
        )
    ]
    verifier = ResearchGapActionVerifier(ctx, max_iterations=4)
    await verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )
    assert "quantum cryptography breakthroughs 2099" in ctx.unsupported_questions
    assert "What is agentic rag?" not in ctx.unsupported_questions


@pytest.mark.asyncio
async def test_gap_verifier_honors_no_new_evidence_with_queries():
    """marginal-gain NO_NEW_EVIDENCE wins even when new_queries nonempty."""
    from fairlib.core.interfaces.action_verifier import VerificationContext
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.gap_analysis import ResearchGapReport
    from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier

    class _FixedGap:
        def analyze(self, *args, **kwargs):
            del args, kwargs
            return ResearchGapReport(
                evidence_sufficient=False,
                unsupported_questions=["still missing"],
                new_queries=["still missing quantitative evidence"],
                stop_reason="NO_NEW_EVIDENCE",
                coverage=0.1,
                marginal_gain=0.01,
            )

    ctx = ResearchContext()
    ctx.plan = ResearchPlan(
        original_query="q",
        sub_questions=["still missing"],
        search_queries=["q"],
        required_evidence=["still missing"],
    )
    ctx.iteration = 1
    verifier = ResearchGapActionVerifier(
        ctx,
        gap_analyzer=_FixedGap(),
        max_iterations=4,  # type: ignore[arg-type]
    )
    result = await verifier.averify(
        VerificationContext(
            step=1,
            tool_name="research_retrieve_evidence",
            tool_input={},
            observation="ok",
            succeeded=True,
        )
    )
    assert result.passed is True
    assert ctx.stop_reason == "NO_NEW_EVIDENCE"
    assert ctx.phase == "finalize"
    assert ctx.pending_search_queries == []


@pytest.mark.asyncio
async def test_report_unresolved_questions_from_gap_not_all_subquestions():
    """Report must use gap unsupported list, not dump every plan sub_question."""
    supported_text = (
        "Agentic retrieval planning uses tool-calling agents to select "
        "and refine retrieval queries across multi-step research workflows."
    )
    plan = ResearchPlan(
        original_query="agentic RAG",
        sub_questions=[
            "agentic retrieval planning",
            "quantum cryptography breakthroughs 2099",
        ],
        search_queries=["agentic RAG"],
        required_evidence=[
            "agentic retrieval planning",
            "quantum cryptography breakthroughs 2099",
        ],
    )
    federated = _FakeFederatedSearch(
        [[_result("https://arxiv.org/agentic-rag", supported_text)]]
    )
    retriever = _FakeRetriever(
        [
            Document(
                supported_text,
                {
                    "url": "https://arxiv.org/agentic-rag",
                    "quality": {"total": 10.0},
                },
            )
        ]
    )
    orch = _orchestrator(
        federated=federated,
        retriever=retriever,
        plan=plan,
        max_iterations=1,
    )
    report = await orch.run("agentic RAG approaches")
    assert "quantum cryptography breakthroughs 2099" in report.unresolved_questions
    assert "agentic retrieval planning" not in report.unresolved_questions
    assert report.unresolved_questions != list(plan.sub_questions)


@pytest.mark.asyncio
async def test_iteration_override_clamps_to_configured_budget(monkeypatch):
    captured: list[int] = []

    def _capture_build(*args, **kwargs):
        captured.append(kwargs["max_iterations"])
        from fairlib.modules.research.context import ResearchContext

        class _Stub:
            async def arun(self, query):
                del query
                return None

        return _Stub(), ResearchContext()

    from fairlib.modules.research import agent_factory

    async def _empty_draft(*_a, **_k):
        from fairlib.modules.research.claim_support import AnswerDraft

        return AnswerDraft(claims=[], citations=[], raw_answer="")

    monkeypatch.setattr(agent_factory, "build_deep_research_agent", _capture_build)
    monkeypatch.setattr(agent_factory, "_synthesize_draft", _empty_draft)
    orch = _orchestrator(
        federated=_FakeFederatedSearch([[]]),
        retriever=_FakeRetriever([]),
        max_iterations=4,
    )
    await orch.run("q", max_iterations=99)
    assert captured == [4]
