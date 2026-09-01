"""Iterative deep web research orchestrator."""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel, Field

from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.log import get_logger
from fairlib.core.types import Document
from fairlib.modules.memory.research_memory import (
    ResearchMemoryStore,
    documents_from_acquired_source,
)
from fairlib.modules.research.claim_support import (
    ResearchClaim,
    assess_claim_support,
    extract_claims_from_text,
)
from fairlib.modules.research.content_acquisition import ContentAcquisitionRouter
from fairlib.modules.research.evidence_grader import EvidenceGrader, EvidenceItem
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer, ResearchGapReport
from fairlib.modules.research.query_planner import ResearchPlan, ResearchQueryPlanner
from fairlib.modules.research.source_scoring import domain_from_url

logger = get_logger(__name__)


class ResearchState(BaseModel):
    original_query: str
    plan: ResearchPlan | None = None
    search_queries_run: list[str] = Field(default_factory=list)
    discovered_sources: list[dict[str, Any]] = Field(default_factory=list)
    acquired_sources: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    supported_claims: list[ResearchClaim] = Field(default_factory=list)
    unsupported_claims: list[ResearchClaim] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    iteration: int = 0
    token_budget_used: int = 0
    network_requests: int = 0


class DeepResearchReport(BaseModel):
    query: str
    iterations: int = 0
    search_queries_run: list[str] = Field(default_factory=list)
    sources_discovered: int = 0
    sources_acquired: int = 0
    sources_used: int = 0
    evidence_items: int = 0
    supported_claims: int = 0
    partially_supported_claims: int = 0
    unsupported_claims: int = 0
    contradictions: int = 0
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    stop_reason: str = "COMPLETED"


class DeepResearchOrchestrator:
    """Bounded iterative deep-web research pipeline."""

    def __init__(
        self,
        federated_search: FederatedSearch,
        acquisition_router: ContentAcquisitionRouter,
        memory_store: ResearchMemoryStore,
        retriever: AbstractRetriever,
        *,
        planner: ResearchQueryPlanner | None = None,
        grader: EvidenceGrader | None = None,
        gap_analyzer: ResearchGapAnalyzer | None = None,
        llm: AbstractChatModel | None = None,
        max_iterations: int = 4,
        max_search_queries: int = 12,
        max_sources: int = 40,
        max_total_pages: int = 100,
        max_network_requests: int = 100,
        max_results_per_domain: int = 3,
        provider_names: Sequence[str] | None = None,
    ) -> None:
        self.federated_search = federated_search
        self.acquisition_router = acquisition_router
        self.memory_store = memory_store
        self.retriever = retriever
        self.planner = planner or ResearchQueryPlanner(llm)
        self.grader = grader or EvidenceGrader()
        self.gap_analyzer = gap_analyzer or ResearchGapAnalyzer()
        self.llm = llm
        self.max_iterations = max_iterations
        self.max_search_queries = max_search_queries
        self.max_sources = max_sources
        self.max_total_pages = max_total_pages
        self.max_network_requests = max_network_requests
        self.max_results_per_domain = max_results_per_domain
        self.provider_names = list(provider_names) if provider_names else None

    async def run(
        self,
        query: str,
        *,
        freshness_required: bool = False,
        max_iterations: int | None = None,
    ) -> DeepResearchReport:
        state = ResearchState(original_query=query)
        max_iters = max_iterations or self.max_iterations
        stop_reason = "COMPLETED"
        pages_acquired = 0
        domain_counts: dict[str, int] = {}

        plan = await self.planner.plan(query, freshness_required=freshness_required)
        state.plan = plan
        pending_queries = list(plan.search_queries)

        for iteration in range(max_iters):
            state.iteration = iteration + 1
            if not pending_queries:
                break
            if len(state.search_queries_run) >= self.max_search_queries:
                stop_reason = "BUDGET_EXHAUSTED"
                break
            if state.network_requests >= self.max_network_requests:
                stop_reason = "BUDGET_EXHAUSTED"
                break
            if pages_acquired >= self.max_total_pages:
                stop_reason = "BUDGET_EXHAUSTED"
                break

            search_query = pending_queries.pop(0)
            if search_query in state.search_queries_run:
                continue
            state.search_queries_run.append(search_query)
            state.network_requests += 1

            try:
                discovered = await self.federated_search.search(
                    search_query,
                    provider_names=self.provider_names,
                    extract_content=True,
                )
            except Exception as exc:
                logger.warning("Federated search failed: %s", exc)
                stop_reason = "PROVIDER_FAILURE"
                break

            state.discovered_sources.extend([item.model_dump() for item in discovered])

            for item in discovered:
                if len(state.acquired_sources) >= self.max_sources:
                    break
                domain = domain_from_url(item.url)
                if domain_counts.get(domain, 0) >= self.max_results_per_domain:
                    continue

                context = {
                    "raw_content": item.raw_content,
                    "title": item.title,
                    "source_provider": item.source_provider,
                }
                try:
                    if item.raw_content:
                        acquired = await self.acquisition_router.acquire(
                            item.url, **context
                        )
                    else:
                        acquired = await self.acquisition_router.acquire(
                            item.url, **context
                        )
                        state.network_requests += 1
                except Exception as exc:
                    logger.debug("Acquisition skipped for %s: %s", item.url, exc)
                    continue

                if not self.memory_store.should_index(item.url, acquired.markdown):
                    continue

                docs = documents_from_acquired_source(
                    url=item.url,
                    text=acquired.markdown,
                    query=search_query,
                    acquisition_provider=acquired.acquisition_provider,
                    title=item.title or acquired.title,
                    author=item.author,
                    date_published=item.date_published,
                    source_provider=item.source_provider,
                    quality=item.quality,
                )
                self.memory_store.add_documents(docs)
                state.acquired_sources.append(
                    {"url": item.url, "provider": acquired.acquisition_provider}
                )
                pages_acquired += 1
                domain_counts[domain] = domain_counts.get(domain, 0) + 1

            evidence_docs = await self.retriever.aretrieve(query, top_k=10)
            state.evidence = self._docs_to_evidence(evidence_docs, plan)

            gap: ResearchGapReport = self.gap_analyzer.analyze(
                plan,
                state.evidence,
                previous_queries=state.search_queries_run,
            )
            if gap.evidence_sufficient:
                stop_reason = gap.stop_reason or "COMPLETED"
                break
            if gap.new_queries:
                pending_queries.extend(
                    q for q in gap.new_queries if q not in state.search_queries_run
                )
            else:
                stop_reason = gap.stop_reason or "NO_NEW_EVIDENCE"
                break
        else:
            stop_reason = "BUDGET_EXHAUSTED"

        answer, citations = await self._synthesize(query, state.evidence)
        claims = [
            assess_claim_support(c, {e.chunk_id: e.text for e in state.evidence})
            for c in extract_claims_from_text(answer)
        ]
        supported = [
            c
            for c in claims
            if c.support_status.value in ("supported", "partially_supported")
        ]
        unsupported = [c for c in claims if c.support_status.value == "no_evidence"]

        return DeepResearchReport(
            query=query,
            iterations=state.iteration,
            search_queries_run=state.search_queries_run,
            sources_discovered=len(state.discovered_sources),
            sources_acquired=len(state.acquired_sources),
            sources_used=len(state.acquired_sources),
            evidence_items=len(state.evidence),
            supported_claims=len(
                [c for c in supported if c.support_status.value == "supported"]
            ),
            partially_supported_claims=len(
                [
                    c
                    for c in supported
                    if c.support_status.value == "partially_supported"
                ]
            ),
            unsupported_claims=len(unsupported),
            contradictions=0,
            answer=answer,
            citations=citations,
            unresolved_questions=state.plan.sub_questions if state.plan else [],
            stop_reason=stop_reason,
        )

    def _docs_to_evidence(
        self, docs: list[Document], plan: ResearchPlan
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        for index, doc in enumerate(docs):
            meta = doc.metadata or {}
            quality = meta.get("quality") or {}
            item = EvidenceItem(
                text=doc.page_content,
                source_url=str(meta.get("url") or meta.get("source") or ""),
                source_title=str(meta.get("title") or ""),
                relevance_score=float(quality.get("relevance", 0.0)),
                source_quality_score=float(quality.get("total", 0.0)),
                retrieved_by=[str(meta.get("search_provider") or "")],
                chunk_id=f"chunk-{index}",
            )
            items.append(self.grader.grade(item, questions=plan.sub_questions))
        return items

    async def _synthesize(
        self, query: str, evidence: list[EvidenceItem]
    ) -> tuple[str, list[str]]:
        relevant = [e for e in evidence if e.supports_question][:6]
        if not relevant:
            return "Insufficient evidence to answer the research question.", []
        lines = []
        citations = []
        for index, item in enumerate(relevant, start=1):
            marker = f"[S{index}]"
            lines.append(f"{marker} {item.text[:500]}")
            citations.append(item.source_url)
        body = "\n\n".join(lines)
        if self.llm is not None:
            from fairlib.core.message import Message

            prompt = (
                f"Answer the question using only the numbered sources.\n"
                f"Question: {query}\n\nSources:\n{body}"
            )
            response = await self.llm.ainvoke([Message(role="user", content=prompt)])
            return response.content or body, citations
        return f"Research summary for: {query}\n\n{body}", citations
