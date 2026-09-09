"""Build SimpleAgent-backed deep research runner and public factory."""

from __future__ import annotations

from typing import Sequence

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.core.message import Message
from fairlib.core.security_context import current_security_manager
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text
from fairlib.core.types import Document
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.citation_verifier import CitationVerifier
from fairlib.modules.memory.grounding import GroundedContextBuilder
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.research.claim_support import (
    AbstractClaimAssessor,
    AnswerDraft,
    ClaimSupportStatus,
    DraftClaim,
    LexicalClaimAssessor,
    aassess_claim_support,
    drop_ungrounded_evidence_ids,
    evidence_citation_markers,
    extract_claims_from_text,
    render_verified_answer,
)
from fairlib.modules.research.content_acquisition import ContentAcquisitionRouter
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.evidence_grader import EvidenceItem
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier
from fairlib.modules.research.models import DeepResearchReport
from fairlib.modules.research.query_planner import ResearchQueryPlanner
from fairlib.modules.research.research_tools import (
    ResearchAcquireIngestTool,
    ResearchFederatedSearchTool,
    ResearchRetrieveEvidenceTool,
)
from fairlib.modules.research.workflow_planner import ResearchWorkflowPlanner


async def _synthesize_draft(
    query: str,
    evidence: list[EvidenceItem],
    llm: AbstractChatModel | None,
) -> AnswerDraft:
    """Produce an AnswerDraft with claim -> evidence_id mappings before verification."""
    relevant = [e for e in evidence if e.supports_question][:6]
    if not relevant:
        return AnswerDraft(
            raw_answer="Insufficient evidence to answer the research question.",
        )
    docs: list[Document] = []
    citations: list[str] = []
    for item in relevant:
        clean = collapse_untrusted_text(
            strip_invisible_text(item.text[:500]), max_chars=500
        )
        docs.append(
            Document(
                page_content=clean,
                metadata={
                    "url": item.source_url,
                    "title": item.source_title,
                },
            )
        )
        citations.append(item.source_url)
    # One numbering scheme shared with citation verification.
    grounded = GroundedContextBuilder().build(docs)
    body = grounded.prompt_block
    if llm is not None:
        prompt = (
            f"Answer the question using only the numbered untrusted sources below. "
            f"Keep claims atomic.\nQuestion: {query}\n\n{body}"
        )
        response = await llm.ainvoke([Message(role="user", content=prompt)])
        raw = (response.content or "").strip()
        if not raw:
            return AnswerDraft(claims=[], citations=citations, raw_answer="")
    else:
        raw = f"Research summary for: {query}\n\n{body}"
    claims: list[DraftClaim] = []
    for sentence in extract_claims_from_text(raw):
        preferred = [
            e.chunk_id
            for e in relevant
            if e.chunk_id
            and any(
                term in e.text.lower()
                for term in sentence.lower().split()
                if len(term) > 3
            )
        ][:3]
        claims.append(DraftClaim(text=sentence, evidence_ids=preferred))
    return AnswerDraft(claims=claims, citations=citations, raw_answer=raw)


def _combined_egress(
    federated_search: FederatedSearch,
    acquisition_router: ContentAcquisitionRouter,
) -> tuple[tuple[str, int], ...] | None:
    targets = set(acquisition_router.network_egress)
    for provider in getattr(federated_search, "providers", ()):
        targets.update(provider.network_egress)
    if not targets:
        # Dynamic / undeclared targets (e.g. Crawl4AI); never claim verified-no-TCP.
        return None
    return tuple(sorted(targets))


def build_deep_research_agent(
    federated_search: FederatedSearch,
    acquisition_router: ContentAcquisitionRouter,
    memory_store: ResearchMemoryStore,
    retriever: AbstractRetriever,
    *,
    chunker: ChunkingStrategy,
    planner: ResearchQueryPlanner | None = None,
    gap_analyzer: ResearchGapAnalyzer | None = None,
    llm: AbstractChatModel,
    max_iterations: int = 4,
    max_search_queries: int = 12,
    max_sources: int = 40,
    max_total_pages: int = 100,
    max_network_requests: int = 100,
    max_results_per_domain: int = 3,
    provider_names: Sequence[str] | None = None,
    events: AbstractEventBus | None = None,
) -> tuple[SimpleAgent, ResearchContext]:
    """Assemble a SimpleAgent that runs the deep research workflow."""
    context = ResearchContext()
    search_egress = _combined_egress(federated_search, acquisition_router)
    bus = events or AgentEventBus()
    tools = [
        ResearchFederatedSearchTool(
            federated_search,
            context,
            network_egress=search_egress,
            provider_names=list(provider_names) if provider_names else None,
            event_bus=bus,
        ),
        ResearchAcquireIngestTool(
            acquisition_router,
            memory_store,
            context,
            chunker=chunker,
            network_egress=search_egress,
            event_bus=bus,
        ),
        ResearchRetrieveEvidenceTool(retriever, context, event_bus=bus),
    ]
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    executor = ToolExecutor(
        registry,
        # Executor pre-check uses one manager; acquisition providers enforce both.
        security_manager=current_security_manager()
        or acquisition_router.security_manager,
    )
    workflow = ResearchWorkflowPlanner(
        context,
        planner or ResearchQueryPlanner(llm),
        max_search_queries=max_search_queries,
        max_sources=max_sources,
        max_total_pages=max_total_pages,
        max_network_requests=max_network_requests,
        max_results_per_domain=max_results_per_domain,
    )
    gap_verifier = ResearchGapActionVerifier(
        context,
        gap_analyzer,
        max_iterations=max_iterations,
        event_bus=bus,
    )
    max_steps = max_iterations * (max_search_queries + max_sources + 3)
    # Local import: module-level WorkingMemory trips chassis interface.bypass.
    from fairlib.modules.memory.base import WorkingMemory

    agent = SimpleAgent(
        llm,
        workflow,
        executor,
        WorkingMemory(max_size=max_steps + 2),
        max_steps=max_steps,
        stateless=True,
        events=bus,
        action_verifier=gap_verifier,
    )
    return agent, context


class DeepResearchOrchestrator:
    """Run deep research via SimpleAgent and assemble DeepResearchReport."""

    def __init__(
        self,
        federated_search: FederatedSearch,
        acquisition_router: ContentAcquisitionRouter,
        memory_store: ResearchMemoryStore,
        retriever: AbstractRetriever,
        *,
        chunker: ChunkingStrategy,
        planner: ResearchQueryPlanner | None = None,
        gap_analyzer: ResearchGapAnalyzer | None = None,
        llm: AbstractChatModel,
        claim_assessor: AbstractClaimAssessor | None = None,
        max_iterations: int = 4,
        max_search_queries: int = 12,
        max_sources: int = 40,
        max_total_pages: int = 100,
        max_network_requests: int = 100,
        max_results_per_domain: int = 3,
        provider_names: Sequence[str] | None = None,
        events: AbstractEventBus | None = None,
    ) -> None:
        self._federated_search = federated_search
        self._acquisition_router = acquisition_router
        self._memory_store = memory_store
        self._retriever = retriever
        self._chunker = chunker
        self._planner = planner
        self._gap_analyzer = gap_analyzer
        self._llm = llm
        self._claim_assessor = claim_assessor
        self.max_iterations = max_iterations
        self.max_search_queries = max_search_queries
        self.max_sources = max_sources
        self.max_total_pages = max_total_pages
        self.max_network_requests = max_network_requests
        self.max_results_per_domain = max_results_per_domain
        self.provider_names = list(provider_names) if provider_names else None
        self._events = events
        if self.provider_names is not None:
            selected = federated_search.select_providers(self.provider_names)
            if not selected:
                raise ConfigurationError(
                    f"No federated search providers matched names: {self.provider_names}"
                )

    async def run(
        self,
        query: str,
        *,
        freshness_required: bool = False,
        max_iterations: int | None = None,
    ) -> DeepResearchReport:
        max_iters = self.max_iterations
        if max_iterations is not None:
            max_iters = min(max_iterations, self.max_iterations)
        agent, context = build_deep_research_agent(
            self._federated_search,
            self._acquisition_router,
            self._memory_store,
            self._retriever,
            chunker=self._chunker,
            planner=self._planner,
            gap_analyzer=self._gap_analyzer,
            llm=self._llm,
            max_iterations=max_iters,
            max_search_queries=self.max_search_queries,
            max_sources=self.max_sources,
            max_total_pages=self.max_total_pages,
            max_network_requests=self.max_network_requests,
            max_results_per_domain=self.max_results_per_domain,
            provider_names=self.provider_names,
            events=self._events,
        )
        context.freshness_required = freshness_required
        try:
            await agent.arun(query)
        except ToolInvocationError as exc:
            if (
                context.stop_reason != "PROVIDER_FAILURE"
                or exc.tool_name != "research_federated_search"
            ):
                raise
        draft = await _synthesize_draft(query, context.evidence, self._llm)
        evidence_map = {e.chunk_id: e.text for e in context.evidence if e.chunk_id}
        evidence_urls = {
            e.chunk_id: e.source_url for e in context.evidence if e.chunk_id
        }
        if self._claim_assessor is not None:
            assessor = self._claim_assessor
        else:
            assessor = LexicalClaimAssessor()
        claims = []
        bus = self._events
        for draft_claim in draft.claims:
            claim = await aassess_claim_support(
                draft_claim.text,
                evidence_map,
                assessor=assessor,
                preferred_ids=draft_claim.evidence_ids,
                evidence_urls=evidence_urls,
            )
            claims.append(claim)
            if bus is not None:
                from fairlib.core.events import ResearchClaimVerifiedEvent

                bus.emit(
                    ResearchClaimVerifiedEvent(
                        claim=claim.claim,
                        status=str(claim.support_status.value),
                        evidence_ids=tuple(claim.evidence_ids),
                    )
                )
        if not claims and draft.raw_answer:
            claims = [
                await aassess_claim_support(
                    sentence,
                    evidence_map,
                    assessor=assessor,
                    evidence_urls=evidence_urls,
                )
                for sentence in extract_claims_from_text(draft.raw_answer)
            ]
        # Never emit [S#] for IDs absent from evidence (empty docs + skip).
        drop_ungrounded_evidence_ids(claims, evidence_map)
        answer = render_verified_answer(draft, claims)
        # Citation markers [S#] must match GroundedContextBuilder ordering.
        by_chunk = {e.chunk_id: e for e in context.evidence}
        marker_map = evidence_citation_markers(claims)
        docs = [
            Document(
                page_content=by_chunk[eid].text,
                metadata={
                    "url": by_chunk[eid].source_url,
                    "title": by_chunk[eid].source_title,
                },
            )
            for eid in marker_map
            if eid in by_chunk
        ]
        citation_report = None
        if docs:
            grounded = GroundedContextBuilder().build(docs)
            citation_report = CitationVerifier().verify(answer, grounded)
        citations: list[str] = []
        seen_cite: set[str] = set()
        for eid in marker_map:
            item = by_chunk.get(eid)
            if item and item.source_url and item.source_url not in seen_cite:
                seen_cite.add(item.source_url)
                citations.append(item.source_url)
        context.answer = answer
        context.citations = citations
        supported = [
            c for c in claims if c.support_status == ClaimSupportStatus.SUPPORTED
        ]
        partial = [
            c
            for c in claims
            if c.support_status == ClaimSupportStatus.PARTIALLY_SUPPORTED
        ]
        unsupported = [
            c for c in claims if c.support_status == ClaimSupportStatus.NO_EVIDENCE
        ]
        contradicted = [
            c for c in claims if c.support_status == ClaimSupportStatus.CONTRADICTED
        ]
        if (
            not supported
            and not partial
            and contradicted
            and context.stop_reason
            not in {"PROVIDER_FAILURE", "BUDGET_EXHAUSTED", "NO_NEW_EVIDENCE"}
        ):
            context.stop_reason = "CONTRADICTED_EVIDENCE"
        elif (
            not supported
            and not partial
            and not contradicted
            and context.stop_reason
            not in {"PROVIDER_FAILURE", "BUDGET_EXHAUSTED", "NO_NEW_EVIDENCE"}
        ):
            context.stop_reason = "SYNTHESIS_EMPTY"
        unresolved: list[str] = []
        if context.plan:
            unresolved.extend(context.unsupported_questions)
            # Weak/partial questions block COMPLETED; surface them on the report.
            for question in context.weak_questions:
                if question not in unresolved:
                    unresolved.append(question)
        return DeepResearchReport(
            query=query,
            iterations=context.iteration,
            search_queries_run=context.search_queries_run,
            sources_discovered=len(context.discovered_sources),
            sources_acquired=len(context.acquired_sources),
            sources_used=len(citations),
            evidence_items=len(context.evidence),
            supported_claims=len(supported),
            partially_supported_claims=len(partial),
            unsupported_claims=len(unsupported),
            contradictions=len(contradicted),
            answer=answer,
            citations=citations,
            unresolved_questions=unresolved,
            stop_reason=context.stop_reason or "COMPLETED",
            draft=draft.model_dump() if draft is not None else None,
            citation_fabrication_rate=(
                float(citation_report.fabrication_rate or 0.0)
                if citation_report is not None
                else None
            ),
        )
