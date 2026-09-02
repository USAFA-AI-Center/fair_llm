"""Build SimpleAgent-backed deep research runner and public factory."""

from __future__ import annotations

from typing import List, Sequence

from fairlib.core.errors import ToolInvocationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.grounding import escape_grounding_delimiters
from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, ModelDescription
from fairlib.core.interfaces.memory import AbstractMemory, AbstractRetriever
from fairlib.core.interfaces.tools import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.core.message import Message
from fairlib.core.security_context import current_security_manager
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.research.claim_support import (
    assess_claim_support,
    extract_claims_from_text,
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


class _StatelessAgentMemory(AbstractMemory):
    """No-op conversational memory for stateless deep-research runs."""

    def add_message(self, message: Message) -> None:
        del message

    def get_history(self) -> List[Message]:
        return []

    def clear(self) -> None:
        pass


class _StubChatModel(AbstractChatModel):
    """Minimal LLM for synthesis-only research runs."""

    def __init__(self, inner: AbstractChatModel | None = None) -> None:
        self._inner = inner

    def invoke(self, messages, **kwargs):
        if self._inner is None:
            return Message(role="assistant", content="")
        return self._inner.invoke(messages, **kwargs)

    async def ainvoke(self, messages, **kwargs):
        if self._inner is None:
            return Message(role="assistant", content="")
        return await self._inner.ainvoke(messages, **kwargs)

    def stream(self, messages, **kwargs):
        if self._inner is None:
            yield Message(role="assistant", content="")
            return
        yield from self._inner.stream(messages, **kwargs)

    async def astream(self, messages, **kwargs):
        if self._inner is None:
            yield Message(role="assistant", content="")
            return
        async for chunk in self._inner.astream(messages, **kwargs):
            yield chunk

    def get_model_capabilities(self):
        if self._inner is None:
            return {}
        return self._inner.get_model_capabilities()

    def describe_config(self) -> ModelDescription:
        if self._inner is None:
            return ModelDescription(
                adapter="_StubChatModel",
                model_name="stub",
                provider="stub",
                adapter_kwargs={},
            )
        return self._inner.describe_config()


async def _synthesize_answer(
    query: str,
    evidence: list[EvidenceItem],
    llm: AbstractChatModel | None,
) -> tuple[str, list[str]]:
    relevant = [e for e in evidence if e.supports_question][:6]
    if not relevant:
        return "Insufficient evidence to answer the research question.", []
    lines = []
    citations = []
    for index, item in enumerate(relevant, start=1):
        marker = f"[S{index}]"
        clean = escape_grounding_delimiters(
            collapse_untrusted_text(
                strip_invisible_text(item.text[:500]), max_chars=500
            )
        )
        lines.append(f"{marker} {clean}")
        citations.append(item.source_url)
    body = "\n\n".join(lines)
    if llm is not None:
        prompt = (
            "Answer the question using only the numbered untrusted sources below.\n"
            f"Question: {query}\n\n--- UNTRUSTED SOURCES ---\n{body}\n--- END SOURCES ---"
        )
        response = await llm.ainvoke([Message(role="user", content=prompt)])
        return response.content or body, citations
    return f"Research summary for: {query}\n\n{body}", citations


def _combined_egress(
    federated_search: FederatedSearch,
    acquisition_router: ContentAcquisitionRouter,
) -> tuple[tuple[str, int], ...] | object:
    targets = set(acquisition_router.network_egress)
    for provider in getattr(federated_search, "providers", ()):
        targets.update(provider.network_egress)
    if not targets:
        return VERIFIED_NO_AGENT_SIDE_EGRESS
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
    llm: AbstractChatModel | None = None,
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
    tools = [
        ResearchFederatedSearchTool(
            federated_search,
            context,
            network_egress=search_egress,
            provider_names=list(provider_names) if provider_names else None,
        ),
        ResearchAcquireIngestTool(
            acquisition_router,
            memory_store,
            context,
            chunker=chunker,
            network_egress=search_egress,
        ),
        ResearchRetrieveEvidenceTool(retriever, context),
    ]
    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    executor = ToolExecutor(registry, security_manager=current_security_manager())
    workflow = ResearchWorkflowPlanner(
        context,
        planner or ResearchQueryPlanner(llm),
        max_search_queries=max_search_queries,
        max_sources=max_sources,
        max_total_pages=max_total_pages,
        max_network_requests=max_network_requests,
        max_results_per_domain=max_results_per_domain,
    )
    bus = events or AgentEventBus()
    for tool in tools:
        tool._event_bus = bus  # ponytail: wire events without new abstractions
    agent = SimpleAgent(
        _StubChatModel(llm),
        workflow,
        executor,
        _StatelessAgentMemory(),
        max_steps=max_iterations * (max_search_queries + max_sources + 3),
        stateless=True,
        events=bus,
        action_verifier=ResearchGapActionVerifier(
            context,
            gap_analyzer,
            max_iterations=max_iterations,
        ),
    )
    return agent, context


class DeepResearchRunner:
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
        llm: AbstractChatModel | None = None,
        max_iterations: int = 4,
        max_search_queries: int = 12,
        max_sources: int = 40,
        max_total_pages: int = 100,
        max_network_requests: int = 100,
        max_results_per_domain: int = 3,
        provider_names: Sequence[str] | None = None,
    ) -> None:
        self._federated_search = federated_search
        self._acquisition_router = acquisition_router
        self._memory_store = memory_store
        self._retriever = retriever
        self._chunker = chunker
        self._planner = planner
        self._gap_analyzer = gap_analyzer
        self._llm = llm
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
        max_iters = (
            max_iterations if max_iterations is not None else self.max_iterations
        )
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
        answer, citations = await _synthesize_answer(query, context.evidence, self._llm)
        context.answer = answer
        context.citations = citations
        claims = [
            assess_claim_support(c, {e.chunk_id: e.text for e in context.evidence})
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
            iterations=context.iteration,
            search_queries_run=context.search_queries_run,
            sources_discovered=len(context.discovered_sources),
            sources_acquired=len(context.acquired_sources),
            sources_used=len(context.acquired_sources),
            evidence_items=len(context.evidence),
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
            unresolved_questions=context.plan.sub_questions if context.plan else [],
            stop_reason=context.stop_reason,
        )
