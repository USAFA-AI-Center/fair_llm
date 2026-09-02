"""Iterative deep web research via SimpleAgent workflow."""

from __future__ import annotations

from typing import Sequence

from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractRetriever
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.research.agent_factory import DeepResearchRunner
from fairlib.modules.research.content_acquisition import ContentAcquisitionRouter
from fairlib.modules.research.evidence_grader import EvidenceGrader
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
from fairlib.modules.research.models import DeepResearchReport
from fairlib.modules.research.query_planner import ResearchQueryPlanner


class DeepResearchOrchestrator:
    """Bounded iterative deep-web research pipeline (SimpleAgent-backed)."""

    def __init__(
        self,
        federated_search: FederatedSearch,
        acquisition_router: ContentAcquisitionRouter,
        memory_store: ResearchMemoryStore,
        retriever: AbstractRetriever,
        *,
        chunker: ChunkingStrategy,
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
        events: AbstractEventBus | None = None,
    ) -> None:
        del grader  # grading happens in retrieve tool
        self._runner = DeepResearchRunner(
            federated_search,
            acquisition_router,
            memory_store,
            retriever,
            chunker=chunker,
            planner=planner,
            gap_analyzer=gap_analyzer,
            llm=llm,
            max_iterations=max_iterations,
            max_search_queries=max_search_queries,
            max_sources=max_sources,
            max_total_pages=max_total_pages,
            max_network_requests=max_network_requests,
            max_results_per_domain=max_results_per_domain,
            provider_names=provider_names,
            events=events,
        )

    async def run(
        self,
        query: str,
        *,
        freshness_required: bool = False,
        max_iterations: int | None = None,
    ) -> DeepResearchReport:
        return await self._runner.run(
            query,
            freshness_required=freshness_required,
            max_iterations=max_iterations,
        )
