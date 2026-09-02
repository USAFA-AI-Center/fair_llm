"""Composition root: assemble the deep-research stack from settings.

Like the agent factory, this module may resolve concrete utils (callers inject
chunkers) and wire modules without becoming a second implementation home.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from fairlib.core.config_schemas import AppSettings
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.interfaces.reranker import AbstractReranker
from fairlib.core.interfaces.search import SearchProvider
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import bounded, exception_text
from fairlib.core.log import get_logger
from fairlib.core.optional_deps import MissingExtraError
from fairlib.modules.memory.embedder import SentenceTransformerEmbedder
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
from fairlib.modules.memory.reranker import CrossEncoderReranker, IdentityReranker
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.retriever import SimpleRetriever
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    build_default_acquisition_router,
)
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
from fairlib.modules.research.orchestrator import DeepResearchOrchestrator
from fairlib.modules.research.query_planner import ResearchQueryPlanner

logger = get_logger(__name__)

_PROVIDER_TOGGLE_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tavily", ("tavily",)),
    ("exa", ("exa",)),
    ("google", ("google",)),
)


class FederatedSearcher(Protocol):
    """Searcher surface for federated research (providers + egress)."""

    providers: Sequence[SearchProvider]
    network_egress: tuple[tuple[str, int], ...]


def _filter_providers_by_settings(
    providers: Sequence[SearchProvider], research_cfg: Any
) -> list[SearchProvider]:
    """Drop search providers disabled via settings.research.providers toggles."""
    raw = list(providers or ())
    providers_cfg = getattr(research_cfg, "providers", None)
    if providers_cfg is None:
        return raw
    enabled: list[SearchProvider] = []
    for provider in raw:
        key = str(getattr(provider, "name", "")).lower().replace(" ", "")
        matched_toggle: str | None = None
        for toggle, needles in _PROVIDER_TOGGLE_KEYS:
            if any(n in key for n in needles):
                matched_toggle = toggle
                break
        if matched_toggle is None:
            enabled.append(provider)
            continue
        if bool(getattr(providers_cfg, matched_toggle, True)):
            enabled.append(provider)
    return enabled


@dataclass
class ResearchStack:
    """Fully wired deep-research components from one settings-driven factory."""

    federated_search: FederatedSearch
    acquisition: ContentAcquisitionRouter
    memory: ResearchMemoryStore
    vector_store: AbstractVectorStore
    retriever: AbstractRetriever
    orchestrator: DeepResearchOrchestrator
    chunker: ChunkingStrategy
    searcher: FederatedSearcher
    tool: AbstractTool | None = None
    reranker: AbstractReranker | None = None


def build_research_stack(
    settings: AppSettings,
    *,
    searcher: FederatedSearcher,
    chunker: ChunkingStrategy,
    llm: AbstractChatModel | None = None,
    embedder: Any | None = None,
    index_dir: str | Path | None = None,
    events: AbstractEventBus | None = None,
    cross_encoder: Any | None = None,
    reranker: AbstractReranker | None = None,
    tool: AbstractTool | None = None,
) -> ResearchStack:
    """Assemble search -> acquire -> chunk -> store -> retrieve -> research loop.

    Callers inject searcher and chunker so this composition root does not own
    a second HierarchicalChunker copy under modules/.
    """
    if searcher is None:
        raise ConfigurationError("build_research_stack requires a searcher")
    if chunker is None:
        raise ConfigurationError("build_research_stack requires a chunker")

    research_cfg = settings.research

    federated = FederatedSearch(
        _filter_providers_by_settings(searcher.providers, research_cfg)
    )

    acquisition = build_default_acquisition_router(
        {
            "order": list(research_cfg.acquisition.order),
            "firecrawl_enabled": research_cfg.firecrawl.enabled,
            "firecrawl_only_main_content": research_cfg.firecrawl.only_main_content,
            "firecrawl_api_key": os.getenv("FIRECRAWL_API_KEY"),
            "crawl4ai_enabled": research_cfg.crawl4ai.enabled,
            "crawl4ai_max_depth": research_cfg.crawl4ai.max_depth,
            "crawl4ai_max_pages": research_cfg.crawl4ai.max_pages,
            "crawl4ai_same_domain_only": research_cfg.crawl4ai.same_domain_only,
        }
    )

    if embedder is None:
        rag = getattr(settings, "rag_system", None)
        embeddings = getattr(rag, "embeddings", None) if rag is not None else None
        embed_model = getattr(
            embeddings,
            "embedding_model",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        embedder = SentenceTransformerEmbedder(model_name=embed_model)

    retrieval_cfg = research_cfg.retrieval
    qdrant_cfg = research_cfg.qdrant
    backend = str(retrieval_cfg.backend or "qdrant").lower()
    store_dir = Path(index_dir or "out/research_store").resolve()
    store_dir.mkdir(parents=True, exist_ok=True)

    vector_store: AbstractVectorStore
    if backend == "qdrant":
        qdrant_url = (
            os.getenv("QDRANT_URL") or qdrant_cfg.url or "http://localhost:6333"
        )
        try:
            from fairlib.modules.memory.vector_qdrant import QdrantVectorStore

            vector_store = QdrantVectorStore(
                embedder,
                url=qdrant_url,
                api_key=os.getenv("QDRANT_API_KEY") or qdrant_cfg.api_key,
                collection_name=qdrant_cfg.collection,
            )
            if events is not None:
                vector_store._event_bus = events
            logger.info("Research stack using Qdrant at %s", qdrant_url)
        except (MissingExtraError, OSError, RuntimeError, ConfigurationError) as exc:
            raise ConfigurationError(
                "Qdrant vector store unavailable at "
                f"{qdrant_url}: {bounded(exception_text(exc), 500)}"
            ) from exc
    else:
        vector_store = FaissVectorStore(embedder=embedder, index_dir=str(store_dir))

    memory = ResearchMemoryStore(
        vector_store, persist_path=store_dir / "research_seen.json"
    )

    dense_k = int(retrieval_cfg.dense_candidates)
    sparse_k = int(retrieval_cfg.sparse_candidates)
    fused_k = int(retrieval_cfg.fused_candidates)
    final_k = int(retrieval_cfg.final_k)
    rerank_k = int(retrieval_cfg.rerank_candidates)

    supports_hybrid = bool(getattr(vector_store, "supports_hybrid_search", False))
    if supports_hybrid:
        base_retriever: AbstractRetriever = HybridDenseSparseRetriever(
            vector_store,
            dense_candidates=dense_k,
            sparse_candidates=sparse_k,
            fused_candidates=fused_k,
            dense_weight=float(retrieval_cfg.dense_weight),
            sparse_weight=float(retrieval_cfg.sparse_weight),
        )
    else:
        base_retriever = SimpleRetriever(vector_store)

    active_reranker = reranker
    if active_reranker is None and cross_encoder is not None:
        active_reranker = CrossEncoderReranker(cross_encoder)

    if active_reranker is not None and not isinstance(
        active_reranker, IdentityReranker
    ):
        retriever: AbstractRetriever = CrossEncoderRerankingRetriever(
            base_retriever,
            cross_encoder=cross_encoder,
            rerank_k=max(rerank_k, final_k),
            reranker=active_reranker,
        )
        if events is not None:
            retriever._event_bus = events
    else:
        retriever = base_retriever

    loop_cfg = research_cfg.loop
    quality_cfg = research_cfg.source_quality
    orchestrator = DeepResearchOrchestrator(
        federated,
        acquisition,
        memory,
        retriever,
        chunker=chunker,
        planner=ResearchQueryPlanner(llm),
        gap_analyzer=ResearchGapAnalyzer(),
        llm=llm,
        max_iterations=loop_cfg.max_iterations,
        max_search_queries=loop_cfg.max_search_queries,
        max_sources=loop_cfg.max_sources,
        max_total_pages=loop_cfg.max_total_pages,
        max_network_requests=loop_cfg.max_network_requests,
        max_results_per_domain=quality_cfg.max_results_per_domain,
        events=events,
    )

    return ResearchStack(
        federated_search=federated,
        acquisition=acquisition,
        memory=memory,
        vector_store=vector_store,
        retriever=retriever,
        orchestrator=orchestrator,
        chunker=chunker,
        searcher=searcher,
        tool=tool,
        reranker=active_reranker,
    )
