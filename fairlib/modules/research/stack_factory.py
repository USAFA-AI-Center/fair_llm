"""Single production factory for the deep-research stack."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractRetriever, AbstractVectorStore
from fairlib.core.interfaces.reranker import AbstractReranker, IdentityReranker
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import bounded, exception_text
from fairlib.core.log import get_logger
from fairlib.core.optional_deps import MissingExtraError
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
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
from fairlib.modules.research.structural_chunker import HierarchicalChunker

logger = get_logger(__name__)

# Settings key -> substrings matched against provider.name (lower, spaces stripped).
_PROVIDER_TOGGLE_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tavily", ("tavily",)),
    ("exa", ("exa",)),
    ("google", ("google",)),
)


def _filter_providers_by_settings(providers: Any, research_cfg: Any) -> list[Any]:
    """Drop search providers disabled via settings.research.providers toggles."""
    raw = list(providers or ())
    providers_cfg = getattr(research_cfg, "providers", None)
    if providers_cfg is None:
        return raw
    enabled: list[Any] = []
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


class _SearcherLike(Protocol):
    """Minimal searcher surface (providers + egress) without concrete tool types."""

    providers: Any
    network_egress: tuple[tuple[str, int], ...]


@dataclass
class ResearchStack:
    """Fully wired deep-research components from one settings-driven factory."""

    federated_search: FederatedSearch
    acquisition: ContentAcquisitionRouter
    memory: ResearchMemoryStore
    vector_store: AbstractVectorStore
    retriever: AbstractRetriever
    orchestrator: DeepResearchOrchestrator
    chunker: Any
    searcher: _SearcherLike
    tool: AbstractTool | None = None
    reranker: AbstractReranker | None = None


def build_research_stack(
    settings: Any,
    *,
    searcher: _SearcherLike,
    llm: AbstractChatModel | None = None,
    embedder: Any | None = None,
    index_dir: str | Path | None = None,
    events: AbstractEventBus | None = None,
    cross_encoder: Any | None = None,
    reranker: AbstractReranker | None = None,
    tool: AbstractTool | None = None,
) -> ResearchStack:
    """Assemble search -> acquire -> chunk -> store -> retrieve -> research loop.

    Callers supply a concrete searcher (e.g. WebSearcherTool) and optionally a
    DeepResearchTool so this modules-layer factory never imports tool concretes.
    """
    if searcher is None:
        raise ConfigurationError("build_research_stack requires a searcher")

    research_cfg = getattr(settings, "research", None)

    # honor settings.research.providers enable flags.
    federated = FederatedSearch(
        _filter_providers_by_settings(searcher.providers, research_cfg)
    )

    firecrawl_cfg = getattr(research_cfg, "firecrawl", None)
    crawl4ai_cfg = getattr(research_cfg, "crawl4ai", None)
    acquisition_cfg = getattr(research_cfg, "acquisition", None)
    acquisition = build_default_acquisition_router(
        {
            "order": list(
                getattr(
                    acquisition_cfg,
                    "order",
                    ["provider_content", "firecrawl", "crawl4ai"],
                )
            ),
            "firecrawl_enabled": getattr(firecrawl_cfg, "enabled", False),
            "firecrawl_only_main_content": getattr(
                firecrawl_cfg, "only_main_content", True
            ),
            "firecrawl_api_key": os.getenv("FIRECRAWL_API_KEY"),
            "crawl4ai_enabled": getattr(crawl4ai_cfg, "enabled", False),
            "crawl4ai_max_depth": getattr(crawl4ai_cfg, "max_depth", 1),
            "crawl4ai_max_pages": getattr(crawl4ai_cfg, "max_pages", 20),
            "crawl4ai_same_domain_only": getattr(
                crawl4ai_cfg, "same_domain_only", True
            ),
        }
    )

    if embedder is None:
        from fairlib import SentenceTransformerEmbedder

        rag_cfg = getattr(settings, "rag_system", None)
        embed_model = getattr(
            getattr(rag_cfg, "embeddings", None),
            "embedding_model",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        embedder = SentenceTransformerEmbedder(model_name=embed_model)

    retrieval_cfg = getattr(research_cfg, "retrieval", None)
    qdrant_cfg = getattr(research_cfg, "qdrant", None)
    backend = str(getattr(retrieval_cfg, "backend", "faiss") or "faiss").lower()
    store_dir = Path(index_dir or "out/research_store").resolve()
    store_dir.mkdir(parents=True, exist_ok=True)

    vector_store: AbstractVectorStore
    if backend == "qdrant":
        qdrant_url = (
            os.getenv("QDRANT_URL")
            or getattr(qdrant_cfg, "url", None)
            or "http://localhost:6333"
        )
        try:
            from fairlib.modules.memory.vector_qdrant import QdrantVectorStore

            vector_store = QdrantVectorStore(
                embedder,
                url=qdrant_url,
                api_key=os.getenv("QDRANT_API_KEY")
                or getattr(qdrant_cfg, "api_key", None),
                collection_name=getattr(qdrant_cfg, "collection", "fair_llm_web_rag"),
            )
            logger.info("Research stack using Qdrant at %s", qdrant_url)
        except (MissingExtraError, OSError, RuntimeError, ConfigurationError) as exc:
            # Qdrant must fail closed - never silently fall back to FAISS.
            raise ConfigurationError(
                "Qdrant vector store unavailable at "
                f"{qdrant_url}: {bounded(exception_text(exc), 500)}"
            ) from exc
    else:
        vector_store = FaissVectorStore(embedder=embedder, index_dir=str(store_dir))

    memory = ResearchMemoryStore(
        vector_store, persist_path=store_dir / "research_seen.json"
    )

    dense_k = int(getattr(retrieval_cfg, "dense_candidates", 50) or 50)
    sparse_k = int(getattr(retrieval_cfg, "sparse_candidates", 50) or 50)
    fused_k = int(getattr(retrieval_cfg, "fused_candidates", 40) or 40)
    final_k = int(getattr(retrieval_cfg, "final_k", 10) or 10)
    rerank_k = int(getattr(retrieval_cfg, "rerank_candidates", 40) or 40)

    supports_hybrid = bool(getattr(vector_store, "supports_hybrid_search", False))
    if supports_hybrid:
        base_retriever: AbstractRetriever = HybridDenseSparseRetriever(
            vector_store,
            dense_candidates=dense_k,
            sparse_candidates=sparse_k,
            fused_candidates=fused_k,
            dense_weight=float(getattr(retrieval_cfg, "dense_weight", 1.0) or 1.0),
            sparse_weight=float(getattr(retrieval_cfg, "sparse_weight", 1.0) or 1.0),
        )
    else:
        base_retriever = SimpleRetriever(vector_store)

    active_reranker = reranker
    if active_reranker is None and cross_encoder is not None:
        from fairlib.core.interfaces.reranker import CrossEncoderReranker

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
    else:
        retriever = base_retriever

    chunker = HierarchicalChunker()
    loop_cfg = getattr(research_cfg, "loop", None)
    quality_cfg = getattr(research_cfg, "source_quality", None)
    orchestrator = DeepResearchOrchestrator(
        federated,
        acquisition,
        memory,
        retriever,
        chunker=chunker,
        planner=ResearchQueryPlanner(llm),
        gap_analyzer=ResearchGapAnalyzer(),
        llm=llm,
        max_iterations=getattr(loop_cfg, "max_iterations", 4),
        max_search_queries=getattr(loop_cfg, "max_search_queries", 12),
        max_sources=getattr(loop_cfg, "max_sources", 40),
        max_total_pages=getattr(loop_cfg, "max_total_pages", 100),
        max_network_requests=getattr(loop_cfg, "max_network_requests", 100),
        max_results_per_domain=getattr(quality_cfg, "max_results_per_domain", 3),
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
