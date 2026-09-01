"""Deep web research demo: federated search -> acquire -> hybrid retrieve -> grounded answer.

Requires at least one search API key (TAVILY_API_KEY and/or EXA_API_KEY).
Optional: QDRANT_URL for hybrid retrieval (falls back to in-memory FAISS if unset).

Run:
    export TAVILY_API_KEY="..."
    export EXA_API_KEY="..."
    python demos/demo_deep_web_research.py "What are hybrid retrieval approaches for agentic RAG?"
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from fairlib import SentenceTransformerEmbedder, settings
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.deep_research_tool import DeepResearchTool
from fairlib.modules.memory.hybrid_retriever import HybridDenseSparseRetriever
from fairlib.modules.memory.research_memory import ResearchMemoryStore
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.modules.research.content_acquisition import (
    build_default_acquisition_router,
)
from fairlib.modules.research.federated_search import FederatedSearch
from fairlib.modules.research.orchestrator import DeepResearchOrchestrator
from fairlib.utils.chunking import resolve_chunking_strategy


async def main() -> None:
    query = (
        " ".join(sys.argv[1:]).strip()
        or "What are hybrid dense-sparse retrieval approaches for agentic RAG?"
    )

    research_cfg = getattr(settings, "research", None)
    tavily_key = settings.search_engine.tavily_api_key or os.getenv("TAVILY_API_KEY")
    exa_key = settings.search_engine.exa_api_key or os.getenv("EXA_API_KEY")
    if not tavily_key and not exa_key:
        print("Set TAVILY_API_KEY and/or EXA_API_KEY (or configure settings.yml).")
        sys.exit(1)

    searcher_cfg = {
        "max_results": settings.search_engine.web_search_max_results,
        "cache_ttl": settings.search_engine.web_search_cache_ttl,
        "cache_max_size": settings.search_engine.web_search_cache_max_size,
    }
    if tavily_key:
        searcher_cfg["tavily_api_key"] = tavily_key
    if exa_key:
        searcher_cfg["exa_api_key"] = exa_key
        searcher_cfg["exa_content_mode"] = getattr(
            getattr(research_cfg, "exa", None), "content_mode", "text"
        )

    searcher = WebSearcherTool(searcher_cfg)
    federated = FederatedSearch(searcher.providers)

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

    rag_cfg = getattr(settings, "rag_system", None)
    embed_model = getattr(
        getattr(rag_cfg, "embeddings", None),
        "embedding_model",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    embedder = SentenceTransformerEmbedder(model_name=embed_model)

    index_dir = Path("out/demo_deep_research_store").resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    vector_store = FaissVectorStore(embedder=embedder, index_dir=str(index_dir))
    memory = ResearchMemoryStore(vector_store)
    retriever = (
        HybridDenseSparseRetriever(vector_store)
        if hasattr(vector_store, "hybrid_search")
        else None
    )
    if retriever is None:
        from fairlib import SimpleRetriever

        retriever = SimpleRetriever(vector_store)

    loop_cfg = getattr(research_cfg, "loop", None)
    quality_cfg = getattr(research_cfg, "source_quality", None)
    orchestrator = DeepResearchOrchestrator(
        federated,
        acquisition,
        memory,
        retriever,
        chunker=resolve_chunking_strategy("semantic"),
        max_iterations=getattr(loop_cfg, "max_iterations", 4),
        max_search_queries=getattr(loop_cfg, "max_search_queries", 12),
        max_sources=getattr(loop_cfg, "max_sources", 40),
        max_total_pages=getattr(loop_cfg, "max_total_pages", 100),
        max_network_requests=getattr(loop_cfg, "max_network_requests", 100),
        max_results_per_domain=getattr(quality_cfg, "max_results_per_domain", 3),
    )

    tool = DeepResearchTool(
        orchestrator,
        network_egress=searcher.network_egress + acquisition.network_egress,
    )

    print("Deep Web Research")
    print("=================")
    print(f"Query: {query}\n")

    output = await tool.acall(tool.input_schema(query=query, freshness_required=False))
    report = json.loads(output.render())

    print(f"Stop reason:        {report.get('stop_reason')}")
    print(f"Iterations:         {report.get('iterations')}")
    print(f"Search queries:     {len(report.get('search_queries_run') or [])}")
    print(f"Sources discovered: {report.get('sources_discovered')}")
    print(f"Sources acquired:   {report.get('sources_acquired')}")
    print(f"Evidence items:     {report.get('evidence_items')}")
    print(f"Supported claims:   {report.get('supported_claims')}")
    print(f"Unsupported claims: {report.get('unsupported_claims')}")
    print("\nAnswer")
    print("------")
    print(report.get("answer") or "(no answer)")
    citations = report.get("citations") or []
    if citations:
        print("\nCitations")
        print("---------")
        for url in citations:
            print(f"- {url}")


if __name__ == "__main__":
    asyncio.run(main())
