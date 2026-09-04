"""Live Web-to-RAG: search, ingest, retrieve, and verify citations.

Requires TAVILY_API_KEY (or tavily_api_key in settings.yml) and a working
settings.default_model chat provider. Optional FAIR_LLM_SETTINGS overlay;
HuggingFace demos load with quantized=True via settings_chat_model.

Run:
    export TAVILY_API_KEY="..."
    # export FAIR_LLM_SETTINGS=/path/to/overlay.yml   # if not using stock OpenAI
    python demos/demo_web_to_rag.py "What are the latest approaches to agentic RAG?"
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentence_transformers import CrossEncoder
from settings_chat_model import chat_model_from_settings

from fairlib import (
    CitationVerifier,
    Message,
    RAGQueryTool,
    SentenceTransformerEmbedder,
    SimpleRetriever,
    WebRAGIngestor,
    settings,
)
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.rag_tool import RAGQueryInput
from fairlib.modules.memory.retriever_rerank import CrossEncoderRerankingRetriever
from fairlib.modules.memory.vector_faiss import FaissVectorStore
from fairlib.utils.chunking import resolve_chunking_strategy


async def main() -> int:
    query = (
        " ".join(sys.argv[1:]).strip()
        or "What are the latest approaches to agentic RAG?"
    )

    tavily_key = settings.search_engine.tavily_api_key or os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        print("Set TAVILY_API_KEY or search_engine.tavily_api_key in settings.yml.")
        return 1

    searcher = WebSearcherTool(
        {
            "tavily_api_key": tavily_key,
            "search_depth": settings.search_engine.web_search_depth,
            "max_results": settings.search_engine.web_search_max_results,
            "cache_ttl": settings.search_engine.web_search_cache_ttl,
            "cache_max_size": settings.search_engine.web_search_cache_max_size,
        }
    )

    rag_cfg = getattr(settings, "rag_system", None)
    embed_model = getattr(
        getattr(rag_cfg, "embeddings", None),
        "embedding_model",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    cross_model = getattr(
        getattr(rag_cfg, "embeddings", None),
        "cross_encoder_model",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    index_dir = Path("out/demo_web_rag_store").resolve()
    index_dir.mkdir(parents=True, exist_ok=True)

    embedder = SentenceTransformerEmbedder(model_name=embed_model)
    store = FaissVectorStore(embedder=embedder, index_dir=str(index_dir))
    ingestor = WebRAGIngestor(
        searcher,
        store,
        chunker=resolve_chunking_strategy("semantic"),
    )

    print("Web ingestion")
    print("---------------")
    report = await ingestor.aingest(query)
    print(f"Sources discovered: {report.discovered}")
    print(f"Sources indexed:    {report.indexed_sources}")
    print(f"Chunks indexed:     {report.indexed_chunks}")
    print(f"Duplicates:         {report.duplicate_sources}")
    print(f"Skipped:            {report.skipped_sources}")
    if report.failures:
        print(f"Failures:           {report.failures}")
        return 1

    base = SimpleRetriever(store)
    reranker = CrossEncoderRerankingRetriever(
        base=base,
        cross_encoder=CrossEncoder(cross_model),
        rerank_k=25,
    )
    rag = RAGQueryTool(reranker, top_k=6)
    rag.reset_grounding()

    print("\nKnowledge-base query")
    print("--------------------")
    output = await rag.acall(RAGQueryInput(query=query))
    print(output.render())

    ctx = rag.grounded_context
    if ctx:
        for source in ctx.sources:
            locator = source.locator or source.metadata.get("url", "unknown")
            print(f"\n{source.marker} Source: {locator}")

        llm = chat_model_from_settings()
        if llm is None:
            return 1
        prompt = (
            "Answer using only the numbered sources. Cite as [S#].\n\n"
            + output.render()
        )
        answer = (
            await llm.ainvoke([Message(role="user", content=prompt)])
        ).content or ""
        print("\nModel answer")
        print("------------")
        print(answer)
        verification = CitationVerifier().verify(answer, ctx)
        print(
            f"\nCitation verification fabrication rate: {verification.fabrication_rate}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
