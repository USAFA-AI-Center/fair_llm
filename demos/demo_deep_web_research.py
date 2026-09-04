"""Deep web research demo via build_research_stack.

Requires at least one search API key (TAVILY_API_KEY and/or EXA_API_KEY) and a
working settings.default_model chat provider (OpenAI/Anthropic/Ollama/HF).
Optional: FAIR_LLM_SETTINGS pointing at an overlay YAML (e.g. local HuggingFace
llama3-8b); demos load HuggingFace with quantized=True.
Optional: QDRANT_URL / research.retrieval.backend=qdrant for hybrid retrieval.

Run:
    export TAVILY_API_KEY="..."
    # export FAIR_LLM_SETTINGS=/path/to/overlay.yml   # if not using stock OpenAI
    python demos/demo_deep_web_research.py "What are hybrid retrieval approaches for agentic RAG?"
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings_chat_model import chat_model_from_settings

from fairlib import settings
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearcherTool
from fairlib.modules.action.tools.deep_research_tool import DeepResearchTool
from fairlib.modules.research.stack_factory import build_research_stack
from fairlib.utils.chunking import HierarchicalChunker


async def main() -> int:
    query = (
        " ".join(sys.argv[1:]).strip()
        or "What are hybrid dense-sparse retrieval approaches for agentic RAG?"
    )

    search_cfg = getattr(settings, "search_engine", None)
    tavily_key = getattr(search_cfg, "tavily_api_key", None) or os.getenv(
        "TAVILY_API_KEY"
    )
    exa_key = getattr(search_cfg, "exa_api_key", None) or os.getenv("EXA_API_KEY")
    if not tavily_key and not exa_key:
        print("Set TAVILY_API_KEY and/or EXA_API_KEY (or configure settings.yml).")
        return 1

    searcher_cfg: dict = {
        "max_results": getattr(search_cfg, "web_search_max_results", 5),
        "cache_ttl": getattr(search_cfg, "web_search_cache_ttl", 3600),
        "cache_max_size": getattr(search_cfg, "web_search_cache_max_size", 128),
    }
    if tavily_key:
        searcher_cfg["tavily_api_key"] = tavily_key
    if exa_key:
        searcher_cfg["exa_api_key"] = exa_key
        research_cfg = getattr(settings, "research", None)
        searcher_cfg["exa_content_mode"] = getattr(
            getattr(research_cfg, "exa", None), "content_mode", "text"
        )

    searcher = WebSearcherTool(searcher_cfg)
    llm = chat_model_from_settings()
    if llm is None:
        return 1
    stack = build_research_stack(
        settings,
        searcher=searcher,
        chunker=HierarchicalChunker(),
        llm=llm,
        index_dir="out/demo_deep_research_store",
    )
    tool = DeepResearchTool(
        stack.orchestrator,
        network_egress=searcher.network_egress + stack.acquisition.network_egress,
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
    print(f"Sources used:       {report.get('sources_used')}")
    print(f"Evidence items:     {report.get('evidence_items')}")
    print(f"Supported claims:   {report.get('supported_claims')}")
    print(f"Contradictions:     {report.get('contradictions')}")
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
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
