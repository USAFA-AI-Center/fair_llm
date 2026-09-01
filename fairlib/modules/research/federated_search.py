"""Concurrent multi-provider web search with merge and dedupe."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from pydantic import BaseModel, Field

from fairlib.core.log import get_logger
from fairlib.modules.action.tools.builtin_tools.web_searcher import SearchProvider
from fairlib.modules.memory.web_ingest import canonicalize_url
from fairlib.modules.research.source_scoring import score_source

logger = get_logger(__name__)


class FederatedSearchResult(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""
    raw_content: str | None = None
    date_published: str | None = None
    author: str | None = None
    source_provider: str = ""
    original_query: str = ""
    providers: list[str] = Field(default_factory=list)
    provider_scores: dict[str, float] = Field(default_factory=dict)
    relevance_score: float = 0.0
    quality: dict[str, float] = Field(default_factory=dict)


class FederatedSearch:
    """Query multiple SearchProvider backends concurrently."""

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        *,
        max_concurrency: int = 3,
    ) -> None:
        self.providers = list(providers)
        self._sem = asyncio.Semaphore(max_concurrency)

    async def search(
        self,
        query: str,
        *,
        provider_names: Sequence[str] | None = None,
        max_results_per_provider: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> list[FederatedSearchResult]:
        selected = self._select_providers(provider_names)
        tasks = [
            self._search_one(
                provider,
                query,
                max_results=max_results_per_provider,
                search_type=search_type,
                extract_content=extract_content,
            )
            for provider in selected
        ]
        batches = await asyncio.gather(*tasks, return_exceptions=True)
        merged: dict[str, FederatedSearchResult] = {}
        for batch in batches:
            if isinstance(batch, Exception):
                logger.warning("Federated provider failed: %s", batch)
                continue
            for item in batch:
                canonical = canonicalize_url(item.get("url") or "")
                if not canonical:
                    continue
                provider = item.get("source_provider") or "unknown"
                score = float(item.get("relevance_score") or 0.0)
                if canonical not in merged:
                    merged[canonical] = FederatedSearchResult(
                        title=item.get("title") or "",
                        url=item.get("url") or "",
                        snippet=item.get("snippet") or "",
                        raw_content=item.get("raw_content"),
                        date_published=item.get("date_published"),
                        author=item.get("author"),
                        source_provider=provider,
                        original_query=query,
                        providers=[provider],
                        provider_scores={provider: score},
                        relevance_score=score,
                    )
                else:
                    existing = merged[canonical]
                    if provider not in existing.providers:
                        existing.providers.append(provider)
                    existing.provider_scores[provider] = score
                    existing.relevance_score = max(existing.relevance_score, score)
                    if not existing.raw_content and item.get("raw_content"):
                        existing.raw_content = item.get("raw_content")
                    if len(item.get("snippet") or "") > len(existing.snippet):
                        existing.snippet = item.get("snippet") or ""

        results = list(merged.values())
        for result in results:
            result.quality = score_source(
                result.model_dump(),
                query,
                provider_count=len(result.providers),
            )
            result.relevance_score = result.quality["total"]
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results

    def _select_providers(
        self, provider_names: Sequence[str] | None
    ) -> list[SearchProvider]:
        if not provider_names:
            return self.providers
        wanted = {name.lower() for name in provider_names}
        selected = []
        for provider in self.providers:
            key = provider.name.lower().replace(" ", "")
            if key in wanted or any(w in key for w in wanted):
                selected.append(provider)
        return selected or self.providers

    async def _search_one(
        self,
        provider: SearchProvider,
        query: str,
        *,
        max_results: int,
        search_type: str,
        extract_content: bool,
    ) -> list[dict[str, Any]]:
        async with self._sem:
            return await asyncio.to_thread(
                provider.search,
                query,
                count=max_results,
                search_type=search_type,
                extract_content=extract_content,
            )
