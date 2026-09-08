"""Concurrent multi-provider web search with rank-based RRF fusion."""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

from pydantic import BaseModel, Field, ValidationError

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.search import SearchProvider
from fairlib.core.limits import (
    bounded,
    exception_type_name,
    optional_float,
    optional_str,
    scrub_provider_text,
)
from fairlib.core.log import get_logger
from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion_scores
from fairlib.modules.memory.web_ingest import canonicalize_url
from fairlib.modules.research.source_scoring import score_source
from fairlib.modules.security.url_policy import validate_url_syntax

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
    provider_ranks: dict[str, int] = Field(default_factory=dict)
    relevance_score: float = 0.0
    rrf_score: float = 0.0
    quality: dict[str, float] = Field(default_factory=dict)


class FederatedSearch:
    """Query multiple SearchProvider backends concurrently."""

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        *,
        max_concurrency: int = 3,
        provider_weights: dict[str, float] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.providers = list(providers)
        self._sem = asyncio.Semaphore(max_concurrency)
        weights: dict[str, float] = {}
        for k, v in (provider_weights or {}).items():
            key = k.lower()
            val = float(v)
            weights[key] = val
            compact = key.replace(" ", "")
            if compact not in weights:
                weights[compact] = val
        self.provider_weights = weights
        self.rrf_k = rrf_k

    def _weight_for(self, provider: SearchProvider, source_key: str) -> float:
        """Resolve RRF weight via provider.name and/or source_provider aliases."""
        if not self.provider_weights:
            return 1.0
        candidates: list[str] = []
        name = (provider.name or "").lower()
        if name:
            candidates.append(name)
            candidates.append(name.replace(" ", ""))
        sk = (source_key or "").lower()
        if sk:
            candidates.append(sk)
            candidates.append(sk.replace(" ", ""))
        for key in candidates:
            if key in self.provider_weights:
                return self.provider_weights[key]
        return 1.0

    async def search(
        self,
        query: str,
        *,
        provider_names: Sequence[str] | None = None,
        max_results_per_provider: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
        freshness_required: bool = False,
        preferred_source_types: Sequence[str] | None = None,
        academic_required: bool = False,
        primary_source_required: bool = False,
    ) -> list[FederatedSearchResult]:
        selected = self.select_providers(provider_names)
        if provider_names and not selected:
            unmatched = [str(n) for n in provider_names]
            raise ConfigurationError(
                f"No federated search providers matched names: {unmatched}"
            )
        if not selected:
            raise ConfigurationError("FederatedSearch has no providers configured")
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

        # Per-provider ranked URL lists for RRF (ignore incomparable raw scores).
        provider_rank_lists: list[list[str]] = []
        provider_weight_list: list[float] = []
        merged: dict[str, FederatedSearchResult] = {}
        failures: list[Exception] = []

        for provider, batch in zip(selected, batches):
            if isinstance(batch, Exception):
                logger.warning(
                    "Federated provider failed: %s: %s",
                    exception_type_name(batch),
                    bounded(scrub_provider_text(batch), 200),
                )
                failures.append(batch)
                continue
            if not isinstance(batch, (list, tuple)):
                logger.warning(
                    "Federated provider returned a non-list batch: %s",
                    type(batch).__name__,
                )
                failures.append(
                    TypeError(f"{type(batch).__name__} is not a result list")
                )
                continue
            default_pname = (provider.name or "unknown").lower()
            for probe in batch or ():
                if isinstance(probe, dict):
                    hinted = optional_str(probe.get("source_provider"))
                    if hinted:
                        default_pname = hinted.lower()
                        break
            weight = self._weight_for(provider, default_pname)
            ranked_urls: list[str] = []
            seen_in_batch: set[str] = set()
            usable_rank = 0
            for item in batch:
                if not isinstance(item, dict):
                    continue
                canonical = canonicalize_url(optional_str(item.get("url")) or "")
                if not canonical:
                    logger.warning(
                        "Federated merge dropped a non-http URL from %s",
                        default_pname,
                    )
                    continue
                try:
                    validate_url_syntax(canonical, tool_name="federated_search")
                except ToolInvocationError:
                    logger.warning(
                        "Federated merge dropped a denied URL from %s",
                        default_pname,
                    )
                    continue
                usable_rank += 1
                rank = usable_rank
                score = optional_float(item.get("relevance_score")) or 0.0
                pname = (
                    optional_str(item.get("source_provider")) or default_pname
                ).lower()
                title = optional_str(item.get("title")) or ""
                snippet = optional_str(item.get("snippet")) or ""
                raw_content = optional_str(item.get("raw_content"))
                first_in_batch = canonical not in seen_in_batch
                try:
                    if canonical not in merged:
                        merged[canonical] = FederatedSearchResult(
                            title=title,
                            url=canonical,
                            snippet=snippet,
                            raw_content=raw_content,
                            date_published=optional_str(item.get("date_published")),
                            author=optional_str(item.get("author")),
                            source_provider=pname,
                            original_query=query,
                            providers=[pname],
                            provider_scores={pname: score},
                            provider_ranks={pname: rank},
                            relevance_score=score,
                        )
                    else:
                        existing = merged[canonical]
                        if pname not in existing.providers:
                            existing.providers.append(pname)
                        existing.provider_scores[pname] = score
                        if first_in_batch:
                            existing.provider_ranks[pname] = rank
                        if not existing.raw_content and raw_content:
                            existing.raw_content = raw_content
                        if len(snippet) > len(existing.snippet):
                            existing.snippet = snippet
                except (ValidationError, TypeError, ValueError):
                    continue
                if first_in_batch:
                    seen_in_batch.add(canonical)
                    ranked_urls.append(canonical)
            if ranked_urls:
                provider_rank_lists.append(ranked_urls)
                provider_weight_list.append(weight)

        # All selected providers raised - do not return empty success.
        if selected and len(failures) == len(selected):
            detail = "; ".join(
                f"{exception_type_name(e)}: {bounded(scrub_provider_text(e), 200)}"
                for e in failures
            )
            raise ToolInvocationError(
                "All federated search providers failed",
                tool_name="research_federated_search",
                raw_output=bounded(detail, 500),
            )

        if provider_rank_lists:
            rrf_by_url = reciprocal_rank_fusion_scores(
                provider_rank_lists,
                k=self.rrf_k,
                weights=provider_weight_list,
            )
        else:
            rrf_by_url = {}

        results = list(merged.values())
        for result in results:
            canonical = canonicalize_url(result.url)
            result.rrf_score = float(rrf_by_url.get(canonical, 0.0))
            result.quality = score_source(
                result.model_dump(),
                query,
                provider_count=len(result.providers),
                freshness_required=freshness_required,
                preferred_source_types=preferred_source_types,
                academic_required=academic_required,
                primary_source_required=primary_source_required,
                provider_rrf_score=result.rrf_score,
            )
            result.relevance_score = result.quality["total"]
        results.sort(key=lambda r: (r.relevance_score, r.rrf_score), reverse=True)
        return results

    def select_providers(
        self, provider_names: Sequence[str] | None
    ) -> list[SearchProvider]:
        if not provider_names:
            return self.providers
        wanted = {
            str(name).lower().replace(" ", "")
            for name in provider_names
            if str(name).strip()
        }
        selected = []
        for provider in self.providers:
            key = provider.name.lower().replace(" ", "")
            if key in wanted:
                selected.append(provider)
        # Explicit names that match nothing must not fall back to all.
        return selected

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
