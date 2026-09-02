"""Concurrent multi-provider web search with rank-based RRF fusion."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Sequence

from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.search import SearchProvider
from fairlib.core.limits import bounded, exception_text, exception_type_name
from fairlib.core.log import get_logger
from fairlib.modules.memory.retrieval_fusion import reciprocal_rank_fusion
from fairlib.modules.memory.web_ingest import canonicalize_url
from fairlib.modules.research.source_scoring import score_source

logger = get_logger(__name__)

# Secret-bearing substrings that must never appear in observations/events/logs.
# Prefix quantifiers are finite so long letter runs stay linear-time.
_KEY_QUERY_RE = re.compile(
    r"(?i)([?&]?(?:[a-z_-]{0,64}key|token|secret|password|sig(?:nature)?|auth[a-z_]{0,64})=)[^&\s]+"
)
_USERINFO_RE = re.compile(r"(?i)(://)[^/?#@\s]+@")
# Dict-repr ('X-Goog-Api-Key': '...') and header-line (Name: value) forms only;
# query ?key=... stays with _KEY_QUERY_RE so we do not re-touch it.
_HEADER_API_KEY_RE = re.compile(
    r"(?i)("
    r"['\"](?:x-[-a-z0-9]{0,64}api[-_]?key|api[-_]?key)['\"]\s*[:=]\s*['\"]?"
    r"|(?:x-[-a-z0-9]{0,64}api[-_]?key|api[-_]?key)\s*:\s*['\"]?"
    r")[^'\"\s,}\]]+"
)
_BEARER_RE = re.compile(r"(?i)(bearer\s+)\S+")
_PATH_KEY_RE = re.compile(r"(?i)(/keys/)[^/\s?#]+")
_SCRUB_INPUT_CAP = 2000


def _scrub_provider_text(exc: BaseException) -> str:
    """Render exception text with credential-like substrings redacted."""
    text = bounded(exception_text(exc), _SCRUB_INPUT_CAP)
    text = _KEY_QUERY_RE.sub(r"\1[REDACTED]", text)
    text = _USERINFO_RE.sub(r"\1[REDACTED]@", text)
    text = _HEADER_API_KEY_RE.sub(r"\1[REDACTED]", text)
    text = _BEARER_RE.sub(r"\1[REDACTED]", text)
    text = _PATH_KEY_RE.sub(r"\1[REDACTED]", text)
    return bounded(text, _SCRUB_INPUT_CAP)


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
        self.provider_weights = {
            k.lower(): float(v) for k, v in (provider_weights or {}).items()
        }
        self.rrf_k = rrf_k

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
                    bounded(_scrub_provider_text(batch), 200),
                )
                failures.append(batch)
                continue
            default_pname = (provider.name or "unknown").lower()
            if batch:
                default_pname = (
                    batch[0].get("source_provider") or default_pname
                ).lower()
            weight = self.provider_weights.get(default_pname, 1.0)
            ranked_urls: list[str] = []
            for rank, item in enumerate(batch, start=1):
                canonical = canonicalize_url(item.get("url") or "")
                if not canonical:
                    continue
                ranked_urls.append(canonical)
                score = float(item.get("relevance_score") or 0.0)
                pname = (item.get("source_provider") or default_pname).lower()
                if canonical not in merged:
                    merged[canonical] = FederatedSearchResult(
                        title=item.get("title") or "",
                        url=item.get("url") or "",
                        snippet=item.get("snippet") or "",
                        raw_content=item.get("raw_content"),
                        date_published=item.get("date_published"),
                        author=item.get("author"),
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
                    existing.provider_ranks[pname] = rank
                    if not existing.raw_content and item.get("raw_content"):
                        existing.raw_content = item.get("raw_content")
                    if len(item.get("snippet") or "") > len(existing.snippet):
                        existing.snippet = item.get("snippet") or ""
            if ranked_urls:
                provider_rank_lists.append(ranked_urls)
                provider_weight_list.append(weight)

        # All selected providers raised - do not return empty success.
        if selected and len(failures) == len(selected):
            detail = "; ".join(
                f"{exception_type_name(e)}: {bounded(_scrub_provider_text(e), 200)}"
                for e in failures
            )
            raise ToolInvocationError(
                "All federated search providers failed",
                tool_name="research_federated_search",
                raw_output=bounded(detail, 500),
            )

        if provider_rank_lists:
            fused = reciprocal_rank_fusion(
                provider_rank_lists,
                k=self.rrf_k,
                weights=provider_weight_list,
            )
            # Recover approximate RRF score from rank position.
            rrf_by_url = {url: 1.0 / (1 + i) for i, url in enumerate(fused)}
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
        wanted = {name.lower() for name in provider_names}
        selected = []
        for provider in self.providers:
            key = provider.name.lower().replace(" ", "")
            if key in wanted or any(w in key for w in wanted):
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
