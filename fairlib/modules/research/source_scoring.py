"""Deterministic source quality scoring for research ingestion."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Sequence
from urllib.parse import urlparse

# Registrable-domain authority bonuses (matched on parsed hostname).
_AUTHORITY_DOMAINS = {
    "arxiv.org": 16.0,
    "nature.com": 14.0,
    "science.org": 14.0,
    "github.com": 8.0,
    "nist.gov": 20.0,
    "cdc.gov": 20.0,
    "nih.gov": 20.0,
}

_AUTHORITY_SUFFIXES = (
    (".gov", 20.0),
    (".edu", 18.0),
    (".mil", 18.0),
)

_PRIMARY_HINTS = (
    "official",
    "documentation",
    "whitepaper",
    "arxiv",
    "doi.org",
    "standard",
)


def score_source(
    item: dict[str, Any],
    query: str,
    *,
    provider_count: int = 1,
    freshness_required: bool = False,
    preferred_source_types: Sequence[str] | None = None,
    academic_required: bool = False,
    primary_source_required: bool = False,
    provider_rrf_score: float | None = None,
) -> dict[str, float]:
    """Return auditable quality component scores (query-conditioned weights)."""
    url = item.get("url") or ""
    host = registrable_domain(url)
    title = (item.get("title") or "").lower()
    snippet = (item.get("snippet") or "").lower()
    text = f"{title} {snippet}"
    query_terms = set(query.lower().split())

    relevance = 0.0
    for term in query_terms:
        relevance += text.count(term) * 2.0
    if query.lower() in text:
        relevance += 10.0
    # Raw provider scores are metadata only; prefer RRF rank signal when present.
    if provider_rrf_score is not None:
        relevance += float(provider_rrf_score) * 20.0
    else:
        # Soft fallback when RRF not available (single-provider path).
        provider_score = item.get("relevance_score")
        if isinstance(provider_score, (int, float)):
            relevance += min(5.0, float(provider_score) * 2.0)

    authority = _authority_score(host, url.lower())
    if academic_required and (
        host.endswith(".edu") or host == "arxiv.org" or "doi.org" in url.lower()
    ):
        authority += 8.0

    freshness_raw = _freshness_score(item.get("date_published"))
    freshness_weight = 1.0 if freshness_required else 0.15
    freshness = freshness_raw * freshness_weight

    provider_agreement = min(10.0, float(provider_count - 1) * 3.0)
    primary_source = (
        10.0 if any(h in url.lower() or h in text for h in _PRIMARY_HINTS) else 0.0
    )
    if primary_source_required and primary_source == 0.0:
        primary_source = -5.0

    type_bonus = 0.0
    preferred = {p.lower() for p in (preferred_source_types or ())}
    source_type = str(item.get("source_type") or "").lower()
    if preferred and source_type and source_type in preferred:
        type_bonus = 6.0

    total = (
        relevance
        + authority
        + freshness
        + provider_agreement
        + primary_source
        + type_bonus
    )
    return {
        "relevance": relevance,
        "authority": authority,
        "freshness": freshness,
        "provider_agreement": provider_agreement,
        "primary_source": primary_source,
        "type_bonus": type_bonus,
        "total": total,
    }


def registrable_domain(url: str) -> str:
    """Return lowercase hostname (best-effort registrable domain)."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def domain_from_url(url: str) -> str:
    return registrable_domain(url)


def _authority_score(host: str, url_lower: str) -> float:
    if host in _AUTHORITY_DOMAINS:
        return _AUTHORITY_DOMAINS[host]
    for suffix, bonus in _AUTHORITY_SUFFIXES:
        if host.endswith(suffix):
            return bonus
    if host.startswith("docs.") or ".docs." in host:
        return 12.0
    if host.startswith("developer.") or "developer." in host:
        return 10.0
    if "docs." in url_lower:
        return 8.0
    return 0.0


def _freshness_score(date_published: Any) -> float:
    if not date_published or not isinstance(date_published, str):
        return 0.0
    try:
        normalized = date_published.replace("Z", "+00:00")
        if re.match(r"^\d{4}$", normalized.strip()):
            year = int(normalized.strip())
            age_years = datetime.now(timezone.utc).year - year
        else:
            published = datetime.fromisoformat(normalized)
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            age_years = (datetime.now(timezone.utc) - published).days / 365.25
        if age_years <= 1:
            return 10.0
        if age_years <= 3:
            return 6.0
        if age_years <= 5:
            return 3.0
    except (ValueError, TypeError):
        return 0.0
    return 0.0
