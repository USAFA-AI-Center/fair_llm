"""Deterministic source quality scoring for research ingestion."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

_AUTHORITY_BONUS = {
    ".gov": 20,
    ".edu": 18,
    "arxiv.org": 16,
    "nature.com": 14,
    "science.org": 14,
    "github.com": 8,
    "docs.": 12,
    "developer.": 10,
}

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
) -> dict[str, float]:
    """Return auditable quality component scores."""
    url = (item.get("url") or "").lower()
    title = (item.get("title") or "").lower()
    snippet = (item.get("snippet") or "").lower()
    text = f"{title} {snippet}"
    query_terms = set(query.lower().split())

    relevance = 0.0
    for term in query_terms:
        relevance += text.count(term) * 2.0
    if query.lower() in text:
        relevance += 10.0
    provider_score = item.get("relevance_score")
    if isinstance(provider_score, (int, float)):
        relevance += float(provider_score) * 5.0

    authority = 0.0
    for pattern, bonus in _AUTHORITY_BONUS.items():
        if pattern in url:
            authority = max(authority, float(bonus))

    freshness = _freshness_score(item.get("date_published"))
    provider_agreement = min(10.0, float(provider_count - 1) * 3.0)
    primary_source = 10.0 if any(h in url or h in text for h in _PRIMARY_HINTS) else 0.0

    total = relevance + authority + freshness + provider_agreement + primary_source
    return {
        "relevance": relevance,
        "authority": authority,
        "freshness": freshness,
        "provider_agreement": provider_agreement,
        "primary_source": primary_source,
        "total": total,
    }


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


def domain_from_url(url: str) -> str:
    return (urlparse(url).hostname or "").lower()
