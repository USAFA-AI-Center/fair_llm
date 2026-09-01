"""Tests for deterministic source quality scoring."""

from __future__ import annotations

from fairlib.modules.research.source_scoring import domain_from_url, score_source


def test_score_source_rewards_authority_and_agreement():
    item = {
        "url": "https://www.nasa.gov/climate/data",
        "title": "Climate dataset",
        "snippet": "Official climate dataset download api",
        "relevance_score": 0.2,
        "date_published": "2025-06-01T00:00:00Z",
    }
    quality = score_source(item, "climate dataset api", provider_count=2)
    assert quality["authority"] >= 20
    assert quality["provider_agreement"] > 0
    assert quality["primary_source"] > 0
    assert quality["freshness"] > 0
    assert quality["total"] > quality["relevance"]


def test_domain_from_url():
    assert domain_from_url("https://Docs.Example.COM/path") == "docs.example.com"
