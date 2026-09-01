"""Tests for federated multi-provider search."""

from __future__ import annotations

import pytest

from fairlib.modules.action.tools.builtin_tools.web_searcher import SearchProvider
from fairlib.modules.research.federated_search import FederatedSearch


class _StubProvider(SearchProvider):
    def __init__(self, name: str, results: list[dict], *, exc: Exception | None = None):
        self._name = name
        self._results = results
        self._exc = exc

    @property
    def name(self) -> str:
        return self._name

    @property
    def network_egress(self):
        return (("stub.example", 443),)

    def search(self, query: str, **kwargs):
        if self._exc:
            raise self._exc
        return self._results


@pytest.mark.asyncio
async def test_federated_search_merges_and_dedupes():
    tavily = _StubProvider(
        "Tavily",
        [
            {
                "title": "A",
                "url": "https://example.com/page",
                "snippet": "short",
                "raw_content": "content a",
                "source_provider": "tavily",
                "relevance_score": 0.8,
            }
        ],
    )
    exa = _StubProvider(
        "Exa",
        [
            {
                "title": "A longer",
                "url": "https://example.com/page",
                "snippet": "longer snippet text",
                "raw_content": None,
                "source_provider": "exa",
                "relevance_score": 0.9,
            }
        ],
    )
    fs = FederatedSearch([tavily, exa])
    results = await fs.search("topic", extract_content=True)
    assert len(results) == 1
    merged = results[0]
    assert set(merged.providers) == {"tavily", "exa"}
    assert merged.raw_content == "content a"
    assert len(merged.snippet) > len("short")
    assert merged.quality["provider_agreement"] > 0


@pytest.mark.asyncio
async def test_federated_search_tolerates_provider_failure():
    ok = _StubProvider(
        "Tavily",
        [
            {
                "title": "X",
                "url": "https://x.gov/doc",
                "snippet": "gov",
                "source_provider": "tavily",
            }
        ],
    )
    bad = _StubProvider("Exa", [], exc=RuntimeError("down"))
    fs = FederatedSearch([ok, bad])
    results = await fs.search("topic")
    assert len(results) == 1
    assert results[0].url.endswith("/doc")


@pytest.mark.asyncio
async def test_federated_search_filters_by_provider_name():
    tavily = _StubProvider(
        "Tavily",
        [
            {
                "title": "T",
                "url": "https://t.example/a",
                "snippet": "t",
                "source_provider": "tavily",
            }
        ],
    )
    exa = _StubProvider(
        "Exa",
        [
            {
                "title": "E",
                "url": "https://e.example/b",
                "snippet": "e",
                "source_provider": "exa",
            }
        ],
    )
    fs = FederatedSearch([tavily, exa])
    results = await fs.search("topic", provider_names=["exa"])
    assert len(results) == 1
    assert results[0].source_provider == "exa"
