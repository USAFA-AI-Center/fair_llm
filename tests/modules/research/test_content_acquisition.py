"""Tests for content acquisition providers and router."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    FirecrawlContentProvider,
    InlineProviderContent,
)


@pytest.mark.asyncio
async def test_inline_provider_uses_search_content():
    provider = InlineProviderContent()
    doc = await provider.fetch(
        "https://example.com/a",
        raw_content="Inline page body",
        title="Title",
        source_provider="exa",
    )
    assert doc.markdown == "Inline page body"
    assert doc.acquisition_provider == "provider_content"


@pytest.mark.asyncio
async def test_router_prefers_inline_then_firecrawl(monkeypatch):
    from fairlib.modules.research.content_acquisition import AcquiredDocument

    inline = InlineProviderContent()
    firecrawl = FirecrawlContentProvider("key")

    def fake_scrape(self, url, payload):
        return AcquiredDocument(
            url=url,
            markdown="firecrawl body",
            acquisition_provider="firecrawl",
        )

    monkeypatch.setattr(FirecrawlContentProvider, "_scrape_sync", fake_scrape)

    router = ContentAcquisitionRouter(
        [inline, firecrawl], order=["provider_content", "firecrawl"]
    )
    doc = await router.acquire("https://example.com/x", raw_content="inline wins")
    assert doc.markdown == "inline wins"

    doc2 = await router.acquire("https://example.com/y")
    assert doc2.markdown == "firecrawl body"


def test_firecrawl_egress():
    provider = FirecrawlContentProvider("key")
    assert provider.network_egress == (("api.firecrawl.dev", 443),)


@pytest.mark.asyncio
async def test_router_raises_when_all_fail():
    router = ContentAcquisitionRouter([InlineProviderContent()])
    with pytest.raises(ToolInvocationError, match="All acquisition providers failed"):
        await router.acquire("https://example.com/none")
