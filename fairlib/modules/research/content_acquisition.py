"""Provider-based web content acquisition for research ingestion."""

from __future__ import annotations

import asyncio
import os
import threading
from abc import ABC, abstractmethod
from typing import Any, Sequence

import requests
from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.log import get_logger
from fairlib.modules.security.url_policy import validate_fetch_url

logger = get_logger(__name__)


class AcquiredDocument(BaseModel):
    url: str
    markdown: str
    acquisition_provider: str
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContentAcquisitionProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def network_egress(self) -> tuple[tuple[str, int], ...]:
        return ()

    @abstractmethod
    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        pass


class InlineProviderContent(ContentAcquisitionProvider):
    """Reuse search-provider raw_content without another network call."""

    @property
    def name(self) -> str:
        return "provider_content"

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        raw = kwargs.get("raw_content")
        if not raw or not str(raw).strip():
            raise ToolInvocationError(
                f"No inline content for {url}",
                tool_name="content_acquisition",
            )
        return AcquiredDocument(
            url=url,
            markdown=str(raw).strip(),
            acquisition_provider=self.name,
            title=kwargs.get("title") or "",
            metadata={"source_provider": kwargs.get("source_provider")},
        )


class FirecrawlContentProvider(ContentAcquisitionProvider):
    base_url = "https://api.firecrawl.dev/v2/scrape"

    def __init__(self, api_key: str, *, only_main_content: bool = True):
        self.api_key = api_key
        self.only_main_content = only_main_content
        self.session = requests.Session()
        self._lock = threading.Lock()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    @property
    def name(self) -> str:
        return "firecrawl"

    @property
    def network_egress(self) -> tuple[tuple[str, int], ...]:
        return (("api.firecrawl.dev", 443),)

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        validate_fetch_url(url, tool_name="firecrawl")
        payload = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": self.only_main_content,
            "removeBase64Images": True,
            "blockAds": True,
        }
        return await asyncio.to_thread(self._scrape_sync, url, payload)

    def _scrape_sync(self, url: str, payload: dict[str, Any]) -> AcquiredDocument:
        with self._lock:
            response = self.session.post(self.base_url, json=payload, timeout=30)
        if response.status_code == 429:
            raise ToolInvocationError(
                "Firecrawl rate limit exceeded", tool_name="firecrawl"
            )
        if response.status_code != 200:
            raise ToolInvocationError(
                f"Firecrawl scrape failed: {response.status_code}",
                tool_name="firecrawl",
            )
        data = response.json().get("data") or {}
        markdown = data.get("markdown") or ""
        if not markdown.strip():
            raise ToolInvocationError(
                "Firecrawl returned empty content", tool_name="firecrawl"
            )
        return AcquiredDocument(
            url=url,
            markdown=markdown.strip(),
            acquisition_provider=self.name,
            title=data.get("metadata", {}).get("title", ""),
        )


class Crawl4AIContentProvider(ContentAcquisitionProvider):
    """Optional local crawler; requires crawl4ai extra."""

    def __init__(
        self,
        *,
        max_depth: int = 1,
        max_pages: int = 20,
        same_domain_only: bool = True,
        security_manager=None,
    ):
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.same_domain_only = same_domain_only
        self.security_manager = security_manager

    @property
    def name(self) -> str:
        return "crawl4ai"

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        host, port = validate_fetch_url(url, tool_name="crawl4ai")
        if self.security_manager is not None:
            self.security_manager.validate_network_egress(host, port)
        try:
            from crawl4ai import AsyncWebCrawler
        except ImportError as exc:
            raise ToolInvocationError(
                "crawl4ai not installed; pip install 'fair-llm[web-local]'",
                tool_name="crawl4ai",
            ) from exc

        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url)
        markdown = getattr(result, "markdown", None) or getattr(
            result, "fit_markdown", ""
        )
        if not str(markdown).strip():
            raise ToolInvocationError(
                "Crawl4AI returned empty content", tool_name="crawl4ai"
            )
        return AcquiredDocument(
            url=url,
            markdown=str(markdown).strip(),
            acquisition_provider=self.name,
            title=getattr(result, "title", "") or "",
        )


class ContentAcquisitionRouter:
    """Route URL acquisition through configured providers in order."""

    def __init__(
        self,
        providers: Sequence[ContentAcquisitionProvider],
        *,
        order: Sequence[str] | None = None,
    ) -> None:
        self._providers = {p.name: p for p in providers}
        self.order = list(order or ("provider_content", "firecrawl", "crawl4ai"))

    @property
    def network_egress(self) -> tuple[tuple[str, int], ...]:
        targets = set()
        for provider in self._providers.values():
            targets.update(provider.network_egress)
        return tuple(sorted(targets))

    async def acquire(self, url: str, **context: Any) -> AcquiredDocument:
        errors: list[str] = []
        for name in self.order:
            provider = self._providers.get(name)
            if provider is None:
                continue
            try:
                return await provider.fetch(url, **context)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        raise ToolInvocationError(
            f"All acquisition providers failed for {url}: {'; '.join(errors)}",
            tool_name="content_acquisition",
        )


def build_default_acquisition_router(
    config: dict[str, Any] | None = None,
    *,
    security_manager=None,
) -> ContentAcquisitionRouter:
    cfg = config or {}
    order = cfg.get("order") or ["provider_content", "firecrawl", "crawl4ai"]
    providers: list[ContentAcquisitionProvider] = [InlineProviderContent()]
    firecrawl_key = cfg.get("firecrawl_api_key") or os.getenv("FIRECRAWL_API_KEY")
    if firecrawl_key and cfg.get("firecrawl_enabled", False):
        providers.append(
            FirecrawlContentProvider(
                firecrawl_key,
                only_main_content=cfg.get("firecrawl_only_main_content", True),
            )
        )
    if cfg.get("crawl4ai_enabled", False):
        providers.append(
            Crawl4AIContentProvider(
                max_depth=cfg.get("crawl4ai_max_depth", 1),
                max_pages=cfg.get("crawl4ai_max_pages", 20),
                same_domain_only=cfg.get("crawl4ai_same_domain_only", True),
                security_manager=security_manager,
            )
        )
    return ContentAcquisitionRouter(providers, order=order)
