"""Provider-based web content acquisition for research ingestion."""

from __future__ import annotations

import asyncio
import inspect
import os
import threading
from abc import ABC, abstractmethod
from typing import Any, Sequence
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from fairlib.core.errors import (
    ConfigurationError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.limits import bounded, scrub_provider_text
from fairlib.core.log import get_logger
from fairlib.core.text_hygiene import strip_invisible_text
from fairlib.modules.memory.web_ingest import canonicalize_url
from fairlib.modules.security.url_policy import (
    validate_declared_egress,
    validate_fetch_egress,
    validate_url_syntax,
)

logger = get_logger(__name__)

_DEFAULT_TIMEOUT = 30
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024


def _url_for_fetch(url: str) -> str:
    """URL for policy validation and third-party fetchers (no secrets).

    When canonicalize_url cannot normalize the URL, return empty rather than
    the raw credential-bearing string.
    """
    cleaned = strip_invisible_text(url).strip()
    return canonicalize_url(cleaned)


def _validate_inline_url(url: str, *, tool_name: str) -> tuple[str, int]:
    """Syntax/scheme/host checks without DNS (no outbound fetch)."""
    return validate_url_syntax(url, tool_name=tool_name)


def _signature_has_var_keyword(func: Any) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )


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

    @property
    def opens_sockets(self) -> bool:
        return True

    @property
    def validates_own_egress(self) -> bool:
        return False

    @abstractmethod
    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        pass


class InlineProviderContent(ContentAcquisitionProvider):
    """Reuse search-provider raw_content without another network call."""

    def __init__(self, *, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self.max_bytes = max_bytes

    @property
    def name(self) -> str:
        return "provider_content"

    @property
    def opens_sockets(self) -> bool:
        return False

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        # Inline reuse does not fetch; skip DNS so offline tests stay deterministic.
        url = _url_for_fetch(url)
        _validate_inline_url(url, tool_name="content_acquisition")
        raw = kwargs.get("raw_content")
        if not raw or not str(raw).strip():
            raise ToolInvocationError(
                f"No inline content for {url}",
                tool_name="content_acquisition",
            )
        text = str(raw).strip()
        if len(text.encode("utf-8")) > self.max_bytes:
            raise ToolInvocationError(
                "Inline content too large",
                tool_name="content_acquisition",
            )
        return AcquiredDocument(
            url=url,
            markdown=text,
            acquisition_provider=self.name,
            title=kwargs.get("title") or "",
            metadata={"source_provider": kwargs.get("source_provider")},
        )


class FirecrawlContentProvider(ContentAcquisitionProvider):
    base_url = "https://api.firecrawl.dev/v2/scrape"

    def __init__(
        self,
        api_key: str,
        *,
        only_main_content: bool = True,
        timeout: int = _DEFAULT_TIMEOUT,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        security_manager=None,
    ):
        self.api_key = api_key
        self.only_main_content = only_main_content
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.security_manager = security_manager
        self._session = None
        self._lock = threading.Lock()

    def _session_get(self):
        if self._session is None:
            import requests

            session = requests.Session()
            session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
            )
            self._session = session
        return self._session

    @property
    def name(self) -> str:
        return "firecrawl"

    @property
    def validates_own_egress(self) -> bool:
        return True

    @property
    def network_egress(self) -> tuple[tuple[str, int], ...]:
        return (("api.firecrawl.dev", 443),)

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        # DNS/egress validation runs inside the worker thread on the cleaned URL.
        return await asyncio.to_thread(self._scrape_sync, url)

    def _scrape_sync(self, url: str) -> AcquiredDocument:
        import requests

        url = _url_for_fetch(url)
        validate_fetch_egress(
            url, tool_name="firecrawl", security_manager=self.security_manager
        )
        payload = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": self.only_main_content,
            "removeBase64Images": True,
            "blockAds": True,
        }
        try:
            with self._lock:
                response = self._session_get().post(
                    self.base_url, json=payload, timeout=self.timeout
                )
        except requests.Timeout as exc:
            raise ToolInvocationError(
                "Firecrawl timed out", tool_name="firecrawl"
            ) from exc
        except requests.RequestException as exc:
            raise ToolInvocationError(
                f"Firecrawl network error: {bounded(scrub_provider_text(exc), 200)}",
                tool_name="firecrawl",
            ) from exc
        if response.status_code == 429:
            raise ToolInvocationError(
                "Firecrawl rate limit exceeded", tool_name="firecrawl"
            )
        if response.status_code != 200:
            raise ToolInvocationError(
                f"Firecrawl scrape failed: {response.status_code}",
                tool_name="firecrawl",
            )
        if len(response.content) > self.max_bytes:
            raise ToolInvocationError(
                "Firecrawl response too large", tool_name="firecrawl"
            )
        try:
            payload = response.json()
        except (ValueError, RecursionError) as exc:
            # JSONDecodeError subclasses ValueError; RecursionError is not.
            raise ToolInvocationError(
                "Firecrawl returned invalid JSON",
                tool_name="firecrawl",
            ) from exc
        if not isinstance(payload, dict):
            raise ToolInvocationError(
                "Firecrawl returned invalid JSON",
                tool_name="firecrawl",
            )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ToolInvocationError(
                "Firecrawl returned invalid JSON",
                tool_name="firecrawl",
            )
        markdown = data.get("markdown") or ""
        if not isinstance(markdown, str):
            raise ToolInvocationError(
                "Firecrawl returned invalid JSON",
                tool_name="firecrawl",
            )
        if not markdown.strip():
            raise ToolInvocationError(
                "Firecrawl returned empty content", tool_name="firecrawl"
            )
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        title = metadata.get("title", "") or ""
        if not isinstance(title, str):
            raise ToolInvocationError(
                "Firecrawl returned invalid JSON",
                tool_name="firecrawl",
            )
        return AcquiredDocument(
            url=url,
            markdown=markdown.strip(),
            acquisition_provider=self.name,
            title=title,
        )


class Crawl4AIContentProvider(ContentAcquisitionProvider):
    """Optional local crawler; requires crawl4ai extra.

    Supports bounded same-origin deep crawl with per-hop URL validation.
    When map_urls is provided in kwargs, only those candidates are fetched
    (map -> targeted extract).
    """

    def __init__(
        self,
        *,
        max_depth: int = 1,
        max_pages: int = 20,
        same_domain_only: bool = True,
        path_allowlist: Sequence[str] | None = None,
        path_denylist: Sequence[str] | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        security_manager=None,
    ):
        self.max_depth = max_depth
        self.max_pages = max_pages
        self.same_domain_only = same_domain_only
        self.path_allowlist = list(path_allowlist or ())
        self.path_denylist = list(path_denylist or ())
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.security_manager = security_manager

    @property
    def name(self) -> str:
        return "crawl4ai"

    @property
    def validates_own_egress(self) -> bool:
        return True

    def _path_allowed(self, url: str) -> bool:
        path = urlparse(url).path or "/"
        for denied in self.path_denylist:
            if denied and denied in path:
                return False
        if not self.path_allowlist:
            return True
        return any(allowed in path for allowed in self.path_allowlist)

    async def fetch(self, url: str, **kwargs: Any) -> AcquiredDocument:
        url = _url_for_fetch(url)
        await asyncio.to_thread(
            validate_fetch_egress,
            url,
            tool_name="crawl4ai",
            security_manager=self.security_manager,
        )
        seed = _url_for_fetch(str(kwargs.get("seed_url") or url))
        seed_host = (urlparse(seed).hostname or "").lower()
        if self.same_domain_only:
            base_host = (urlparse(url).hostname or "").lower()
            if base_host and seed_host and base_host != seed_host:
                raise ToolInvocationError(
                    f"Crawl4AI same_domain_only blocked cross-domain fetch: {url}",
                    tool_name="crawl4ai",
                    kind=ToolInvocationError.Kind.EGRESS_DENIED,
                )
        if not self._path_allowed(url):
            raise ToolInvocationError(
                f"Crawl4AI path filter blocked: {url}",
                tool_name="crawl4ai",
                kind=ToolInvocationError.Kind.EGRESS_DENIED,
            )

        map_urls = kwargs.get("map_urls")
        targets = [url]
        if map_urls:
            cleaned_maps = [_url_for_fetch(str(u)) for u in map_urls]
            targets = [url] + [u for u in cleaned_maps if u != url]
            targets = targets[: max(1, self.max_pages)]

        try:
            from crawl4ai import AsyncWebCrawler
        except ImportError as exc:
            raise ToolInvocationError(
                "crawl4ai not installed; pip install 'fair-llm[web-local]'",
                tool_name="crawl4ai",
            ) from exc

        parts: list[str] = []
        title = ""
        final_url = url
        # Deep crawl capped at depth=0/pages=1 until per-hop
        # validate_fetch_url exists on crawler-discovered URLs; then honor
        # self.max_depth / self.max_pages.
        depth = 0
        pages = 1

        async with AsyncWebCrawler() as crawler:
            if not _signature_has_var_keyword(crawler.arun):
                raise ConfigurationError(
                    "Installed crawl4ai cannot disable redirects "
                    "(AsyncWebCrawler.arun has no **kwargs)."
                )
            for target in targets:
                try:
                    await asyncio.to_thread(
                        validate_fetch_egress,
                        target,
                        tool_name="crawl4ai",
                        security_manager=self.security_manager,
                    )
                except ToolInvocationError:
                    continue
                if self.same_domain_only:
                    host = (urlparse(target).hostname or "").lower()
                    if seed_host and host and host != seed_host:
                        continue
                if not self._path_allowed(target):
                    continue
                try:
                    result = await asyncio.wait_for(
                        crawler.arun(
                            target,
                            max_depth=0,
                            max_pages=1,
                            follow_redirects=False,
                        ),
                        timeout=self.timeout,
                    )
                except TypeError as exc:
                    raise ConfigurationError(
                        "Crawl4AI rejected follow_redirects=False"
                    ) from exc
                except TimeoutError:
                    continue
                markdown = getattr(result, "markdown", None) or getattr(
                    result, "fit_markdown", ""
                )
                text = str(markdown).strip()
                if not text:
                    continue
                if len(text.encode("utf-8")) > self.max_bytes:
                    raise ToolInvocationError(
                        "Crawl4AI content too large", tool_name="crawl4ai"
                    )
                candidate_url = _url_for_fetch(
                    str(getattr(result, "url", None) or target)
                )
                await asyncio.to_thread(
                    validate_fetch_egress,
                    candidate_url,
                    tool_name="crawl4ai",
                    security_manager=self.security_manager,
                )
                if self.same_domain_only:
                    cand_host = (urlparse(candidate_url).hostname or "").lower()
                    if seed_host and cand_host and cand_host != seed_host:
                        continue
                parts.append(text)
                title = title or (getattr(result, "title", "") or "")
                final_url = candidate_url
                if map_urls is None:
                    break

        if not parts:
            raise ToolInvocationError(
                "Crawl4AI returned empty content", tool_name="crawl4ai"
            )
        return AcquiredDocument(
            url=final_url if map_urls is None else url,
            markdown="\n\n".join(parts),
            acquisition_provider=self.name,
            title=title,
            metadata={
                "max_depth": depth,
                "max_pages": pages,
                "mapped_pages": len(parts),
            },
        )


class ContentAcquisitionRouter:
    """Route URL acquisition through configured providers in order."""

    def __init__(
        self,
        providers: Sequence[ContentAcquisitionProvider],
        *,
        order: Sequence[str] | None = None,
        security_manager=None,
    ) -> None:
        self._providers = {p.name: p for p in providers}
        self.order = list(order or ("provider_content", "firecrawl", "crawl4ai"))
        self.security_manager = security_manager
        self.last_network_attempts = 0

    @property
    def network_egress(self) -> tuple[tuple[str, int], ...]:
        targets = set()
        for provider in self._providers.values():
            targets.update(provider.network_egress)
        return tuple(sorted(targets))

    async def acquire(self, url: str, **context: Any) -> AcquiredDocument:
        self.last_network_attempts = 0
        cleaned = _url_for_fetch(url) or url
        validate_declared_egress(
            cleaned,
            tool_name="content_acquisition",
            security_manager=self.security_manager,
        )
        errors: list[str] = []
        for name in self.order:
            provider = self._providers.get(name)
            if provider is None:
                continue
            if getattr(provider, "opens_sockets", True):
                self.last_network_attempts += 1
                if not getattr(provider, "validates_own_egress", False):
                    validate_fetch_egress(
                        cleaned,
                        tool_name="content_acquisition",
                        security_manager=self.security_manager,
                    )
            try:
                acquired = await provider.fetch(cleaned, **context)
                acquired.metadata["network_attempts"] = self.last_network_attempts
                return acquired
            except ToolInvocationError as exc:
                if (
                    isinstance(exc, NetworkEgressDeniedError)
                    or exc.kind == ToolInvocationError.Kind.EGRESS_DENIED
                ):
                    raise
                errors.append(f"{name}: {bounded(scrub_provider_text(exc), 200)}")
            except (asyncio.TimeoutError, OSError) as exc:
                errors.append(f"{name}: {bounded(scrub_provider_text(exc), 200)}")
        raise ToolInvocationError(
            f"All acquisition providers failed for "
            f"{bounded(scrub_provider_text(cleaned), 200)}: "
            f"{'; '.join(errors)}",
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
                security_manager=security_manager,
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
    return ContentAcquisitionRouter(
        providers, order=order, security_manager=security_manager
    )
