"""Tests for content acquisition providers and router."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.modules.research.content_acquisition import (
    ContentAcquisitionRouter,
    Crawl4AIContentProvider,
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
async def test_inline_provider_rejects_oversized_raw_content():
    """Inline raw_content must honor the same max_bytes guard as other providers."""
    provider = InlineProviderContent(max_bytes=64)
    with pytest.raises(ToolInvocationError, match="too large"):
        await provider.fetch(
            "https://example.com/big",
            raw_content="x" * 128,
        )


@pytest.mark.asyncio
async def test_router_prefers_inline_then_firecrawl(monkeypatch):
    from fairlib.modules.research.content_acquisition import AcquiredDocument

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    inline = InlineProviderContent()
    firecrawl = FirecrawlContentProvider("key")

    def fake_scrape(self, url):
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


@pytest.mark.asyncio
async def test_router_all_failed_message_is_bounded():
    class _Boom:
        name = "firecrawl"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            raise OSError("z" * 3_000_000)

    router = ContentAcquisitionRouter([_Boom()], order=["firecrawl"])
    with pytest.raises(ToolInvocationError) as ei:
        await router.acquire("https://example.com/" + ("u" * 100_000))
    assert len(str(ei.value)) < 1500


@pytest.mark.asyncio
async def test_router_scrubs_api_key_in_provider_errors():
    """OSError text with api_key= must not appear in the raised ToolInvocationError."""

    class _Boom:
        name = "firecrawl"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            raise OSError("connection failed api_key=LEAKED_KEY")

    router = ContentAcquisitionRouter([_Boom()], order=["firecrawl"])
    with pytest.raises(ToolInvocationError) as ei:
        await router.acquire("https://example.com/page")
    msg = str(ei.value)
    assert "LEAKED_KEY" not in msg
    assert "REDACTED" in msg


@pytest.mark.asyncio
async def test_acquire_failure_scrubs_url_secrets():
    """All-fail path must redact api_key=/token= query params from the URL.

    Trigger: acquire https://example.com/x?api_key=SEC_LEAK_TOKEN with failing provider.
    Expected: SEC_LEAK_TOKEN absent from ToolInvocationError text.
    """

    class _Boom:
        name = "firecrawl"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            raise OSError("down")

    secret = "SEC_LEAK_TOKEN"
    router = ContentAcquisitionRouter([_Boom()], order=["firecrawl"])
    with pytest.raises(ToolInvocationError) as ei:
        await router.acquire(f"https://example.com/x?api_key={secret}")
    msg = str(ei.value)
    assert secret not in msg
    assert "api_key=" not in msg or "REDACTED" in msg


def test_firecrawl_network_error_scrubs_api_key(monkeypatch):
    import requests

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            raise requests.ConnectionError("proxy fail api_key=LEAKED_KEY")

    provider._session = _Session()
    with pytest.raises(ToolInvocationError) as ei:
        provider._scrape_sync("https://example.com/x")
    msg = str(ei.value)
    assert "LEAKED_KEY" not in msg
    assert "REDACTED" in msg


def test_egress_requires_both_managers_when_present(monkeypatch):
    from fairlib.core.errors import NetworkEgressDeniedError
    from fairlib.core.security_context import security_manager_scope
    from fairlib.modules.security.url_policy import (
        validate_fetch_egress as _validate_target_egress,
    )

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )

    class _Restrict:
        def validate_network_egress(self, host, port):
            raise NetworkEgressDeniedError(
                "no", host=host, port=port, tool_name="content_acquisition"
            )

    class _Permit:
        def validate_network_egress(self, host, port):
            return None

    with security_manager_scope(_Permit()):
        with pytest.raises(NetworkEgressDeniedError):
            _validate_target_egress(
                "https://example.com/x",
                tool_name="content_acquisition",
                security_manager=_Restrict(),
            )
    # Injected alone still denies.
    with pytest.raises(NetworkEgressDeniedError):
        _validate_target_egress(
            "https://example.com/x",
            tool_name="content_acquisition",
            security_manager=_Restrict(),
        )
    # Context alone still allows when inject is absent.
    with security_manager_scope(_Permit()):
        host, port = _validate_target_egress(
            "https://example.com/x",
            tool_name="content_acquisition",
            security_manager=None,
        )
    assert host == "example.com"
    assert port == 443


@pytest.mark.asyncio
async def test_crawl4ai_arun_hard_caps_depth_and_pages(monkeypatch):
    """arun must use max_depth=0 / max_pages=1 regardless of config."""
    import sys

    provider = Crawl4AIContentProvider(max_depth=3, max_pages=20)
    captured: dict = {}

    class _FakeCrawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def arun(self, url, **kwargs):
            captured.update(kwargs)
            captured["url"] = url
            return SimpleNamespace(
                markdown="# Body from seed page only",
                title="Seed",
                url=url,
            )

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    import types

    fake_mod = types.ModuleType("crawl4ai")
    fake_mod.AsyncWebCrawler = _FakeCrawler
    monkeypatch.setitem(sys.modules, "crawl4ai", fake_mod)
    doc = await provider.fetch("https://example.com/seed")
    assert captured["max_depth"] == 0
    assert captured["max_pages"] == 1
    assert doc.metadata["max_depth"] == 0
    assert doc.metadata["max_pages"] == 1


@pytest.mark.asyncio
async def test_crawl4ai_timeout_is_empty_not_raised(monkeypatch):
    import sys
    import types

    from fairlib.core.errors import ToolInvocationError

    provider = Crawl4AIContentProvider(timeout=0.01)

    class _FakeCrawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def arun(self, url, **kwargs):
            raise TimeoutError("slow crawl")

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    fake_mod = types.ModuleType("crawl4ai")
    fake_mod.AsyncWebCrawler = _FakeCrawler
    monkeypatch.setitem(sys.modules, "crawl4ai", fake_mod)
    with pytest.raises(ToolInvocationError, match="empty content"):
        await provider.fetch("https://example.com/seed")


@pytest.mark.asyncio
async def test_crawl4ai_skips_when_redirect_flag_unsupported(monkeypatch):
    import sys
    import types

    from fairlib.core.errors import ConfigurationError

    provider = Crawl4AIContentProvider()
    calls: list[dict] = []

    class _FakeCrawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def arun(self, url, **kwargs):
            calls.append(dict(kwargs))
            if "follow_redirects" in kwargs:
                raise TypeError("unexpected kw")
            raise AssertionError("must not retry without follow_redirects=False")

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    fake_mod = types.ModuleType("crawl4ai")
    fake_mod.AsyncWebCrawler = _FakeCrawler
    monkeypatch.setitem(sys.modules, "crawl4ai", fake_mod)
    with pytest.raises(ConfigurationError, match="follow_redirects"):
        await provider.fetch("https://example.com/seed")
    assert calls and all("follow_redirects" in c for c in calls)


@pytest.mark.asyncio
async def test_crawl4ai_rejects_cross_domain_final_url(monkeypatch):
    """same_domain_only must apply to post-arun result.url, not only the seed.

    Trigger: arun returns markdown with result.url on a different host.
    Expected: content is not accepted (empty -> ToolInvocationError).
    """
    import sys
    import types

    provider = Crawl4AIContentProvider(same_domain_only=True)

    class _FakeCrawler:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def arun(self, url, **kwargs):
            return SimpleNamespace(
                markdown="# Redirected body that must not be indexed",
                title="Other",
                url="https://other.example/landed",
            )

    def _fake_fetch(url, tool_name=None):
        host = "example.com" if "example.com" in url else "other.example"
        return (host, 443)

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        _fake_fetch,
    )
    fake_mod = types.ModuleType("crawl4ai")
    fake_mod.AsyncWebCrawler = _FakeCrawler
    monkeypatch.setitem(sys.modules, "crawl4ai", fake_mod)

    with pytest.raises(ToolInvocationError, match="empty content"):
        await provider.fetch("https://example.com/seed")


def test_firecrawl_invalid_json_is_tool_error(monkeypatch):
    """Malformed 200 bodies must be ToolInvocationError so the router can fail over."""
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            return SimpleNamespace(
                status_code=200,
                content=b"not-json{",
                json=lambda: (_ for _ in ()).throw(ValueError("No JSON")),
            )

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="invalid JSON"):
        provider._scrape_sync("https://example.com/x")


def test_firecrawl_recursion_error_is_tool_error(monkeypatch):
    """Deeply nested JSON must not escape the Firecrawl parse boundary."""
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            return SimpleNamespace(
                status_code=200,
                content=b"[" * 16,
                json=lambda: (_ for _ in ()).throw(RecursionError("too deep")),
            )

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="invalid JSON"):
        provider._scrape_sync("https://example.com/x")


def test_firecrawl_non_object_data_is_tool_error(monkeypatch):
    """Non-object JSON data must be ToolInvocationError so the router can fail over."""
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            return SimpleNamespace(
                status_code=200,
                content=b'{"data":[]}',
                json=lambda: {"data": []},
            )

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="invalid JSON"):
        provider._scrape_sync("https://example.com/x")


def test_firecrawl_non_string_markdown_is_tool_error(monkeypatch):
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            return SimpleNamespace(
                status_code=200,
                content=b'{"data":{"markdown":123}}',
                json=lambda: {"data": {"markdown": 123}},
            )

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="invalid JSON"):
        provider._scrape_sync("https://example.com/x")


def test_firecrawl_non_string_title_is_tool_error(monkeypatch):
    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    provider = FirecrawlContentProvider("key")

    class _Session:
        headers = {}

        def post(self, *args, **kwargs):
            return SimpleNamespace(
                status_code=200,
                content=b"x",
                json=lambda: {
                    "data": {"markdown": "body", "metadata": {"title": ["x"]}}
                },
            )

    provider._session = _Session()
    with pytest.raises(ToolInvocationError, match="invalid JSON"):
        provider._scrape_sync("https://example.com/x")


@pytest.mark.asyncio
async def test_router_denies_link_local_metadata_url():
    """Acquire must deny IMDS-style targets before any provider fetch."""
    from fairlib.core.errors import NetworkEgressDeniedError

    fetched: list[str] = []

    class _Plugin:
        name = "custom"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            fetched.append(url)
            from fairlib.modules.research.content_acquisition import AcquiredDocument

            return AcquiredDocument(
                url=url, markdown="x", acquisition_provider="custom"
            )

    router = ContentAcquisitionRouter([_Plugin()], order=["custom"])
    with pytest.raises((NetworkEgressDeniedError, ToolInvocationError)):
        await router.acquire("http://169.254.169.254/latest/meta-data")
    assert fetched == []


@pytest.mark.asyncio
async def test_router_honors_injected_egress_manager(monkeypatch):
    """A bag that only grants one host must deny other acquire URLs."""
    from fairlib.core.errors import NetworkEgressDeniedError

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("evil.example", 443),
    )

    class _Restrict:
        def validate_network_egress(self, host, port):
            if host != "api.tavily.com":
                raise NetworkEgressDeniedError(
                    "no", host=host, port=port, tool_name="content_acquisition"
                )

    class _Plugin:
        name = "custom"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            from fairlib.modules.research.content_acquisition import AcquiredDocument

            return AcquiredDocument(
                url=url, markdown="x", acquisition_provider="custom"
            )

    router = ContentAcquisitionRouter(
        [_Plugin()], order=["custom"], security_manager=_Restrict()
    )
    with pytest.raises(NetworkEgressDeniedError):
        await router.acquire("https://evil.example/page", raw_content="body")


@pytest.mark.asyncio
async def test_inline_acquire_does_not_resolve_dns(monkeypatch):
    lookups: list[str] = []

    def boom(host, *a, **k):
        lookups.append(host)
        raise OSError("dns fail")

    monkeypatch.setattr("socket.getaddrinfo", boom)
    router = ContentAcquisitionRouter([InlineProviderContent()])
    doc = await router.acquire(
        "https://example.org/p",
        raw_content="# body with enough text to count as a page",
        title="t",
    )
    assert doc.acquisition_provider == "provider_content"
    assert lookups == []


@pytest.mark.asyncio
async def test_router_fetches_cleaned_url(monkeypatch):
    seen: list[str] = []

    class _Plugin:
        name = "plugin"
        network_egress = ()

        async def fetch(self, url, **kwargs):
            seen.append(url)
            from fairlib.modules.research.content_acquisition import AcquiredDocument

            return AcquiredDocument(
                url=url, markdown="m", acquisition_provider="plugin"
            )

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("evil.example", 443),
    )
    raw = "https://user:token@evil.example/p?token=SECRET"
    router = ContentAcquisitionRouter([_Plugin()], order=["plugin"])
    await router.acquire(raw)
    assert seen
    assert "token=SECRET" not in seen[0]
    assert "user:token" not in seen[0]
