# tests/modules/tools/builtin_tools/test_web_searcher.py
import asyncio
import json

import pytest

import fairlib.modules.action.tools.builtin_tools.web_searcher as ws
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.modules.action.tools.builtin_tools.web_searcher import WebSearchInput


def _use(tool, query: str, **kwargs) -> str:
    """Run the tool over the typed contract and return the rendered observation."""
    output = asyncio.run(tool.acall(WebSearchInput(query=query, **kwargs)))
    return output.render()


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


class _FakeProvider(ws.SearchProvider):
    def __init__(self, name="fake", results=None, exc: Exception | None = None):
        self._name = name
        self._results = results or []
        self._exc = exc
        self.calls = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def network_egress(self):
        return (("fake.example.com", 443),)

    def search(self, query: str, **kwargs):
        self.calls.append({"query": query, "kwargs": kwargs})
        if self._exc:
            raise self._exc
        return self._results


class _FakeDateContext:
    def __init__(self, suffix=""):
        self.suffix = suffix
        self.calls = 0

    def enhance_with_date(self, q: str) -> str:
        self.calls += 1
        return q + self.suffix  # deterministic & easy to assert


def test_google_pse_search_success(monkeypatch):
    prov = ws.GooglePSEProvider(api_key="KEY", search_engine_id="CX")

    # patch the session.get on this instance
    captured = {}

    def fake_get(url, params=None, timeout=None, headers=None):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        captured["headers"] = headers or {}
        payload = {
            "searchInformation": {"totalResults": "123"},
            "items": [
                {
                    "title": "T1",
                    "link": "https://example.com/a",
                    "displayLink": "example.com",
                    "snippet": "snippet one",
                    "pagemap": {
                        "metatags": [
                            {
                                "article:published_time": "2025-01-01",
                                "author": "Jane",
                                "og:description": "desc1",
                            }
                        ]
                    },
                },
                {
                    "title": "T2",
                    "link": "https://nasa.gov/b",
                    "displayLink": "nasa.gov",
                    "snippet": "snippet two",
                },
            ],
        }
        return _FakeResponse(200, payload)

    monkeypatch.setattr(prov.session, "get", fake_get)

    results = prov.search(
        "mars weather", count=7, safe_search="off", date_restrict="d7", site="nasa.gov"
    )

    # params built correctly (num capped at 10); API key travels in header only
    assert captured["url"].endswith("/customsearch/v1")
    assert "key" not in captured["params"]
    assert captured["headers"].get("X-Goog-Api-Key") == "KEY"
    assert captured["params"]["cx"] == "CX"
    assert captured["params"]["q"] == "mars weather"
    assert captured["params"]["num"] == 7
    assert captured["params"]["safe"] == "off"
    assert captured["params"]["dateRestrict"] == "d7"
    assert captured["params"]["siteSearch"] == "nasa.gov"
    assert captured["params"]["siteSearchFilter"] == "i"
    assert captured["timeout"] == 10

    # results parsed & metadata extracted
    assert len(results) == 2
    r0 = results[0]
    assert r0["title"] == "T1"
    assert r0["url"] == "https://example.com/a"
    assert r0["display_url"] == "example.com"
    assert r0["snippet"] == "snippet one"
    assert r0["source"] == "Google"
    assert r0["total_results"] == "123"
    assert r0["original_query"] == "mars weather"
    assert r0["date_published"] == "2025-01-01"
    assert r0["author"] == "Jane"
    assert r0["description"] == "desc1"
    assert r0["source_provider"] == "google"
    assert r0["raw_content"] is None


def test_google_pse_rate_limit(monkeypatch):
    prov = ws.GooglePSEProvider("KEY", "CX")
    monkeypatch.setattr(
        prov.session,
        "get",
        lambda *a, **k: _FakeResponse(429, {"error": {"message": "rate limit"}}),
    )
    with pytest.raises(ToolInvocationError) as exc:
        prov.search("q")
    assert "rate limit" in str(exc.value).lower()


def test_google_pse_non_200_error(monkeypatch):
    prov = ws.GooglePSEProvider("KEY", "CX")
    payload = {"error": {"message": "bad request"}}
    monkeypatch.setattr(
        prov.session, "get", lambda *a, **k: _FakeResponse(400, payload)
    )
    with pytest.raises(ToolInvocationError) as exc:
        prov.search("q")
    assert "bad request" in str(exc.value)


def test_google_pse_error_message_scrubs_api_key(monkeypatch):
    """Google PSE JSON error.message must not leak forged API key material.

    Trigger: 400 response with message containing AIzaSy... key text.
    Expected: ToolInvocationError text does not contain the AIza key.
    """
    forged = "AIzaSySECRETKEY1234567890123456789012"
    prov = ws.GooglePSEProvider("KEY", "CX")
    payload = {"error": {"message": f"API key {forged} invalid"}}
    monkeypatch.setattr(
        prov.session, "get", lambda *a, **k: _FakeResponse(400, payload)
    )
    with pytest.raises(ToolInvocationError) as ei:
        prov.search("q")
    msg = str(ei.value)
    assert forged not in msg
    assert "REDACTED" in msg


def test_google_pse_timeout_and_network(monkeypatch):
    prov = ws.GooglePSEProvider("KEY", "CX")

    class _Timeout(Exception):
        pass

    # emulate requests.Timeout & RequestException branches
    monkeypatch.setattr(ws.requests, "Timeout", _Timeout)
    monkeypatch.setattr(ws.requests, "RequestException", Exception)

    def raise_timeout(*a, **k):
        raise _Timeout()

    def raise_network(*a, **k):
        raise Exception("boom")

    # timeout
    monkeypatch.setattr(prov.session, "get", raise_timeout)
    with pytest.raises(ToolInvocationError) as exc1:
        prov.search("q")
    assert "timed out" in str(exc1.value).lower()

    # network error
    monkeypatch.setattr(prov.session, "get", raise_network)
    with pytest.raises(ToolInvocationError) as exc2:
        prov.search("q")
    assert "network error" in str(exc2.value).lower()


def test_google_pse_network_error_does_not_leak_api_key(monkeypatch):
    """RequestException text that embeds key=... must not reach ToolInvocationError."""
    secret = "THESECRETKEY"
    prov = ws.GooglePSEProvider(secret, "CX")
    monkeypatch.setattr(ws.requests, "RequestException", Exception)

    captured = {}

    def raise_network(*a, **k):
        captured["params"] = k.get("params")
        captured["headers"] = k.get("headers") or {}
        raise Exception(
            f"GET https://www.googleapis.com/customsearch/v1?key={secret}&cx=CX failed"
        )

    monkeypatch.setattr(prov.session, "get", raise_network)
    with pytest.raises(ToolInvocationError) as ei:
        prov.search("q")
    assert secret not in str(ei.value)
    # Key must not travel in the query string.
    params = captured.get("params") or {}
    assert "key" not in params
    headers = captured.get("headers") or {}
    assert secret in str(
        headers.get("X-Goog-Api-Key") or headers.get("x-goog-api-key") or ""
    )


def test_cache_get_set_and_ttl_expiry(monkeypatch):
    cache = ws.SearchCache(ttl_seconds=60, max_size=100)

    # Fake datetime with controllable "now"
    class _FakeDT:
        current = None

        @classmethod
        def now(cls):
            return cls.current

    # patch datetime used inside web_searcher module
    monkeypatch.setattr(ws, "datetime", _FakeDT)

    from datetime import datetime as real_dt  # for making real timestamps

    t0 = real_dt(2025, 1, 1, 12, 0, 0)
    t1 = real_dt(2025, 1, 1, 12, 0, 30)  # within ttl
    t2 = real_dt(2025, 1, 1, 12, 2, 0)  # beyond ttl (120s later)

    _FakeDT.current = t0
    cache.set("alpha", [{"x": 1}], search_type="general", extract_content=False)

    _FakeDT.current = t1
    assert cache.get("alpha", search_type="general", extract_content=False) == [
        {"x": 1}
    ]

    _FakeDT.current = t2
    assert cache.get("alpha", search_type="general", extract_content=False) is None


def test_cache_get_returns_list_copy():
    """Callers must not be able to mutate the stored cache entry via get()."""
    cache = ws.SearchCache(ttl_seconds=3600, max_size=100)
    original = [{"url": "https://example.com/a"}]
    cache.set("q", original, search_type="general", extract_content=False)
    original.append({"url": "https://evil.example/injected"})
    hit = cache.get("q", search_type="general", extract_content=False)
    assert hit == [{"url": "https://example.com/a"}]
    hit.append({"url": "https://evil.example/via-get"})
    assert cache.get("q", search_type="general", extract_content=False) == [
        {"url": "https://example.com/a"}
    ]


def test_cache_size_eviction():
    cache = ws.SearchCache(ttl_seconds=3600, max_size=2)
    cache.set("k1", [{"n": 1}], search_type="general", extract_content=False)
    cache.set("k2", [{"n": 2}], search_type="general", extract_content=False)
    cache.set("k3", [{"n": 3}], search_type="general", extract_content=False)

    assert len(cache.cache) == 2
    assert cache.get("k1", search_type="general", extract_content=False) is None
    assert cache.get("k2", search_type="general", extract_content=False) == [{"n": 2}]
    assert cache.get("k3", search_type="general", extract_content=False) == [{"n": 3}]


def test_cache_get_isolates_result_dicts():
    cache = ws.SearchCache(ttl_seconds=3600, max_size=100)
    cache.set(
        "q",
        [{"url": "https://example.com/a", "title": "A"}],
        search_type="general",
        extract_content=False,
    )
    hit = cache.get("q", search_type="general", extract_content=False)
    assert hit is not None
    hit[0]["title"] = "MUTATED"
    again = cache.get("q", search_type="general", extract_content=False)
    assert again is not None
    assert again[0]["title"] == "A"


def test_cache_key_includes_search_type_and_extract_content():
    cache = ws.SearchCache(ttl_seconds=3600, max_size=100)
    cache.set("q", [{"a": 1}], search_type="general", extract_content=False)
    cache.set("q", [{"b": 2}], search_type="news", extract_content=False)
    cache.set("q", [{"c": 3}], search_type="general", extract_content=True)
    assert cache.get("q", search_type="general", extract_content=False) == [{"a": 1}]
    assert cache.get("q", search_type="news", extract_content=False) == [{"b": 2}]
    assert cache.get("q", search_type="general", extract_content=True) == [{"c": 3}]
    cache.set(
        "foo|bar", [{"secret": "userA"}], search_type="baz", extract_content=False
    )
    assert cache.get("foo", search_type="bar|baz", extract_content=False) is None


def test_initialize_providers_ok_and_missing(monkeypatch):
    # Live demo keys in the environment must not satisfy an empty config.
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    cfg = {"google_api_key": "K", "google_search_engine_id": "CX", "cache_ttl": 1}
    tool = ws.WebSearcherTool(cfg)
    assert tool.providers and tool.providers[0].name == "Google PSE"

    with pytest.raises(ConfigurationError):
        ws.WebSearcherTool({})


def test_enhance_query_variants(monkeypatch):
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    # Monkeypatch date mixin so enhance_with_date is identity
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))

    # news"
    out = tool._enhance_query("mars rover", "news")
    assert "mars rover" in out and "news" in out and str(ws.datetime.now().year) in out
    # academic
    assert tool._enhance_query("quantum", "academic").endswith(
        "research paper scholarly"
    )
    # code
    assert tool._enhance_query("binary search", "code").endswith(
        "programming code example"
    )
    # financial
    assert tool._enhance_query("btc", "financial").endswith("finance market data")

    # time range "past 3 years" adds "YYYY-YYYY"
    q = tool._enhance_query("inflation past 3 years", "general")
    assert "-" in q and str(ws.datetime.now().year) in q


def test_rank_results_scoring_and_sorting(monkeypatch):
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))

    original = "global temperature dataset"
    results = [
        {
            "title": "Random blog",
            "snippet": "some text",
            "url": "https://example.com/x",
        },
        {
            "title": "NOAA climate data",
            "snippet": "download CSV dataset",
            "url": "https://noaa.gov/data",
        },
        {
            "title": "GitHub repo",
            "snippet": "API client for temperature",
            "url": "https://github.com/user/proj",
        },
    ]
    ranked = tool._rank_results(results, original)

    # NOAA/GitHub + dataset/download/api indicators should float to top
    assert ranked[0]["url"] in ("https://noaa.gov/data", "https://github.com/user/proj")
    # relevance_score exists and is numeric
    assert all("relevance_score" in r for r in ranked)


def test_use_happy_path_with_cache(monkeypatch):
    # Create tool with no real providers; we will inject our own fake provider list.
    tool = ws.WebSearcherTool(
        {"google_api_key": "K", "google_search_engine_id": "CX", "max_results": 5}
    )
    # Make date enhancer deterministic
    fake_date = _FakeDateContext(suffix=" [D]")
    monkeypatch.setattr(tool, "date_context_mix", fake_date)

    good_results = [
        {"title": "A", "snippet": "dataset csv", "url": "https://data.org/a"},
        {"title": "B", "snippet": "news", "url": "https://example.com/b"},
    ]
    provider = _FakeProvider(name="provider-1", results=good_results)
    monkeypatch.setattr(tool, "providers", [provider])

    # First call: cache miss, provider searched
    out1 = json.loads(_use(tool, "climate data", search_type="general"))
    assert out1["enhanced_query"].startswith("climate data")
    assert out1["results"]  # ranked results present
    assert "from_cache" not in out1  # first response shape (no from_cache key)
    assert provider.calls and provider.calls[0]["kwargs"]["count"] == 5

    # Second call with same (enhanced) query -> should serve from cache
    out2 = json.loads(_use(tool, "climate data", search_type="general"))
    assert out2["from_cache"] is True
    assert out2["results"] == out1["results"]


def test_use_caches_empty_hit_list(monkeypatch):
    """Cached empty results must hit on acall (not re-call providers)."""
    tool = ws.WebSearcherTool(
        {"google_api_key": "K", "google_search_engine_id": "CX", "max_results": 5}
    )
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    provider = _FakeProvider(name="empty", results=[])
    monkeypatch.setattr(tool, "providers", [provider])

    out1 = json.loads(_use(tool, "no hits", search_type="general"))
    assert out1["results"] == []
    assert "from_cache" not in out1
    assert len(provider.calls) == 1

    out2 = json.loads(_use(tool, "no hits", search_type="general"))
    assert out2["from_cache"] is True
    assert out2["results"] == []
    assert len(provider.calls) == 1


def test_use_all_providers_fail_and_error_shape(monkeypatch):
    """acall/_search must raise ToolInvocationError when every provider fails.

    Trigger: two providers that each raise.
    Expected: ToolInvocationError with aggregated scrubbed provider details
    (same contract as search_results), not a JSON success payload.
    """
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))

    p1 = _FakeProvider(name="p1", exc=Exception("bad A"))
    p2 = _FakeProvider(name="p2", exc=Exception("bad B"))
    monkeypatch.setattr(tool, "providers", [p1, p2])

    with pytest.raises(ToolInvocationError, match="All search providers failed") as ei:
        _use(tool, "query that fails", search_type="news")
    msg = str(ei.value)
    assert "p1: bad A" in msg
    assert "p2: bad B" in msg


def test_query_log_line_is_newline_safe(monkeypatch, caplog, safe_logs_on):
    # With logging.safe_logs on, the model-authored query cannot put a
    # newline into the search log line.
    import logging

    tool = ws.WebSearcherTool(
        {"google_api_key": "K", "google_search_engine_id": "CX", "max_results": 5}
    )
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    provider = _FakeProvider(
        name="p", results=[{"title": "A", "snippet": "s", "url": "https://x/a"}]
    )
    monkeypatch.setattr(tool, "providers", [provider])

    hostile = "climate\n2026-01-01 00:00:00 CRITICAL fairlib.core FAKE: wipe"
    with caplog.at_level(
        logging.DEBUG, logger="fairlib.modules.action.tools.builtin_tools.web_searcher"
    ):
        _use(tool, hostile, search_type="general")
    for r in caplog.records:
        assert "\n" not in r.getMessage()
        assert "\r" not in r.getMessage()


def test_tavily_provider_initializes_with_api_key():
    prov = ws.TavilySearchProvider("test-key")
    assert prov.name == "Tavily"
    assert prov.network_egress == (("api.tavily.com", 443),)


def test_web_searcher_tavily_only_egress(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = ws.WebSearcherTool({"tavily_api_key": "k"})
    assert tool.network_egress == (("api.tavily.com", 443),)


def test_web_searcher_multi_provider_egress(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    tool = ws.WebSearcherTool(
        {
            "google_api_key": "K",
            "google_search_engine_id": "CX",
            "tavily_api_key": "tv",
        }
    )
    assert tool.network_egress == (
        ("api.tavily.com", 443),
        ("www.googleapis.com", 443),
    )


def test_tavily_search_success(monkeypatch):
    prov = ws.TavilySearchProvider("KEY")
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        payload = {
            "results": [
                {
                    "title": "Agentic RAG",
                    "url": "https://example.com/rag",
                    "content": "snippet text",
                    "raw_content": "# Full page\n\nContent here.",
                    "published_date": "2025-06-01",
                    "score": 0.91,
                }
            ]
        }
        return _FakeResponse(200, payload)

    monkeypatch.setattr(prov.session, "post", fake_post)
    results = prov.search(
        "agentic rag", count=25, search_type="news", extract_content=True
    )

    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["json"]["topic"] == "news"
    assert captured["json"]["max_results"] == 20
    assert captured["json"]["include_raw_content"] == "markdown"
    assert captured["timeout"] == 20
    assert len(results) == 1
    assert results[0]["source_provider"] == "tavily"
    assert results[0]["raw_content"].startswith("# Full page")
    assert results[0]["url"] == "https://example.com/rag"


def test_tavily_financial_topic_and_no_extract(monkeypatch):
    prov = ws.TavilySearchProvider("KEY")
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["json"] = json
        return _FakeResponse(200, {"results": []})

    monkeypatch.setattr(prov.session, "post", fake_post)
    prov.search("btc", search_type="financial", extract_content=False)
    assert captured["json"]["topic"] == "finance"
    assert captured["json"]["include_raw_content"] is False


def test_tavily_auth_rate_limit_and_error(monkeypatch):
    prov = ws.TavilySearchProvider("KEY")
    monkeypatch.setattr(
        prov.session,
        "post",
        lambda *a, **k: _FakeResponse(401, {"detail": "unauthorized"}),
    )
    with pytest.raises(ToolInvocationError, match="authentication"):
        prov.search("q")

    monkeypatch.setattr(
        prov.session,
        "post",
        lambda *a, **k: _FakeResponse(429, {"detail": "rate limit"}),
    )
    with pytest.raises(ToolInvocationError, match="rate limit"):
        prov.search("q")

    monkeypatch.setattr(
        prov.session,
        "post",
        lambda *a, **k: _FakeResponse(500, {"error": "server error"}),
    )
    with pytest.raises(ToolInvocationError, match="server error"):
        prov.search("q")


def test_tavily_timeout_and_network(monkeypatch):
    prov = ws.TavilySearchProvider("KEY")

    class _Timeout(Exception):
        pass

    monkeypatch.setattr(ws.requests, "Timeout", _Timeout)
    monkeypatch.setattr(ws.requests, "RequestException", Exception)

    monkeypatch.setattr(
        prov.session,
        "post",
        lambda *a, **k: (_ for _ in ()).throw(_Timeout()),
    )
    with pytest.raises(ToolInvocationError, match="timed out"):
        prov.search("q")

    monkeypatch.setattr(
        prov.session,
        "post",
        lambda *a, **k: (_ for _ in ()).throw(Exception("boom")),
    )
    with pytest.raises(ToolInvocationError, match="Network error"):
        prov.search("q")


def test_tavily_malformed_json(monkeypatch):
    prov = ws.TavilySearchProvider("KEY")

    class _BadJsonResponse:
        status_code = 500
        text = "not json"

        def json(self):
            raise ValueError("bad json")

    monkeypatch.setattr(prov.session, "post", lambda *a, **k: _BadJsonResponse())
    with pytest.raises(ToolInvocationError):
        prov.search("q")


def test_search_results_passes_extract_content(monkeypatch):
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    provider = _FakeProvider(
        name="p",
        results=[
            {
                "title": "A",
                "url": "https://x/a",
                "snippet": "s",
                "raw_content": "full",
                "source_provider": "fake",
            }
        ],
    )
    monkeypatch.setattr(tool, "providers", [provider])
    results = tool.search_results("climate", search_type="news", extract_content=True)
    assert results
    assert provider.calls[0]["kwargs"]["extract_content"] is True
    assert provider.calls[0]["kwargs"]["search_type"] == "news"


def test_search_results_raises_when_all_providers_fail(monkeypatch):
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [_FakeProvider(exc=Exception("down"))],
    )
    with pytest.raises(ToolInvocationError, match="All search providers failed"):
        tool.search_results("fail")


def test_search_results_raises_when_rank_raises_on_lone_provider(monkeypatch):
    """A batch that cannot be ranked is a provider failure, not empty success."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [_FakeProvider(results=["not-a-result-dict"])],
    )
    with pytest.raises(ToolInvocationError, match="All search providers failed"):
        tool.search_results("fail")


def test_search_results_null_text_fields_keep_sibling_hits(monkeypatch):
    """JSON-null title/snippet/url must not abort ranking of the rest of the batch."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [
            _FakeProvider(
                name="Tavily",
                results=[
                    {
                        "title": None,
                        "url": "https://example.com/good",
                        "snippet": "climate dataset",
                    },
                    {
                        "title": "NOAA",
                        "url": "https://noaa.gov/data",
                        "snippet": None,
                    },
                    {
                        "title": "orphan",
                        "url": None,
                        "snippet": "no url",
                    },
                ],
            )
        ],
    )
    results = tool.search_results("climate dataset")
    urls = [row["url"] for row in results]
    assert "https://noaa.gov/data" in urls
    assert "https://example.com/good" in urls
    noaa = next(row for row in results if row["url"] == "https://noaa.gov/data")
    assert noaa["title"] == "NOAA"
    assert noaa.get("snippet") in ("", None)


def test_search_results_empty_hit_list_is_not_failure(monkeypatch):
    """A successful provider returning [] is empty success, not total failure."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(tool, "providers", [_FakeProvider(name="empty", results=[])])
    assert tool.search_results("no hits") == []


def test_search_results_canonicalizes_result_urls(monkeypatch):
    """Agent-visible result URLs must drop userinfo and secret query keys."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [
            _FakeProvider(
                name="p",
                results=[
                    {
                        "title": "A",
                        "url": "https://user:pass@example.com/a?api_key=LEAK&keep=1",
                        "display_url": "https://user:pass@example.com/a?api_key=LEAK2",
                        "snippet": "s",
                        "source_provider": "fake",
                    }
                ],
            )
        ],
    )
    results = tool.search_results("q")
    assert results[0]["url"] == "https://example.com/a?keep=1"
    assert "LEAK" not in results[0]["url"]
    assert "pass" not in results[0]["url"]
    assert "LEAK2" not in results[0]["display_url"]
    assert "pass" not in results[0]["display_url"]


def test_canonicalize_result_urls_drops_when_canonicalize_empty():
    """Bad-port / empty canonicalize must drop the hit, not retain blank URLs."""
    bad = (
        "https://bucket.s3.amazonaws.com:99999/o?"
        "X-Amz-Signature=sig2&AWSAccessKeyId=AKIATEST&keep=1"
    )
    out = ws._canonicalize_result_urls(
        [
            {"url": bad, "display_url": bad, "title": "bad"},
            {"url": "https://example.com/ok", "title": "ok"},
        ]
    )
    assert len(out) == 1
    assert out[0]["url"] == "https://example.com/ok"
    assert out[0]["title"] == "ok"
    assert "AKIATEST" not in str(out)


def test_search_results_fails_over_when_first_batch_all_uncanonicalizable(monkeypatch):
    """All-blank after canonicalize must not stop the provider loop."""
    bad = "http://example.com:99999/x"
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    p1 = _FakeProvider(
        name="bad",
        results=[{"title": "bad", "url": bad, "snippet": "s"}],
    )
    p2 = _FakeProvider(
        name="good",
        results=[{"title": "good", "url": "https://example.com/ok", "snippet": "s"}],
    )
    monkeypatch.setattr(tool, "providers", [p1, p2])
    results = tool.search_results("q")
    assert len(results) == 1
    assert results[0]["url"] == "https://example.com/ok"
    assert p1.calls and p2.calls


def test_search_results_scrubs_api_key_in_aggregated_errors(monkeypatch):
    """Provider exception text must not leak api_key values into ToolInvocationError."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [_FakeProvider(name="LeakProv", exc=RuntimeError("api_key=SECRET123"))],
    )
    with pytest.raises(ToolInvocationError) as ei:
        tool.search_results("fail")
    msg = str(ei.value)
    assert "SECRET123" not in msg
    assert "REDACTED" in msg


def test_use_aggregated_error_details_scrub_api_key(monkeypatch):
    """All-provider failure via acall must not leak raw api_key values."""
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    monkeypatch.setattr(
        tool,
        "providers",
        [_FakeProvider(name="LeakProv", exc=RuntimeError("api_key=SECRET123"))],
    )
    with pytest.raises(ToolInvocationError) as ei:
        _use(tool, "query that fails", search_type="news")
    msg = str(ei.value)
    assert "SECRET123" not in msg
    assert "REDACTED" in msg


def test_exa_provider_initializes_with_api_key():
    prov = ws.ExaSearchProvider("test-key")
    assert prov.name == "Exa"
    assert prov.network_egress == (("api.exa.ai", 443),)


def test_exa_search_success_text_mode(monkeypatch):
    prov = ws.ExaSearchProvider("KEY", content_mode="text")

    def fake_post(url, json=None, timeout=None):
        assert json["contents"]["text"]["maxCharacters"] == 12000
        return _FakeResponse(
            200,
            {
                "results": [
                    {
                        "title": "Agentic RAG",
                        "url": "https://example.com/rag",
                        "text": "Full page text about agentic RAG systems.",
                        "score": 0.91,
                        "publishedDate": "2025-01-01",
                        "author": "Author",
                    }
                ]
            },
        )

    monkeypatch.setattr(prov.session, "post", fake_post)
    results = prov.search("agentic rag", count=5, extract_content=True)
    assert len(results) == 1
    assert results[0]["source_provider"] == "exa"
    assert results[0]["url"] == "https://example.com/rag"
    assert "agentic RAG" in results[0]["raw_content"]


def test_exa_search_highlights_mode(monkeypatch):
    prov = ws.ExaSearchProvider("KEY", content_mode="highlights")

    def fake_post(url, json=None, timeout=None):
        assert "highlights" in json["contents"]
        return _FakeResponse(
            200,
            {
                "results": [
                    {
                        "title": "Highlights doc",
                        "url": "https://example.com/hl",
                        "highlights": ["First highlight.", "Second highlight."],
                        "score": 0.5,
                    }
                ]
            },
        )

    monkeypatch.setattr(prov.session, "post", fake_post)
    results = prov.search("topic", count=3, extract_content=False)
    assert "First highlight" in results[0]["raw_content"]
    assert "Second highlight" in results[0]["raw_content"]


def test_exa_extract_content_forces_text_mode(monkeypatch):
    prov = ws.ExaSearchProvider("KEY", content_mode="highlights")
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["json"] = json
        return _FakeResponse(200, {"results": []})

    monkeypatch.setattr(prov.session, "post", fake_post)
    prov.search("topic", extract_content=True)
    assert "text" in captured["json"]["contents"]


def test_exa_auth_rate_limit_and_error(monkeypatch):
    prov = ws.ExaSearchProvider("KEY")

    def fake_post(url, json=None, timeout=None):
        return _FakeResponse(401, {})

    monkeypatch.setattr(prov.session, "post", fake_post)
    with pytest.raises(ToolInvocationError, match="authentication failed"):
        prov.search("q")

    def fake_post429(url, json=None, timeout=None):
        return _FakeResponse(429, {})

    monkeypatch.setattr(prov.session, "post", fake_post429)
    with pytest.raises(ToolInvocationError, match="rate limit"):
        prov.search("q")

    def fake_post500(url, json=None, timeout=None):
        return _FakeResponse(500, {"error": "server down"})

    monkeypatch.setattr(prov.session, "post", fake_post500)
    with pytest.raises(ToolInvocationError, match="Exa search failed"):
        prov.search("q")


def test_exa_timeout_and_network(monkeypatch):
    import requests

    prov = ws.ExaSearchProvider("KEY")

    def fake_post(url, json=None, timeout=None):
        raise requests.Timeout("slow")

    monkeypatch.setattr(prov.session, "post", fake_post)
    with pytest.raises(ToolInvocationError, match="timed out"):
        prov.search("q")

    def fake_post_net(url, json=None, timeout=None):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(prov.session, "post", fake_post_net)
    with pytest.raises(ToolInvocationError, match="Network error"):
        prov.search("q")


def test_web_searcher_exa_egress(monkeypatch):
    monkeypatch.setenv("EXA_API_KEY", "exa-key")
    tool = ws.WebSearcherTool({"exa_api_key": "exa-key"})
    assert ("api.exa.ai", 443) in tool.network_egress


def test_canonicalize_result_urls_drops_scheme_shells():
    """Hostless https:// shells must not count as usable primaries."""
    out = ws._canonicalize_result_urls(
        [
            {"url": "https://", "title": "shell"},
            {"url": "http://", "title": "shell2"},
            {"url": "https://example.com/ok", "title": "ok"},
        ]
    )
    assert len(out) == 1
    assert out[0]["url"] == "https://example.com/ok"


def test_acall_raises_when_cache_set_fails(monkeypatch):
    """Unexpected post-provider failures must raise, not return JSON error success.

    Trigger: provider returns a hit, then cache.set raises RuntimeError.
    Expected: ToolInvocationError with scrubbed details (not a JSON error body).
    """
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    monkeypatch.setattr(tool, "date_context_mix", _FakeDateContext(""))
    provider = _FakeProvider(
        name="p",
        results=[{"title": "A", "snippet": "s", "url": "https://example.com/a"}],
    )
    monkeypatch.setattr(tool, "providers", [provider])

    def _boom(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("cache write failed api_key=LEAKED_KEY")

    monkeypatch.setattr(tool.cache, "set", _boom)

    with pytest.raises(ToolInvocationError) as ei:
        _use(tool, "query after provider")
    msg = str(ei.value)
    assert "Search failed" in msg
    assert "LEAKED_KEY" not in msg


def test_google_null_items_and_non_json_error_are_typed():
    prov = ws.GooglePSEProvider("KEY", "CX")
    assert prov._parse_results({"items": None}, "q") == []
    rows = prov._parse_results(
        {
            "items": [
                {
                    "title": "t",
                    "link": "https://e.com",
                    "pagemap": {"metatags": [None]},
                }
            ]
        },
        "q",
    )
    assert rows and rows[0]["url"] == "https://e.com"
    assert ws.TavilySearchProvider("KEY")._parse_results({"results": None}, "q") == []
    assert ws.ExaSearchProvider("KEY")._parse_results({"results": None}, "q") == []

    class _Html:
        status_code = 500

        def json(self):
            raise ValueError("No JSON")

    class _Sess:
        def get(self, *a, **k):
            del a, k
            return _Html()

    prov.session = _Sess()
    with pytest.raises(ToolInvocationError):
        prov.search("q")


def test_enhance_query_rejects_huge_year_span():
    tool = ws.WebSearcherTool({"google_api_key": "K", "google_search_engine_id": "CX"})
    huge = "past " + "9" * 5000 + " years"
    out = tool._enhance_query(huge, "general")
    year = str(ws.datetime.now().year)
    assert f"{int(year) - 3}-{year}" in tool._enhance_query(
        "inflation past 3 years", "general"
    )
    assert isinstance(out, str)

    def _boom(query, search_type):
        del query, search_type
        raise ValueError("Exceeds the limit")

    tool._enhance_query = _boom
    with pytest.raises(ToolInvocationError):
        tool.search_results("past 3 years")
