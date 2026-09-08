"""Tests for federated multi-provider search."""

from __future__ import annotations

import pytest

from fairlib.core.errors import ToolInvocationError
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


@pytest.mark.asyncio
async def test_federated_all_providers_fail_raises():
    """Every selected provider raising must not return []."""
    a = _StubProvider("Tavily", [], exc=RuntimeError("tavily down"))
    b = _StubProvider("Exa", [], exc=ConnectionError("exa down"))
    fs = FederatedSearch([a, b])
    with pytest.raises(
        ToolInvocationError, match="All federated search providers"
    ) as ei:
        await fs.search("topic")
    assert ei.value.tool_name == "research_federated_search"


@pytest.mark.asyncio
async def test_federated_empty_provider_list_raises():
    """Zero configured providers must not look like a successful empty search."""
    from fairlib.core.errors import ConfigurationError

    fs = FederatedSearch([])
    with pytest.raises(ConfigurationError, match="no providers"):
        await fs.search("topic")


@pytest.mark.asyncio
async def test_federated_all_providers_fail_scrubs_secrets_and_bounds_detail():
    """All-fail message is short/fixed; secrets stay out of message; raw_output bounded."""
    secret = "SECRETKEY123"
    huge = (
        f"GET https://www.googleapis.com/customsearch/v1?key={secret}&cx=x failed: "
        + ("X" * 50_000)
    )
    a = _StubProvider("Google PSE", [], exc=ConnectionError(huge))
    fs = FederatedSearch([a])
    with pytest.raises(ToolInvocationError) as ei:
        await fs.search("topic")
    exc = ei.value
    assert exc.tool_name == "research_federated_search"
    assert secret not in str(exc)
    assert str(exc) == "All federated search providers failed"
    raw = exc.raw_output or ""
    assert len(raw) <= 500
    assert secret not in raw
    assert "X" * 1000 not in raw


@pytest.mark.asyncio
async def test_federated_partial_fail_log_scrubs_secrets(caplog):
    """Partial-provider failure WARNING must scrub query secrets."""
    import logging

    ok = _StubProvider(
        "Ok",
        [
            {
                "title": "t",
                "url": "https://example.com/a",
                "snippet": "s",
                "source_provider": "ok",
                "relevance_score": 1.0,
            }
        ],
    )
    bad = _StubProvider(
        "Google PSE",
        [],
        exc=ConnectionError("GET https://x/?key=SEC_QKEY&cx=1 failed"),
    )
    fs = FederatedSearch([ok, bad])
    with caplog.at_level(
        logging.WARNING, logger="fairlib.modules.research.federated_search"
    ):
        results = await fs.search("topic")
    assert results
    joined = "\n".join(r.message for r in caplog.records)
    assert "SEC_QKEY" not in joined
    assert "REDACTED" in joined or "key=" not in joined.lower()


@pytest.mark.asyncio
async def test_federated_search_skips_bad_port_url():
    """One malformed-port hit must not abort merge; good URLs still return."""
    mixed = _StubProvider(
        "Tavily",
        [
            {
                "title": "bad",
                "url": "http://evil.example:99999/x",
                "snippet": "bad port",
                "source_provider": "tavily",
                "relevance_score": 0.5,
            },
            {
                "title": "good",
                "url": "https://example.com/ok",
                "snippet": "fine",
                "source_provider": "tavily",
                "relevance_score": 0.9,
            },
        ],
    )
    fs = FederatedSearch([mixed])
    results = await fs.search("topic")
    assert len(results) == 1
    assert results[0].url == "https://example.com/ok"


@pytest.mark.asyncio
async def test_federated_result_url_drops_userinfo_and_secret_query():
    """Merged result.url must not expose user:pass@ or api_key values."""
    provider = _StubProvider(
        "Tavily",
        [
            {
                "title": "A",
                "url": "https://user:pass@example.com/a?api_key=LEAKKEY",
                "snippet": "s",
                "source_provider": "tavily",
                "relevance_score": 0.8,
            },
            {
                "title": "A dup",
                "url": "https://example.com/a?utm_source=x",
                "snippet": "longer snippet for merge",
                "source_provider": "tavily",
                "relevance_score": 0.7,
            },
        ],
    )
    results = await FederatedSearch([provider]).search("topic")
    assert len(results) == 1
    url = results[0].url
    assert "user:pass@" not in url
    assert "pass@" not in url
    assert "LEAKKEY" not in url
    assert "api_key" not in url


def test_scrub_provider_text_covers_token_and_userinfo():
    from fairlib.core.limits import scrub_provider_text

    class E(Exception):
        pass

    assert "ABC" not in scrub_provider_text(E("token=ABC123"))
    assert "XYZ" not in scrub_provider_text(E("access_token=XYZ"))
    assert "secret" not in scrub_provider_text(E("https://user:secret@host/x"))
    assert "SEC" not in scrub_provider_text(E("?key=SEC_QKEY"))


def test_scrub_provider_text_redacts_aws_signed_query_secrets():
    from fairlib.core.limits import scrub_provider_text

    raw = (
        "https://bucket.s3.amazonaws.com/o?AWSAccessKeyId=AKIATEST"
        "&Signature=sig1&X-Amz-Signature=sig2&X-Amz-Credential=AKIA/cred&keep=1"
    )
    scrubbed = scrub_provider_text(raw)
    assert "AKIATEST" not in scrubbed
    assert "sig1" not in scrubbed and "sig2" not in scrubbed
    assert "AKIA/cred" not in scrubbed
    assert "REDACTED" in scrubbed


def test_scrub_provider_text_redacts_openai_sk_keys():
    """Bare sk- / sk-proj- secret shapes must not survive scrub_provider_text."""
    from fairlib.core.limits import scrub_provider_text

    sk = "sk-ABCDEFGHIJKLMNOPQRSTUVWX"
    proj = "sk-proj-ABC123DEF456GHI789JKL"
    for raw in (sk, proj, f"provider failed: {proj}"):
        scrubbed = scrub_provider_text(raw)
        assert "sk-proj-ABC" not in scrubbed
        assert sk not in scrubbed
        assert "REDACTED" in scrubbed


def test_scrub_provider_text_redacts_jwt_query_and_hf_tvly_tokens():
    """jwt= query keys and bare hf_/tvly- token shapes must be redacted."""
    from fairlib.core.limits import scrub_provider_text

    jwt_blob = "eyJhbGciOiJIUzI1NiJ9.payload.sig"
    hf = "hf_AbCdEfGhIjKlMnOpQrStUvWx"
    tvly = "tvly-AbCdEfGhIjKlMnOpQrStUv"
    scrubbed = scrub_provider_text(
        f"fail https://x/?jwt={jwt_blob} token {hf} key {tvly}"
    )
    assert jwt_blob not in scrubbed
    assert hf not in scrubbed
    assert tvly not in scrubbed
    assert "REDACTED" in scrubbed


def test_scrub_provider_text_redacts_firecrawl_key_and_keeps_token_at_cut():
    from fairlib.core.limits import is_sensitive_query_key, scrub_provider_text

    fc = "fc-" + "ab" * 12
    assert fc not in scrub_provider_text(f"token {fc} leaked")
    prefix = "x" * 1990 + "sk-proj-" + "A" * 30
    assert "sk-proj-AAAA" not in scrub_provider_text(prefix)
    assert is_sensitive_query_key("pwd")
    assert is_sensitive_query_key("X-Amz-Signature")
    assert not is_sensitive_query_key("author")
    assert not is_sensitive_query_key("page_token")


def test_scrub_provider_text_large_body_is_fast():
    """A megabyte error body must scrub in well under a second."""
    import time

    from fairlib.core.limits import scrub_provider_text

    class E(Exception):
        pass

    body = "?api_key=SEC_LEAK&" + ("a" * 1_000_000)
    t0 = time.perf_counter()
    scrubbed = scrub_provider_text(E(body))
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"scrub took {elapsed:.3f}s"
    assert "SEC_LEAK" not in scrubbed
    assert "REDACTED" in scrubbed
    assert len(scrubbed) <= 2000


@pytest.mark.asyncio
async def test_unmatched_provider_names_raises_configuration_error():
    """Unmatched provider_names must not silently succeed with []."""
    from fairlib.core.errors import ConfigurationError

    tavily = _StubProvider("Tavily", [])
    exa = _StubProvider("Exa", [])
    fs = FederatedSearch([tavily, exa])
    assert fs.select_providers(["nonexistent"]) == []
    with pytest.raises(ConfigurationError, match="nonexistent"):
        await fs.search("topic", provider_names=["nonexistent"])


def test_select_providers_unknown_name_does_not_fallback():
    """Unmatched provider_names must not silently use all providers."""
    tavily = _StubProvider("Tavily", [])
    exa = _StubProvider("Exa", [])
    fs = FederatedSearch([tavily, exa])
    assert fs.select_providers(["nonexistent"]) == []
    assert fs.select_providers(None) == [tavily, exa]


def test_select_providers_exact_match_ignores_blank_and_substring():
    """Provider filter is exact (space-normalized); blank tokens ignored."""
    tavily = _StubProvider("Tavily", [])
    exa = _StubProvider("Exa", [])
    google = _StubProvider("Google PSE", [])
    fs = FederatedSearch([tavily, exa, google])
    assert fs.select_providers(["a"]) == []
    assert fs.select_providers(["tavily"]) == [tavily]
    assert fs.select_providers(["", "exa"]) == [exa]
    assert fs.select_providers(["googlepse"]) == [google]


@pytest.mark.asyncio
async def test_federated_rrf_score_uses_fusion_weights_not_position():
    """rrf_score is weight/(k+rank), not a 1/(1+position) rewrite."""
    only = _StubProvider(
        "Tavily",
        [
            {
                "title": "Top",
                "url": "https://example.com/top",
                "snippet": "s",
                "source_provider": "tavily",
                "relevance_score": 1.0,
            },
            {
                "title": "Second",
                "url": "https://example.com/second",
                "snippet": "s",
                "source_provider": "tavily",
                "relevance_score": 0.5,
            },
        ],
    )
    fs = FederatedSearch([only], rrf_k=60)
    results = await fs.search("topic")
    by_url = {r.url: r.rrf_score for r in results}
    assert by_url["https://example.com/top"] == pytest.approx(1.0 / 61)
    assert by_url["https://example.com/second"] == pytest.approx(1.0 / 62)
    assert by_url["https://example.com/top"] != pytest.approx(1.0)


@pytest.mark.asyncio
async def test_rrf_dedupes_canonical_urls_within_provider():
    """Duplicate canonical URLs in one provider batch must not double-count RRF.

    Trigger: same canonical URL at two ranks in one batch.
    Expected: rrf_score == weight/(k+1) for the first hit, single rank entry.
    """
    only = _StubProvider(
        "Tavily",
        [
            {
                "title": "1",
                "url": "https://Example.com/path",
                "snippet": "x",
                "source_provider": "tavily",
                "relevance_score": 1.0,
            },
            {
                "title": "2",
                "url": "https://example.com/path/",
                "snippet": "y",
                "source_provider": "tavily",
                "relevance_score": 0.5,
            },
            {
                "title": "3",
                "url": "https://other.com/z",
                "snippet": "z",
                "source_provider": "tavily",
                "relevance_score": 0.1,
            },
        ],
    )
    fs = FederatedSearch([only], rrf_k=60)
    results = await fs.search("q")
    by_canon = {r.url.lower().rstrip("/"): r for r in results}
    dup = by_canon["https://example.com/path"]
    assert dup.rrf_score == pytest.approx(1.0 / 61)
    assert dup.rrf_score != pytest.approx(1.0 / 61 + 1.0 / 62)
    assert list(dup.provider_ranks.values()) == [1]


@pytest.mark.asyncio
async def test_intra_batch_duplicate_keeps_richer_content():
    """A later canonical duplicate must still donate raw_content and snippet."""
    only = _StubProvider(
        "Tavily",
        [
            {
                "title": "short",
                "url": "https://example.com/path",
                "snippet": "short",
                "raw_content": None,
                "source_provider": "tavily",
                "relevance_score": 1.0,
            },
            {
                "title": "full",
                "url": "https://example.com/path/",
                "snippet": "a much longer snippet",
                "raw_content": "FULL PAGE BODY",
                "source_provider": "tavily",
                "relevance_score": 0.5,
            },
        ],
    )
    results = await FederatedSearch([only], rrf_k=60).search("q")
    hit = next(r for r in results if "example.com/path" in r.url)
    assert hit.raw_content == "FULL PAGE BODY"
    assert hit.snippet == "a much longer snippet"
    assert list(hit.provider_ranks.values()) == [1]


@pytest.mark.asyncio
async def test_provider_weights_match_provider_name():
    """Weights keyed by SearchProvider.name must apply even when source_provider differs.

    Trigger: weights={'google pse': 10} with source_provider='google'.
    Expected: Google PSE hit RRF is boosted vs peer with weight 1.
    """

    class _Google:
        name = "Google PSE"
        network_egress = ()

        def search(self, q, **k):
            return [
                {
                    "title": "t",
                    "url": "https://example.com/a",
                    "snippet": "s",
                    "source_provider": "google",
                }
            ]

    class _Other:
        name = "other"
        network_egress = ()

        def search(self, q, **k):
            return [
                {
                    "title": "t2",
                    "url": "https://example.com/b",
                    "snippet": "s2",
                    "source_provider": "other",
                }
            ]

    by_name = await FederatedSearch(
        [_Google(), _Other()],
        provider_weights={"google pse": 10.0, "other": 1.0},
        rrf_k=60,
    ).search("q")
    scores = {r.url: r.rrf_score for r in by_name}
    assert scores["https://example.com/a"] == pytest.approx(10.0 / 61)
    assert scores["https://example.com/b"] == pytest.approx(1.0 / 61)

    by_source = await FederatedSearch(
        [_Google(), _Other()],
        provider_weights={"google": 10.0, "other": 1.0},
        rrf_k=60,
    ).search("q")
    scores2 = {r.url: r.rrf_score for r in by_source}
    assert scores2["https://example.com/a"] == pytest.approx(10.0 / 61)
    assert scores2["https://example.com/b"] == pytest.approx(1.0 / 61)


@pytest.mark.asyncio
async def test_federated_search_skips_non_numeric_score():
    """A bad relevance_score must not abort sibling hits from the same batch."""
    mixed = _StubProvider(
        "Tavily",
        [
            {
                "title": "bad",
                "url": "https://example.com/bad",
                "snippet": "x",
                "source_provider": "tavily",
                "relevance_score": "not-a-number",
            },
            {
                "title": "good",
                "url": "https://example.com/ok",
                "snippet": "fine",
                "source_provider": "tavily",
                "relevance_score": 0.9,
            },
            {
                "title": "dict-body",
                "url": "https://example.com/dict",
                "snippet": "s",
                "raw_content": {"markdown": "x"},
                "source_provider": "tavily",
                "relevance_score": 0.1,
            },
        ],
    )
    results = await FederatedSearch([mixed]).search("topic")
    urls = {r.url for r in results}
    assert "https://example.com/ok" in urls
    assert "https://example.com/bad" in urls
    assert "https://example.com/dict" in urls


@pytest.mark.asyncio
async def test_federated_search_skips_leading_non_dict_and_blank_url():
    """A junk first row must not abort merge or consume rank 1."""
    mixed = _StubProvider(
        "Tavily",
        [
            "not-a-dict",
            {
                "title": "blank",
                "url": "",
                "snippet": "x",
                "source_provider": "tavily",
            },
            {
                "title": "Good",
                "url": "https://example.com/good",
                "snippet": "topic",
                "source_provider": "tavily",
            },
        ],
    )
    results = await FederatedSearch([mixed]).search("topic")
    assert results
    assert results[0].url == "https://example.com/good"
    assert results[0].provider_ranks.get("tavily") == 1


@pytest.mark.asyncio
async def test_federated_non_list_batch_is_typed_failure():
    class _Bad:
        name = "bad"
        network_egress = ()

        def search(self, query, **kwargs):
            return 42

    with pytest.raises(ToolInvocationError):
        await FederatedSearch([_Bad()]).search("q")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_federated_merge_drops_non_http_and_metadata_hosts():
    junk = _StubProvider(
        "Tavily",
        [
            {"title": "js", "url": "javascript:alert(1)", "snippet": "x"},
            {
                "title": "imds",
                "url": "http://169.254.169.254/latest/meta-data/",
                "snippet": "x",
            },
            {"title": "ok", "url": "https://example.com/ok", "snippet": "x"},
        ],
    )
    results = await FederatedSearch([junk]).search("q")
    urls = [item.url for item in results]
    assert urls == ["https://example.com/ok"]
