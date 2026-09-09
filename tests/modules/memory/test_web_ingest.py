"""Tests for live web-to-RAG ingestion."""

import asyncio
from unittest.mock import MagicMock

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.types import Document
from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore
from fairlib.modules.memory.web_ingest import (
    WebRAGIngestor,
    canonicalize_url,
    content_digest,
)
from fairlib.utils.chunking import SemanticChunker

_CHUNKER = SemanticChunker()


@pytest.fixture(autouse=True)
def _no_live_dns_for_ingest(monkeypatch):
    from fairlib.modules.security.url_policy import validate_url_syntax

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        validate_url_syntax,
    )


class _FakeSearcher:
    def __init__(self, results=None, exc=None):
        self._results = results or []
        self._exc = exc
        self.calls = []

    def search_results(self, query, *, search_type="general", extract_content=False):
        self.calls.append(
            {
                "query": query,
                "search_type": search_type,
                "extract_content": extract_content,
            }
        )
        if self._exc:
            raise self._exc
        return self._results


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://Example.com/page#section", "https://example.com/page"),
        (
            "https://example.com/page?utm_source=x&id=1",
            "https://example.com/page?id=1",
        ),
    ],
)
def test_canonicalize_url(raw, expected):
    assert canonicalize_url(raw) == expected


def test_canonicalize_strips_url_userinfo():
    """Canonical form must not retain username:password or secret query keys."""
    raw = "https://user:s3cretPASS@example.com/path?api_key=LEAKKEY&keep=1"
    canonical = canonicalize_url(raw)
    assert "s3cretPASS" not in canonical
    assert "user@" not in canonical and "user:" not in canonical
    assert "LEAKKEY" not in canonical
    assert "api_key" not in canonical
    assert canonical == "https://example.com/path?keep=1"


def test_canonicalize_strips_oauth_compound_query_secrets():
    """Compound OAuth query keys must drop like scrub_provider_text does."""
    raw = (
        "https://example.com/cb?access_token=SECRET_AT&client_secret=SECRET_CS"
        "&id_token=SECRET_ID&refresh_token=SECRET_RT&session_token=SECRET_ST"
        "&api-key=HYPHEN_SECRET&keep=1"
    )
    canonical = canonicalize_url(raw)
    assert "SECRET_AT" not in canonical
    assert "SECRET_CS" not in canonical
    assert "SECRET_ID" not in canonical
    assert "SECRET_RT" not in canonical
    assert "SECRET_ST" not in canonical
    assert "HYPHEN_SECRET" not in canonical
    assert canonical == "https://example.com/cb?keep=1"


def test_canonicalize_strips_aws_signed_query_secrets():
    """AWS signed-URL query keys must not survive canonicalize_url."""
    raw = (
        "https://bucket.s3.amazonaws.com/o?AWSAccessKeyId=AKIATEST"
        "&Signature=sig1&X-Amz-Signature=sig2&X-Amz-Credential=cred&keep=1"
    )
    canonical = canonicalize_url(raw)
    assert "AKIATEST" not in canonical
    assert "sig1" not in canonical and "sig2" not in canonical
    assert "cred" not in canonical
    assert "AWSAccessKeyId" not in canonical
    assert "X-Amz-Signature" not in canonical
    assert "X-Amz-Credential" not in canonical
    assert canonical == "https://bucket.s3.amazonaws.com/o?keep=1"


def test_canonicalize_keeps_ordinary_query_keys():
    """Pagination and author keys are not credentials and must survive fetch URL cleanup."""
    from fairlib.modules.research.content_acquisition import _url_for_fetch

    assert (
        canonicalize_url("https://example.org/search?author=smith&q=rag")
        == "https://example.org/search?author=smith&q=rag"
    )
    assert "page_token=abc" in canonicalize_url(
        "https://example.org/search?page_token=abc&q=rag"
    )
    assert "pwd=" not in canonicalize_url("https://zoom.us/j/123?pwd=SECRET&q=1")
    assert "passwd=" not in canonicalize_url("https://example.com/p?passwd=S&q=1")
    fetched = _url_for_fetch("https://example.org/search?author=smith&q=rag")
    assert "author=smith" in fetched


def test_canonicalize_strips_session_query_secret():
    """Exact folded 'session' key must drop like other credential params."""
    from fairlib.core.limits import is_sensitive_query_key

    assert is_sensitive_query_key("session")
    assert is_sensitive_query_key("code")
    assert is_sensitive_query_key("state")
    assert is_sensitive_query_key("cookie")
    assert is_sensitive_query_key("sid")
    assert not is_sensitive_query_key("page_token")
    assert not is_sensitive_query_key("author")
    raw = "https://example.com/cb?session=secret&keep=1"
    canonical = canonicalize_url(raw)
    assert "secret" not in canonical
    assert "session=" not in canonical
    assert "keep=1" in canonical


def test_canonicalize_strips_camelcase_and_hyphen_credential_keys():
    """Folded credential names must drop; author/page_token must survive."""
    from fairlib.core.limits import is_sensitive_query_key, scrub_provider_text

    raw = (
        "https://example.com/cb?accessToken=SECRET1&clientSecret=SECRET2"
        "&x-api-key=SECRET3&oauth_token=SECRET4&private_key=SECRET5"
        "&secret_key=SECRET6&aws_access_key_id=AKIATEST"
        "&aws_secret_access_key=SECRET7&keep=1"
    )
    canonical = canonicalize_url(raw)
    for leak in (
        "SECRET1",
        "SECRET2",
        "SECRET3",
        "SECRET4",
        "SECRET5",
        "SECRET6",
        "AKIATEST",
        "SECRET7",
    ):
        assert leak not in canonical
        assert leak not in scrub_provider_text(raw)
    assert "keep=1" in canonical
    assert not is_sensitive_query_key("author")
    assert not is_sensitive_query_key("page_token")
    assert is_sensitive_query_key("accessToken")
    assert is_sensitive_query_key("x-api-key")


def test_scrub_and_canonicalize_walk_full_credential_vocab():
    """Every folded secret name and prefix must redact on both paths."""
    from fairlib.core.limits import (
        _EXACT_SENSITIVE_FOLDED,
        _SENSITIVE_QUERY_PREFIXES,
        scrub_provider_text,
    )

    for name in sorted(_EXACT_SENSITIVE_FOLDED):
        raw = f"https://example.com/x?{name}=SECRETVALUE&keep=1"
        assert "SECRETVALUE" not in canonicalize_url(raw), name
        assert "SECRETVALUE" not in scrub_provider_text(raw), name
    for prefix in _SENSITIVE_QUERY_PREFIXES:
        raw = f"https://example.com/x?{prefix}extra=SECRETVALUE&keep=1"
        assert "SECRETVALUE" not in canonicalize_url(raw), prefix
        assert "SECRETVALUE" not in scrub_provider_text(raw), prefix
    for raw in (
        "https://h/cb#access_token=SECRETVALUE",
        "https://search/?q=https://h/p?api_key=SECRETVALUE",
        "?q=1&amp;api_key=SECRETVALUE",
        "?q=1;token=SECRETVALUE",
        "https://h/token=SECRETVALUE/x",
    ):
        assert "SECRETVALUE" not in scrub_provider_text(raw), raw
    kept = scrub_provider_text(
        "https://example.com/x?author=smith&page_token=abc&monkey=1&q=1"
    )
    assert "smith" in kept
    assert "abc" in kept
    assert "monkey=1" in kept


def test_canonicalize_strips_jwt_query_key():
    """Exact query key jwt must be dropped like other secret-bearing params.

    Trigger: https://example.com/x?jwt=eyJhbGciOi...&keep=1
    Expected: jwt value absent; keep=1 retained.
    """
    raw = "https://example.com/x?jwt=eyJhbGciOiJIUzI1NiJ9.payload.sig&keep=1"
    canonical = canonicalize_url(raw)
    assert "eyJhbGciOi" not in canonical
    assert "jwt=" not in canonical
    assert canonical == "https://example.com/x?keep=1"


def test_canonicalize_url_bad_port_returns_empty():
    """Out-of-range port must not raise; callers skip the empty canonical."""
    assert canonicalize_url("http://example.com:99999/") == ""


def test_canonicalize_url_keeps_keys_path_for_fetch():
    """canonicalize_url is the fetch URL; path secrets stay, logs use scrub."""
    from fairlib.core.limits import scrub_provider_text

    raw = "https://api.example.com/v1/keys/SEC_PATHKEY/models"
    canonical = canonicalize_url(raw)
    assert canonical == "https://api.example.com/v1/keys/SEC_PATHKEY/models"
    assert "SEC_PATHKEY" not in scrub_provider_text(canonical)


def test_canonicalize_url_preserves_ipv6_brackets():
    """IPv6 hosts must keep brackets so urlparse can round-trip the host."""
    from urllib.parse import urlparse

    raw = "https://[2001:db8::1]:8443/path?keep=1"
    canonical = canonicalize_url(raw)
    assert canonical == "https://[2001:db8::1]:8443/path?keep=1"
    assert urlparse(canonical).hostname == "2001:db8::1"
    assert urlparse(canonical).port == 8443


def test_content_digest_stable():
    assert content_digest("hello  world") == content_digest("hello world")


def test_ingest_does_not_import_research_layer(monkeypatch):
    """Memory ingest must call security egress, not load research at call time."""
    import sys

    monkeypatch.setattr(
        "fairlib.modules.security.url_policy.validate_fetch_url",
        lambda url, tool_name=None: ("example.com", 443),
    )
    for name in list(sys.modules):
        if name.startswith("fairlib.modules.research"):
            monkeypatch.delitem(sys.modules, name, raising=False)

    class _Searcher:
        def search_results(self, *a, **k):
            return [
                {
                    "url": "https://example.com/p",
                    "raw_content": "enough text to index as a page body here",
                }
            ]

    class _Store:
        def add_documents(self, docs):
            return None

    from fairlib.modules.memory.web_ingest import WebRAGIngestor

    WebRAGIngestor(_Searcher(), _Store(), chunker=_CHUNKER)._ingest_sync(
        "q", search_type="general"
    )
    loaded = [m for m in sys.modules if m.startswith("fairlib.modules.research")]
    assert loaded == []


def test_ingest_indexes_full_pages_with_metadata():
    searcher = _FakeSearcher(
        [
            {
                "title": "Paper",
                "url": "https://arxiv.org/abs/123",
                "snippet": "short",
                "raw_content": "Paragraph one.\n\nParagraph two with more detail.",
                "author": "Alice",
                "date_published": "2025-01-01",
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(
        searcher, store, chunker=SemanticChunker(), max_chunk_chars=2000
    )

    report = asyncio.run(ingestor.aingest("agentic rag"))

    assert report.discovered == 1
    assert report.indexed_sources == 1
    assert report.indexed_chunks >= 1
    assert report.skipped_sources == 0
    assert searcher.calls[0]["extract_content"] is True

    doc = next(iter(store.documents.values()))
    assert doc.metadata["url"] == "https://arxiv.org/abs/123"
    assert doc.metadata["search_query"] == "agentic rag"
    assert doc.metadata["search_provider"] == "tavily"
    assert doc.metadata["chunk_index"] == 0
    assert doc.metadata["content_kind"] == "full_page"


def test_ingest_metadata_stores_credential_free_canonical_url():
    """Document source/url metadata must not retain userinfo or secret query keys."""
    raw = "https://user:SECRETpass@example.com/path?api_key=LEAKKEY&keep=1"
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": raw,
                "raw_content": "Indexed body with enough text to chunk.",
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.indexed_sources == 1
    doc = next(iter(store.documents.values()))
    assert doc.metadata["url"] == "https://example.com/path?keep=1"
    assert doc.metadata["source"] == doc.metadata["url"]
    assert "SECRETpass" not in doc.metadata["url"]
    assert "LEAKKEY" not in doc.metadata["url"]
    assert "api_key" not in doc.metadata["url"]


def test_ingest_skips_snippets_by_default():
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "https://example.com/a",
                "snippet": "only snippet",
                "raw_content": None,
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.skipped_sources == 1
    assert report.indexed_sources == 0
    assert not store.documents


def test_ingest_snippet_fallback_when_enabled():
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "https://example.com/a",
                "snippet": "snippet body",
                "raw_content": None,
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(
        searcher, store, chunker=_CHUNKER, allow_snippet_fallback=True
    )

    report = asyncio.run(ingestor.aingest("q"))

    assert report.indexed_sources == 1
    doc = next(iter(store.documents.values()))
    assert doc.metadata["content_kind"] == "snippet"


def test_ingest_deduplicates_url_and_content():
    body = "Same content on two URLs."
    searcher = _FakeSearcher(
        [
            {
                "title": "A",
                "url": "https://example.com/a?utm_source=1",
                "raw_content": body,
                "source_provider": "tavily",
            },
            {
                "title": "B",
                "url": "https://example.com/a",
                "raw_content": body,
                "source_provider": "tavily",
            },
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.indexed_sources == 1
    assert report.duplicate_sources == 1


def test_ingest_skips_empty_content():
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "https://example.com/a",
                "raw_content": "   ",
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.skipped_sources == 1
    assert not store.documents


def test_ingest_search_failure_returns_report():
    searcher = _FakeSearcher(
        exc=ToolInvocationError("all failed", tool_name="web_searcher")
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.failures
    assert report.indexed_sources == 0


def test_ingest_skips_when_network_egress_denied():
    """Security-manager egress deny must skip indexing without writing the store.

    Trigger: fetch URL policy passes; ambient manager denies the host.
    Expected: failure recorded, skipped_sources incremented, no documents indexed.
    """
    from fairlib.core.errors import NetworkEgressDeniedError
    from fairlib.core.security_context import security_manager_scope

    class _Deny:
        def validate_network_egress(self, host, port):
            raise NetworkEgressDeniedError(
                "no", host=host, port=port, tool_name="web_rag_ingest"
            )

    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "https://evil.example/page",
                "raw_content": "Indexed body with enough text to chunk.",
                "source_provider": "tavily",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    with security_manager_scope(_Deny()):
        report = asyncio.run(ingestor.aingest("q"))

    assert report.discovered == 1
    assert report.indexed_sources == 0
    assert report.skipped_sources == 1
    assert report.failures
    assert not store.documents


def test_ingest_search_failure_scrubs_exception_text():
    """Searcher failure lines must redact api_key= and Google key shapes."""
    forged = "AIzaSySECRETKEY1234567890123456789012"
    searcher = _FakeSearcher(
        exc=ToolInvocationError(
            f"all failed api_key=LEAK {forged}",
            tool_name="web_searcher",
        )
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    joined = " ".join(report.failures)
    assert "LEAK" not in joined
    assert "AIzaSy" not in joined
    assert forged not in joined


def test_ingest_calls_vector_store_add_documents():
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "https://example.com/a",
                "raw_content": "word " * 100,
                "source_provider": "tavily",
            }
        ]
    )
    store = MagicMock(spec=InMemoryVectorStore)
    store.add_documents = MagicMock()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER, max_chunk_chars=50)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.indexed_chunks > 1
    store.add_documents.assert_called_once()
    docs = store.add_documents.call_args[0][0]
    assert all(isinstance(d, Document) for d in docs)


def test_ingest_skips_blocked_url():
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "http://127.0.0.1/internal",
                "raw_content": "blocked",
                "source_provider": "tavily",
            }
        ]
    )
    store = MagicMock(spec=InMemoryVectorStore)
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)
    report = asyncio.run(ingestor.aingest("q"))
    assert report.indexed_chunks == 0
    assert report.skipped_sources == 1
    assert report.failures


def test_ingest_skips_empty_url_with_raw_content():
    """Empty/missing URL must skip the source and not index raw_content."""
    searcher = _FakeSearcher(
        [
            {
                "title": "T",
                "url": "",
                "raw_content": "body text that would otherwise be indexed",
                "source_provider": "fake",
            }
        ]
    )
    store = InMemoryVectorStore()
    ingestor = WebRAGIngestor(searcher, store, chunker=_CHUNKER)

    report = asyncio.run(ingestor.aingest("q"))

    assert report.discovered == 1
    assert report.indexed_chunks == 0
    assert report.indexed_sources == 0
    assert report.skipped_sources == 1
    assert not store.documents
