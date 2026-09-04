"""Live web search results -> vector-store ingestion for RAG."""

from __future__ import annotations

import asyncio
import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import bounded, scrub_provider_text
from fairlib.core.log import get_logger
from fairlib.core.types import Document

logger = get_logger(__name__)

_UTM_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
    }
)
# Align with scrub_provider_text query-key shapes (suffix key|token|secret|...);
# drop rather than redact for stable dedup keys used as stored URLs.
# Exact alternates alone miss compound names such as access_token / client_secret.
_SENSITIVE_QUERY_KEY_RE = re.compile(
    # Suffix key|token|secret|password|signature catches access_token, X-Amz-Signature, ...
    # Exact awsaccesskeyid / x-amz-* cover AWS signed-URL variants that lack those suffixes.
    # Exact jwt covers bare JWT query params (does not end in token/key/...).
    r"(?i)^(?:[a-z0-9_-]{0,64}(?:key|token|secret|password|signature)|sig|jwt|"
    r"auth[a-z_]{0,64}|awsaccesskeyid|x-amz-[a-z0-9-]{0,64})$"
)


def canonicalize_url(url: str) -> str:
    """Normalize URL for deduplication (strip fragment, utm/secrets, lowercase host)."""
    if not url:
        return url
    try:
        parsed = urlparse(url.strip())
        port = parsed.port
    except ValueError:
        # Malformed netloc/port: caller skips the hit instead of aborting merge.
        return ""
    host = (parsed.hostname or "").lower()
    # urlparse.hostname strips brackets; restore them so IPv6 netlocs reparse.
    if host and ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if port and port not in (80, 443):
        netloc = f"{host}:{port}"
    else:
        netloc = host
    # Never retain URL userinfo in canonical/storage form.
    filtered = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in _UTM_PARAMS and not _SENSITIVE_QUERY_KEY_RE.match(key)
    ]
    query = urlencode(filtered)
    path = parsed.path or ""
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), netloc, path, "", query, ""))


def content_digest(text: str) -> str:
    """SHA-256 hex digest of normalized text content."""
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class WebIngestionReport(BaseModel):
    """Summary of a single web-to-RAG ingestion run."""

    query: str
    discovered: int = 0
    indexed_sources: int = 0
    indexed_chunks: int = 0
    skipped_sources: int = 0
    duplicate_sources: int = 0
    failures: list[str] = Field(default_factory=list)


class WebRAGIngestor:
    """Search the live web and index full-page content into a vector store."""

    def __init__(
        self,
        searcher: AbstractTool,
        vector_store: AbstractVectorStore,
        *,
        chunker: ChunkingStrategy,
        max_chunk_chars: int = 2400,
        allow_snippet_fallback: bool = False,
    ) -> None:
        self.searcher = searcher
        self.vector_store = vector_store
        self.chunker = chunker
        self.max_chunk_chars = max_chunk_chars
        self.allow_snippet_fallback = allow_snippet_fallback

    async def aingest(
        self,
        query: str,
        *,
        search_type: str = "general",
    ) -> WebIngestionReport:
        """Search, dedupe, chunk, and index web documents."""
        return await asyncio.to_thread(
            self._ingest_sync, query, search_type=search_type
        )

    def _ingest_sync(self, query: str, *, search_type: str) -> WebIngestionReport:
        report = WebIngestionReport(query=query)
        try:
            results = self.searcher.search_results(
                query,
                search_type=search_type,
                extract_content=True,
            )
        except ToolInvocationError as exc:
            report.failures.append(bounded(scrub_provider_text(exc), 500))
            return report

        report.discovered = len(results)
        seen: set[tuple[str, str]] = set()
        documents: list[Document] = []
        prepared_sources = 0
        retrieved_at = datetime.now(timezone.utc).isoformat()

        for item in results:
            url = (item.get("url") or "").strip()
            if not url:
                report.skipped_sources += 1
                continue
            try:
                # Same dual-manager egress contract as research acquisition.
                from fairlib.modules.research.content_acquisition import (
                    _validate_target_egress,
                )

                _validate_target_egress(url, tool_name="web_rag_ingest")
            except ToolInvocationError as exc:
                report.failures.append(bounded(scrub_provider_text(exc), 500))
                report.skipped_sources += 1
                continue
            raw_content = item.get("raw_content")
            content_kind = "full_page"

            if not raw_content or not str(raw_content).strip():
                if self.allow_snippet_fallback and item.get("snippet"):
                    raw_content = item["snippet"]
                    content_kind = "snippet"
                else:
                    report.skipped_sources += 1
                    continue

            body = str(raw_content).strip()
            if not body:
                report.skipped_sources += 1
                continue

            canonical = canonicalize_url(url)
            digest = content_digest(body)
            dedupe_key = (canonical, digest)
            if dedupe_key in seen:
                report.duplicate_sources += 1
                continue
            seen.add(dedupe_key)

            chunks = self.chunker.split_text(body, max_chars=self.max_chunk_chars)
            if not chunks:
                report.skipped_sources += 1
                continue

            for index, chunk in enumerate(chunks):
                metadata: dict[str, Any] = {
                    "source": canonical,
                    "url": canonical,
                    "title": item.get("title", ""),
                    "author": item.get("author"),
                    "date_published": item.get("date_published"),
                    "retrieved_at": retrieved_at,
                    "search_query": query,
                    "search_provider": item.get("source_provider", ""),
                    "chunk_index": index,
                    "content_hash": digest,
                    "content_kind": content_kind,
                }
                documents.append(Document(page_content=chunk, metadata=metadata))

            prepared_sources += 1

        if documents:
            try:
                self.vector_store.add_documents(documents)
            except Exception as exc:
                report.failures.append(bounded(scrub_provider_text(exc), 500))
                return report
            report.indexed_chunks = len(documents)
            report.indexed_sources = prepared_sources

        return report
