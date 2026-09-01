"""Persistent research memory and shared document ingestion helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.types import Document
from fairlib.modules.memory.web_ingest import (
    canonicalize_url,
    content_digest,
)
from fairlib.utils.chunking import ChunkingStrategy, resolve_chunking_strategy


def documents_from_acquired_source(
    *,
    url: str,
    text: str,
    query: str,
    acquisition_provider: str,
    chunker: ChunkingStrategy | None = None,
    max_chunk_chars: int = 2400,
    title: str = "",
    author: str | None = None,
    date_published: str | None = None,
    source_provider: str = "",
    quality: dict[str, float] | None = None,
    content_kind: str = "full_page",
) -> list[Document]:
    """Build provenance-aware Document chunks from acquired web text."""
    chunker = chunker or resolve_chunking_strategy("semantic")
    digest = content_digest(text)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    chunks = chunker.split_text(text, max_chars=max_chunk_chars)
    documents: list[Document] = []
    for index, chunk in enumerate(chunks):
        metadata: dict[str, Any] = {
            "source": url,
            "url": url,
            "title": title,
            "author": author,
            "date_published": date_published,
            "retrieved_at": retrieved_at,
            "search_query": query,
            "search_provider": source_provider or acquisition_provider,
            "acquisition_provider": acquisition_provider,
            "chunk_index": index,
            "content_hash": digest,
            "content_kind": content_kind,
        }
        if quality:
            metadata["quality"] = quality
        documents.append(Document(page_content=chunk, metadata=metadata))
    return documents


class ResearchMemoryStore:
    """Skip re-indexing unchanged canonical URL + content hash pairs."""

    def __init__(self, vector_store: AbstractVectorStore) -> None:
        self.vector_store = vector_store
        self._seen: set[tuple[str, str]] = set()

    def should_index(self, url: str, text: str) -> bool:
        key = (canonicalize_url(url), content_digest(text))
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def add_documents(self, documents: list[Document]) -> None:
        if documents:
            self.vector_store.add_documents(documents)
