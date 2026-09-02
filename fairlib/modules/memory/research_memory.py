"""Persistent research memory and shared document ingestion helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fairlib.core.interfaces.chunking import ChunkingStrategy
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.types import Document
from fairlib.modules.memory.web_ingest import (
    canonicalize_url,
    content_digest,
)

_EMBED_VERSION = "v1"


def source_id_for_url(url: str) -> str:
    return hashlib.sha256(canonicalize_url(url).encode("utf-8")).hexdigest()


def version_id_for(url: str, content_hash: str) -> str:
    payload = f"{canonicalize_url(url)}|{content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_id_for(
    version_id: str, chunk_index: int, *, embedding_version: str = _EMBED_VERSION
) -> str:
    payload = f"{version_id}|{chunk_index}|{embedding_version}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def documents_from_acquired_source(
    *,
    url: str,
    text: str,
    query: str,
    acquisition_provider: str,
    chunker: ChunkingStrategy,
    max_chunk_chars: int = 2400,
    title: str = "",
    author: str | None = None,
    date_published: str | None = None,
    source_provider: str = "",
    quality: dict[str, float] | None = None,
    content_kind: str = "full_page",
    embedding_version: str = _EMBED_VERSION,
) -> list[Document]:
    """Build provenance-aware Document chunks with deterministic identities."""
    digest = content_digest(text)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    sid = source_id_for_url(url)
    vid = version_id_for(url, digest)
    documents: list[Document] = []

    if hasattr(chunker, "split_hierarchical"):
        units = chunker.split_hierarchical(text, max_chars=max_chunk_chars)
        for unit in units:
            cid = chunk_id_for(
                vid, unit.chunk_index, embedding_version=embedding_version
            )
            parent_id = f"{vid}:parent:{unit.parent_index}"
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
                "chunk_index": unit.chunk_index,
                "content_hash": digest,
                "content_kind": content_kind,
                "source_id": sid,
                "version_id": vid,
                "chunk_id": cid,
                "parent_id": parent_id,
                "heading_path": list(unit.heading_path),
                "token_start": unit.token_start,
                "token_end": unit.token_end,
                "embedding_version": embedding_version,
            }
            if quality:
                metadata["quality"] = quality
            documents.append(Document(page_content=unit.text, metadata=metadata))
        return documents

    chunks = chunker.split_text(text, max_chars=max_chunk_chars)
    for index, chunk in enumerate(chunks):
        cid = chunk_id_for(vid, index, embedding_version=embedding_version)
        metadata = {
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
            "source_id": sid,
            "version_id": vid,
            "chunk_id": cid,
            "parent_id": vid,
            "embedding_version": embedding_version,
        }
        if quality:
            metadata["quality"] = quality
        documents.append(Document(page_content=chunk, metadata=metadata))
    return documents


class ResearchMemoryStore:
    """Skip re-indexing unchanged canonical URL + content hash pairs.

    Dedup state is process-local by default and optionally persisted to a
    JSON sidecar so restarts do not re-ingest identical versions.
    """

    def __init__(
        self,
        vector_store: AbstractVectorStore,
        *,
        persist_path: str | Path | None = None,
    ) -> None:
        self.vector_store = vector_store
        self._persist_path = Path(persist_path) if persist_path else None
        self._seen: set[tuple[str, str]] = set()
        self._load()

    def should_index(self, url: str, text: str) -> bool:
        key = (canonicalize_url(url), content_digest(text))
        return key not in self._seen

    def mark_indexed(self, url: str, text: str) -> None:
        self._seen.add((canonicalize_url(url), content_digest(text)))
        self._save()

    def add_documents(self, documents: list[Document]) -> None:
        if documents:
            self.vector_store.add_documents(documents)

    def _load(self) -> None:
        if self._persist_path is None or not self._persist_path.exists():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for item in raw.get("seen") or []:
                if isinstance(item, list) and len(item) == 2:
                    self._seen.add((str(item[0]), str(item[1])))
        except (OSError, json.JSONDecodeError, TypeError):
            self._seen = set()

    def _save(self) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seen": sorted([list(item) for item in self._seen])}
        self._persist_path.write_text(
            json.dumps(payload, ensure_ascii=True), encoding="utf-8"
        )
