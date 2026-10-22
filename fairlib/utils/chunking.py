# <NOT_REVIEWED>
"""Pluggable chunking strategies for RAG ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Protocol

from fairlib.core.errors import ConfigurationError


class ChunkingStrategy(Protocol):
    """Protocol implemented by document chunkers."""

    @property
    def name(self) -> str:
        """Short label identifying the strategy."""
        ...

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        """Split text into chunks whose size is bounded where possible."""
        ...


def _clean_chunks(chunks: Iterable[str]) -> list[str]:
    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


@dataclass(frozen=True)
class FixedSizeChunker:
    """Chunk by fixed character width with optional overlap."""

    overlap: int = 0
    name: str = "fixed"

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        if max_chars <= 0:
            raise ConfigurationError("max_chars must be > 0.")
        if self.overlap < 0:
            raise ConfigurationError("overlap must be >= 0.")
        if self.overlap >= max_chars:
            raise ConfigurationError("overlap must be smaller than max_chars.")
        clean = text.strip()
        if not clean:
            return []
        step = max_chars - self.overlap
        return _clean_chunks(
            clean[i : i + max_chars] for i in range(0, len(clean), step)
        )


@dataclass(frozen=True)
class SentenceChunker:
    """Chunk by sentence boundaries while respecting a maximum size."""

    name: str = "sentence"

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        if max_chars <= 0:
            raise ConfigurationError("max_chars must be > 0.")
        sentences = _split_sentences(text)
        return _pack_units(sentences, max_chars=max_chars)


@dataclass(frozen=True)
class SemanticChunker:
    """Chunk by paragraphs first, then sentences, preserving topic locality."""

    name: str = "semantic"

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        if max_chars <= 0:
            raise ConfigurationError("max_chars must be > 0.")
        units: list[str] = []
        for para in re.split(r"\n\s*\n+", text.strip()):
            para = para.strip()
            if not para:
                continue
            if len(para) <= max_chars:
                units.append(para)
            else:
                units.extend(_split_sentences(para))
        return _pack_units(units, max_chars=max_chars)


def resolve_chunking_strategy(
    strategy: str | ChunkingStrategy | None,
) -> ChunkingStrategy:
    """Resolve a strategy name or object into a chunker instance."""

    if strategy is None:
        return SemanticChunker()
    if not isinstance(strategy, str) and hasattr(strategy, "split_text"):
        return strategy
    normalized = str(strategy).strip().lower().replace("_", "-")
    if normalized in {"semantic", "meaning", "by-meaning"}:
        return SemanticChunker()
    if normalized in {"sentence", "sentences", "by-sentence"}:
        return SentenceChunker()
    if normalized in {"fixed", "fixed-size", "fixed_size", "chars", "character"}:
        return FixedSizeChunker()
    raise ConfigurationError(f"Unknown chunking strategy: {strategy!r}.")


def _split_sentences(text: str) -> list[str]:
    # Keep punctuation with the sentence. This is intentionally lightweight and
    # dependency-free; callers can pass a custom ChunkingStrategy for NLP-heavy
    # segmentation.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return _clean_chunks(parts)


def _pack_units(units: Iterable[str], *, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in _clean_chunks(units):
        if len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(FixedSizeChunker().split_text(unit, max_chars=max_chars))
            continue
        candidate = unit if not current else f"{current} {unit}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return _clean_chunks(chunks)


__all__ = [
    "ChunkingStrategy",
    "FixedSizeChunker",
    "SemanticChunker",
    "SentenceChunker",
    "resolve_chunking_strategy",
]
