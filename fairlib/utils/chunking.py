"""Pluggable chunking strategies for RAG ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.chunking import ChunkingStrategy

# Approx token estimate without a tokenizer dependency.
_CHARS_PER_TOKEN = 4


def _clean_chunks(chunks: Iterable[str]) -> list[str]:
    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ChunkUnit:
    text: str
    heading_path: tuple[str, ...] = ()
    parent_index: int | None = None
    token_start: int = 0
    token_end: int = 0
    chunk_index: int = 0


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


@dataclass(frozen=True)
class HierarchicalChunker:
    """Heading-aware parent/child chunker with token-budget packing."""

    name: str = "hierarchical"
    child_max_tokens: int = 500
    parent_max_tokens: int = 2000

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        return [c.text for c in self.split_hierarchical(text, max_chars=max_chars)]

    def split_hierarchical(self, text: str, *, max_chars: int) -> list[ChunkUnit]:
        if max_chars <= 0:
            raise ConfigurationError("max_chars must be > 0.")
        child_chars = min(max_chars, self.child_max_tokens * _CHARS_PER_TOKEN)
        sections = _split_markdown_sections(text)
        children: list[ChunkUnit] = []
        token_cursor = 0
        parent_idx = 0
        for heading_path, body in sections:
            parent_budget = self.parent_max_tokens * _CHARS_PER_TOKEN
            offset = 0
            while offset < len(body):
                parent_text = body[offset : offset + parent_budget]
                offset += parent_budget
                packed = _pack_units(
                    _split_sentences(parent_text) or [parent_text],
                    max_chars=child_chars,
                )
                for piece in packed:
                    tok_len = estimate_tokens(piece)
                    children.append(
                        ChunkUnit(
                            text=piece,
                            heading_path=heading_path,
                            parent_index=parent_idx,
                            token_start=token_cursor,
                            token_end=token_cursor + tok_len,
                            chunk_index=len(children),
                        )
                    )
                    token_cursor += tok_len
                parent_idx += 1
        return children


def resolve_chunking_strategy(
    strategy: str | ChunkingStrategy | None,
) -> ChunkingStrategy:
    """Resolve a strategy name or object into a chunker instance."""

    if strategy is None:
        return SemanticChunker()
    if hasattr(strategy, "split_text"):
        return strategy  # type: ignore[return-value]
    normalized = str(strategy).strip().lower().replace("_", "-")
    if normalized in {"hierarchical", "parent-child", "structural"}:
        return HierarchicalChunker()
    if normalized in {"semantic", "meaning", "by-meaning"}:
        return SemanticChunker()
    if normalized in {"sentence", "sentences", "by-sentence"}:
        return SentenceChunker()
    if normalized in {"fixed", "fixed-size", "fixed_size", "chars", "character"}:
        return FixedSizeChunker()
    raise ConfigurationError(f"Unknown chunking strategy: {strategy!r}.")


def _split_markdown_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    lines = text.strip().splitlines()
    if not lines:
        return []
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$")
    sections: list[tuple[tuple[str, ...], list[str]]] = []
    path: list[str] = []
    buf: list[str] = []
    for line in lines:
        match = heading_re.match(line)
        if match:
            if buf or path:
                sections.append((tuple(path), list(buf)))
            level = len(match.group(1))
            title = match.group(2).strip()
            path = path[: level - 1] + [title]
            buf = []
        else:
            buf.append(line)
    if buf or path:
        sections.append((tuple(path), list(buf)))
    if not sections:
        return [((), text.strip())]
    return [
        (path, "\n".join(body).strip())
        for path, body in sections
        if "\n".join(body).strip()
    ]


def _split_sentences(text: str) -> list[str]:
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
    "ChunkUnit",
    "FixedSizeChunker",
    "HierarchicalChunker",
    "SemanticChunker",
    "SentenceChunker",
    "estimate_tokens",
    "resolve_chunking_strategy",
]
