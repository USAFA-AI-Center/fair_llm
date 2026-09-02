"""Structural parent/child chunker for research ingestion (modules layer)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from fairlib.core.errors import ConfigurationError

_CHARS_PER_TOKEN = 4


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


def _clean(chunks: Iterable[str]) -> list[str]:
    return [c.strip() for c in chunks if c and c.strip()]


def _split_sentences(text: str) -> list[str]:
    return _clean(re.split(r"(?<=[.!?])\s+", text.strip()))


def _pack(units: Iterable[str], *, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for unit in _clean(units):
        if len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(unit), max_chars):
                chunks.append(unit[i : i + max_chars])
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
    return _clean(chunks)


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
        (p, "\n".join(body).strip()) for p, body in sections if "\n".join(body).strip()
    ]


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
                packed = _pack(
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
