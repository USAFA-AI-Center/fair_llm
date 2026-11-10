# <NOT_REVIEWED>
# fairlib/utils/chunking.py
"""The shipped chunkers for RAG ingestion, and how a strategy resolves to a chunker."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Iterable

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import type_name

if TYPE_CHECKING:
    from fairlib.core.interfaces.chunking import Chunker


def _clean_chunks(chunks: Iterable[str]) -> list[str]:
    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


def _checked_width(max_chars: int) -> None:
    if max_chars <= 0:
        raise ConfigurationError("max_chars must be > 0.")


def _fixed_width(text: str, max_chars: int) -> list[str]:
    clean = text.strip()
    return _clean_chunks(
        clean[i : i + max_chars] for i in range(0, len(clean), max_chars)
    )


async def fixed_size_chunks(text: str, max_chars: int) -> list[str]:
    """The "fixed" strategy: chunks of a fixed character width."""
    _checked_width(max_chars)
    return _fixed_width(text, max_chars)


async def _sentence_chunks(text: str, max_chars: int) -> list[str]:
    """The "sentence" strategy: sentence boundaries within a maximum size."""
    _checked_width(max_chars)
    return _pack_units(_split_sentences(text), max_chars=max_chars)


# A line that starts a markdown list item, and a paragraph that is one heading line.
_LIST_ITEM = re.compile(r"\n(?=[ \t]*(?:[*+-]|\d+[.)]) )")
_HEADING = re.compile(r"#{1,6} [^\n]*")


async def _semantic_chunks(text: str, max_chars: int) -> list[str]:
    """The "semantic" strategy: paragraphs, list items, then sentences, keeping topics together.

    A paragraph that is one markdown heading line starts a chunk, and each list
    item line is a unit, so a list lands in its heading's chunk when it fits. A
    unit longer than max_chars is cut at sentence ends.
    """
    _checked_width(max_chars)
    chunks: list[str] = []
    units: list[str] = []
    for para in re.split(r"\n\s*\n+", text.strip()):
        para = para.strip()
        if _HEADING.fullmatch(para):
            chunks.extend(_pack_units(units, max_chars=max_chars))
            units = []
        for unit in _LIST_ITEM.split(para):
            units.extend([unit] if len(unit) <= max_chars else _split_sentences(unit))
    return chunks + _pack_units(units, max_chars=max_chars)


def resolve_chunking_strategy(strategy: str | Chunker | None) -> Chunker:
    """Resolve a strategy name or a Chunker into the chunker to await.

    The names are "semantic" (the default), "sentence" and "fixed".

    Raises:
        ConfigurationError: For an unknown name, or anything else that cannot be
            called.
    """
    if strategy is None or strategy == "semantic":
        return _semantic_chunks
    if strategy == "sentence":
        return _sentence_chunks
    if strategy == "fixed":
        return fixed_size_chunks
    if type(strategy) is str:
        raise ConfigurationError(f"Unknown chunking strategy: {strategy!r}.")
    if callable(strategy):
        return strategy
    raise ConfigurationError(
        f"A chunking strategy is a name or an async callable; got a "
        f"{type_name(strategy)}."
    )


def _split_sentences(text: str) -> list[str]:
    # Keep punctuation with the sentence. This is intentionally lightweight and
    # dependency-free; callers can pass a Chunker of their own for NLP-heavy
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
            chunks.extend(_fixed_width(unit, max_chars))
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
    "fixed_size_chunks",
    "resolve_chunking_strategy",
]
