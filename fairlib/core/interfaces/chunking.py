"""Chunking contract for modules-layer ingestion (no utils import)."""

from __future__ import annotations

from typing import Protocol


class ChunkingStrategy(Protocol):
    """Protocol implemented by document chunkers."""

    name: str

    def split_text(self, text: str, *, max_chars: int) -> list[str]:
        """Split text into chunks whose size is bounded where possible."""
        ...
