# <NOT_REVIEWED>
"""The minimal partners a conformance suite runs a subject against.

A partner is the least a contract allows, so a component that passes beside
it asks for nothing beyond the contract. Each one subclasses its interface
directly and implements only what the interface requires, declares the least
it can, and refuses with a typed error anything beyond the contract. It
imports nothing from fairlib.modules, adds no public member its interface
does not declare, takes no keyword catch-all, never asks a peer what it is,
and does nothing a shipped class does as a courtesy. They are public, so an
adopter's own test can use them too.
"""

from __future__ import annotations

from typing import List, Sequence

from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.interfaces.tools import AbstractTool, ToolSource
from fairlib.core.types import ToolSourceContext


class MinimalEmbedder(AbstractEmbedder):
    """A fixed embedding per text, so every store sees the same vectors.

    It holds no dimension attribute, so a store that wants one fails.
    """

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        codes = [ord(c) for c in text] or [0]
        return [1.0, len(text) / 16.0, (sum(codes) % 97) / 97.0, 0.5]


class MinimalToolSource(ToolSource):
    """The tools it was given, the same at every step; it opens and closes nothing."""

    def __init__(self, tools: Sequence[AbstractTool] = ()) -> None:
        self.id = "minimal"
        self._tools = tuple(tools)

    async def tools(self, context: ToolSourceContext) -> Sequence[AbstractTool]:
        return self._tools


__all__ = ["MinimalEmbedder", "MinimalToolSource"]
