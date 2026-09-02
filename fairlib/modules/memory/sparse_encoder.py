"""Sparse term-frequency encoding for hybrid retrieval.

IDF is applied by Qdrant via SparseVectorParams(modifier=Modifier.IDF),
not by this encoder. Stored and query vectors are raw term frequencies.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9_\-./]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SparseTermEncoder:
    """Hashed term-frequency sparse vectors (no client-side IDF)."""

    def __init__(self, *, dim: int = 2**18) -> None:
        self.dim = dim

    def encode_document(self, text: str) -> dict[int, float]:
        return self._encode_tf(text)

    def encode_query(self, text: str) -> dict[int, float]:
        return self._encode_tf(text)

    def _encode_tf(self, text: str) -> dict[int, float]:
        counts = Counter(tokenize(text))
        vector: dict[int, float] = {}
        for term, tf in counts.items():
            idx = _term_index(term, self.dim)
            vector[idx] = vector.get(idx, 0.0) + float(tf)
        return vector


# Backward-compatible name; previously baked mutable corpus IDF into vectors.
SparseLexicalEncoder = SparseTermEncoder


def _term_index(term: str, dim: int) -> int:
    digest = hashlib.sha256(term.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % dim
