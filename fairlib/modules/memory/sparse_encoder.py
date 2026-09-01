"""In-process sparse lexical encoding for hybrid retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9_\-./]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SparseLexicalEncoder:
    """BM25-style sparse vectors using hashed term indices."""

    def __init__(self, *, dim: int = 2**18) -> None:
        self.dim = dim
        self._doc_freq: Counter[str] = Counter()
        self._doc_count = 0

    def fit(self, documents: list[str]) -> None:
        """Replace corpus statistics (legacy); prefer update() for incremental ingest."""
        self._doc_freq.clear()
        self._doc_count = 0
        self.update(documents)

    def update(self, documents: list[str]) -> None:
        """Accumulate document-frequency statistics without discarding prior corpus."""
        if not documents:
            return
        self._doc_count += len(documents)
        for doc in documents:
            for term in set(tokenize(doc)):
                self._doc_freq[term] += 1

    def encode_document(self, text: str) -> dict[int, float]:
        counts = Counter(tokenize(text))
        total = sum(counts.values()) or 1
        vector: dict[int, float] = {}
        for term, tf in counts.items():
            idx = _term_index(term, self.dim)
            idf = math.log(1 + (self._doc_count / (1 + self._doc_freq.get(term, 0))))
            vector[idx] = vector.get(idx, 0.0) + (tf / total) * idf
        return vector

    def encode_query(self, text: str) -> dict[int, float]:
        counts = Counter(tokenize(text))
        vector: dict[int, float] = {}
        for term, tf in counts.items():
            idx = _term_index(term, self.dim)
            idf = math.log(1 + (self._doc_count / (1 + self._doc_freq.get(term, 0))))
            vector[idx] = vector.get(idx, 0.0) + tf * idf
        return vector


def _term_index(term: str, dim: int) -> int:
    digest = hashlib.sha256(term.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % dim
