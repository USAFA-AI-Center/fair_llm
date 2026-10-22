# <NOT_REVIEWED>
# fairlib/modules/memory/retriever_rerank.py

from __future__ import annotations

import asyncio
import itertools
import math
import numbers
from typing import List, Sequence, cast

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.interfaces.memory import AbstractRetriever, CrossEncoderScorer
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.types import Document


def _checked_rerank_k(rerank_k: object) -> int:
    if type(rerank_k) is not int or rerank_k < 1:
        shown = rerank_k if type(rerank_k) is int else type_name(rerank_k)
        raise ConfigurationError(
            f"CrossEncoderRerankingRetriever rerank_k must be an int of at least 1; "
            f"got {shown}."
        )
    return rerank_k


def _checked_scorer(cross_encoder: object) -> CrossEncoderScorer:
    try:
        predict = getattr(cross_encoder, "predict", None)
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"The cross-encoder's predict could not be read: {exception_text(exc)}"
        ) from exc
    if not callable(predict):
        raise ConfigurationError(
            f"A {type_name(cross_encoder)} has no callable predict, so it is not a "
            "CrossEncoderScorer."
        )
    return cast(CrossEncoderScorer, cross_encoder)


def _scores(
    cross_encoder: CrossEncoderScorer, pairs: list[tuple[str, str]]
) -> List[float]:
    """Return one finite float per pair, read from at most one score past the pairs.

    Raises:
        ConfigurationError: When predict or reading its result raises (a
            FairlibError propagates), the result holds another number of
            scores, or a score is not a finite real number (a bool, a str,
            an array or a tensor included), naming the index.
    """
    try:
        result = cross_encoder.predict(pairs)
        read = list(itertools.islice(iter(result), len(pairs) + 1))
    except FairlibError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"The cross-encoder's predict failed: {exception_text(exc)}"
        ) from exc
    if len(read) != len(pairs):
        found = "more than" if len(read) > len(pairs) else f"only {len(read)} of"
        raise ConfigurationError(
            f"The cross-encoder returned {found} the {len(pairs)} scores expected, "
            "one per pair."
        )
    scores: List[float] = []
    for index, score in enumerate(read):
        if exact_isinstance(score, bool) or not exact_isinstance(score, numbers.Real):
            raise ConfigurationError(
                f"Cross-encoder score {index} is {type_name(score)}; a score is a "
                "real number (a Python or numpy int or float)."
            )
        try:
            value = float(score)
        except Exception as exc:
            raise ConfigurationError(
                f"Cross-encoder score {index} ({type_name(score)}) could not be read "
                f"as a float: {exception_text(exc)}"
            ) from exc
        if not math.isfinite(value):
            raise ConfigurationError(
                f"Cross-encoder score {index} is {value!r}; a score is finite."
            )
        scores.append(value)
    return scores


def _ranked(
    candidates: Sequence[Document], scores: List[float], top_k: int
) -> List[Document]:
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in order[:top_k]]


class CrossEncoderRerankingRetriever(AbstractRetriever):
    """Wraps another retriever and re-ranks its candidates with a cross-encoder.

    cross_encoder is any CrossEncoderScorer (sentence-transformers'
    CrossEncoder conforms); rerank_k, the number of candidates fetched and
    scored, is an int of at least 1.

    Raises:
        ConfigurationError: At construction, when rerank_k is not an int of
            at least 1 or cross_encoder has no callable predict; at
            retrieval, when the scores break the CrossEncoderScorer rule.
    """

    def __init__(
        self,
        base: AbstractRetriever,
        cross_encoder: CrossEncoderScorer,
        rerank_k: int = 20,
    ) -> None:
        self.base = base
        self.cross_encoder = _checked_scorer(cross_encoder)
        self.rerank_k = _checked_rerank_k(rerank_k)

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        candidates: List[Document] = (
            self.base.retrieve(query, top_k=self.rerank_k, **kwargs) or []
        )
        if not candidates:
            return []
        pairs = [(query, doc.page_content) for doc in candidates]
        return _ranked(candidates, _scores(self.cross_encoder, pairs), top_k)

    async def aretrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Document]:
        candidates: List[Document] = await self.base.aretrieve(
            query, top_k=self.rerank_k, **kwargs
        )
        if not candidates:
            return []
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = await asyncio.to_thread(_scores, self.cross_encoder, pairs)
        return _ranked(candidates, scores, top_k)
