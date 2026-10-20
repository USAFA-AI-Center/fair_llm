# <NOT_REVIEWED>
"""Pyright input for test_retriever_rerank, never run.

sentence-transformers' CrossEncoder must satisfy fairlib's CrossEncoderScorer
protocol as written, so an adopter passes it to the reranker unchanged.
"""

from sentence_transformers import CrossEncoder

from fairlib.core.interfaces.memory import CrossEncoderScorer


def accepts(scorer: CrossEncoderScorer) -> CrossEncoderScorer:
    return scorer


def passes(model: CrossEncoder) -> CrossEncoderScorer:
    return accepts(model)
