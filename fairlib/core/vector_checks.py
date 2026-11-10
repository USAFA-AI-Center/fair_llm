# <NOT_REVIEWED>
# fairlib/core/vector_checks.py
"""The one reading of what an embedder answered, for every AbstractVectorStore.

A store calls checked_embedding_batch where documents enter it and
checked_vector_length where a vector meets the ones it holds, so no store loses
a document to a short answer or ranks over part of a vector. A vector here is
anything with a length that is not a str or bytes; whether its members are
numbers is left to the store.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, List, Optional, Sized, cast

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exact_isinstance, exception_text, type_name

_NOT_VECTORS = "The embedder answered something that is not vectors of one length"


@contextmanager
def _reading_an_answer() -> Generator[None, None, None]:
    """Turn what reading an embedder's answer raises into a typed refusal."""
    try:
        yield
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(f"{_NOT_VECTORS}: {exception_text(exc)}") from exc


def _length(vector: object) -> int:
    """The length of one vector; a str has a length and is still no vector."""
    if exact_isinstance(vector, (str, bytes)):
        raise ConfigurationError(f"{_NOT_VECTORS}: a {type_name(vector)}.")
    return len(cast(Sized, vector))


def checked_embedding_batch(
    vectors: List[List[float]], count: int
) -> List[List[float]]:
    """Return vectors, the embedder's answer for count documents, or refuse it.

    A store calls this before it stores anything of the call.

    Raises:
        ConfigurationError: When vectors are not count vectors, all of one
            non-zero length.
    """
    with _reading_an_answer():
        answered = len(vectors)
        lengths = {_length(vector) for vector in vectors}
    if answered != count or len(lengths) > 1 or 0 in lengths:
        raise ConfigurationError(
            f"The embedder answered {answered} vectors of lengths "
            f"{sorted(lengths)} for {count} documents; one vector per document, "
            "all of one length, is what a store can keep."
        )
    return vectors


def checked_vector_length(
    vector: List[float], held_length: Optional[int]
) -> List[float]:
    """Return vector, or refuse it for the vectors a store holds.

    held_length is the length of those vectors, and None when the store holds
    none, which takes a vector of any length.

    Raises:
        ConfigurationError: When vector is of another length than held_length.
    """
    if held_length is None:
        return vector
    with _reading_an_answer():
        length = _length(vector)
    if length != held_length:
        raise ConfigurationError(
            f"The embedder answered a vector of length {length}; this store "
            f"holds vectors of length {held_length}."
        )
    return vector
