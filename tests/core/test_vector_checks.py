# tests/core/test_vector_checks.py
"""The one reading of an embedder's answer that every vector store shares."""

import pytest

from fairlib import checked_embedding_batch, checked_vector_length
from fairlib.core.errors import ConfigurationError


class _LengthOnly:
    """Has a length and cannot be iterated."""

    def __len__(self) -> int:
        return 2


class _RaisingLength:
    """Its own length raises something raw."""

    def __len__(self) -> int:
        raise ValueError("no length here")


def test_a_right_answer_is_returned_as_it_came():
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    assert checked_embedding_batch(vectors, 2) is vectors


def test_no_documents_and_no_vectors_is_a_right_answer():
    vectors = []
    assert checked_embedding_batch(vectors, 0) is vectors


@pytest.mark.parametrize(
    ("answer", "named"),
    [
        ([[1.0, 0.0]], r"answered 1 vectors of lengths \[2\] for 2 documents"),
        (
            [[1.0, 0.0]] * 3,
            r"answered 3 vectors of lengths \[2\] for 2 documents",
        ),
        (
            [[1.0, 0.0], [1.0]],
            r"answered 2 vectors of lengths \[1, 2\] for 2 documents",
        ),
        ([[], []], r"answered 2 vectors of lengths \[0\] for 2 documents"),
        ([], r"answered 0 vectors of lengths \[\] for 2 documents"),
    ],
    ids=["short", "long", "ragged", "zero-length", "empty"],
)
def test_an_answer_of_the_wrong_shape_is_refused_saying_what_came(answer, named):
    with pytest.raises(ConfigurationError, match=named):
        checked_embedding_batch(answer, 2)


@pytest.mark.parametrize(
    "answer",
    [
        None,
        1.0,
        [1.0, 2.0],
        ["a", "b"],
        [b"a", b"b"],
        "ab",
        _LengthOnly(),
        [_RaisingLength(), _RaisingLength()],
    ],
    ids=[
        "none",
        "number",
        "numbers",
        "strs",
        "bytes",
        "str",
        "length-only",
        "raising-length",
    ],
)
def test_what_is_not_vectors_is_refused_typed(answer):
    with pytest.raises(ConfigurationError, match="is not vectors of one length"):
        checked_embedding_batch(answer, 2)


def test_an_answer_that_reads_only_once_is_refused():
    with pytest.raises(ConfigurationError, match="is not vectors of one length"):
        checked_embedding_batch((vector for vector in [[1.0], [2.0]]), 2)  # pyright: ignore[reportArgumentType]


def test_a_vector_of_the_held_length_is_returned_as_it_came():
    vector = [1.0, 0.0]
    assert checked_vector_length(vector, 2) is vector


def test_a_vector_of_another_length_is_refused_naming_both():
    with pytest.raises(
        ConfigurationError,
        match="a vector of length 1; this store holds vectors of length 2",
    ):
        checked_vector_length([1.0], 2)


def test_a_store_holding_nothing_takes_any_length():
    vector = [1.0, 0.0, 0.0]
    assert checked_vector_length(vector, None) is vector


@pytest.mark.parametrize(
    "answer",
    [None, 1.0, "ab", _RaisingLength()],
    ids=["none", "number", "str", "raising"],
)
def test_what_is_not_a_vector_meets_a_typed_refusal(answer):
    with pytest.raises(ConfigurationError, match="is not vectors of one length"):
        checked_vector_length(answer, 2)
