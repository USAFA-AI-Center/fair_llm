# <NOT_REVIEWED>
"""Metadata filtering helpers for vector-store retrieval."""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping, Optional, Tuple

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractVectorStore
from fairlib.core.limits import exact_isinstance, exception_text

MetadataFilter = Mapping[str, Any]

# The kind a value is compared within: a bool never equals a number, and an
# int and a float compare by value (Python compares them exactly).
_BOOL, _NUMBER, _TEXT = 0, 1, 2


def metadata_matches(
    metadata: Mapping[str, Any] | None, filters: MetadataFilter | None = None
) -> bool:
    """Return True when document metadata satisfies every filter key.

    The filter is read through AbstractVectorStore.checked_metadata_filter,
    so the vocabulary is the one every vector store shares: a scalar is
    equality, a list, tuple, set or frozenset is membership, a bool matches
    only a bool, an int and a float compare by value, and an enum member
    (in the filter or in the metadata) compares as its value. A metadata
    value of any other type matches nothing and is never compared, so its
    own methods never run.

    Raises:
        ConfigurationError: Naming the key, for a filter outside the
            vocabulary, or when the metadata mapping cannot be read.
    """
    checked = AbstractVectorStore.checked_metadata_filter(filters)
    if not checked:
        return True
    for key, expected in checked.items():
        actual = _typed(_read(metadata, key))
        if actual is None:
            return False
        if type(expected) is tuple:
            if actual not in {_typed(item) for item in expected}:
                return False
        elif actual != _typed(expected):
            return False
    return True


def _read(metadata: Mapping[str, Any] | None, key: str) -> Any:
    """The metadata value under key, None when there is none."""
    if metadata is None:
        return None
    try:
        return metadata.get(key)
    except Exception as exc:
        raise ConfigurationError(
            f"Document metadata could not be read for a filter: {exception_text(exc)}"
        ) from exc


def _typed(value: Any) -> Optional[Tuple[int, Any]]:
    """The value with its comparison kind, or None for a value no filter matches."""
    if exact_isinstance(value, Enum):
        try:
            value = object.__getattribute__(value, "_value_")
        except Exception:
            return None
    kind = type(value)
    if kind is bool:
        return (_BOOL, value)
    if kind is int or kind is float:
        return (_NUMBER, value)
    if kind is str:
        return (_TEXT, value)
    return None


__all__ = ["MetadataFilter", "metadata_matches"]
