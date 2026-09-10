"""Metadata filtering helpers for vector-store retrieval."""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from fairlib.core.errors import ConfigurationError
from fairlib.core.json_utils import plain_data
from fairlib.core.limits import exact_isinstance, exception_text

MetadataFilter = Mapping[str, Any]


def metadata_matches(
    metadata: Mapping[str, Any] | None, filters: MetadataFilter | None = None
) -> bool:
    """Return True when document metadata satisfies all filter predicates.

    Supported predicate values:
    - scalar: exact equality
    - list/tuple/set/frozenset: metadata value must be a member
    - callable: called with the actual metadata value and must return truthy

    Equality and membership see an enum member as its value, at any depth
    inside a dict, a read-only mapping proxy, a list or a tuple, so a filter written with a member matches
    metadata stored as the member or as its value (the form a persisted
    store holds), and the reverse. Every other value, a dataclass included,
    compares with its own equality.
    """

    if not filters:
        return True
    metadata = metadata or {}
    for key, expected in filters.items():
        actual = metadata.get(key)
        if callable(expected):
            if not expected(actual):
                return False
        elif isinstance(expected, (set, frozenset, list, tuple)):
            if not _is_member(actual, expected):
                return False
        else:
            if _plain(actual) != _plain(expected):
                return False
    return True


# Only an enum member, or a container that may hold one, is converted; any
# other value keeps its own equality and skips the walk.
_CONVERTED = (Enum, dict, MappingProxyType, list, tuple)
_SCALARS = frozenset({str, int, float, bool, type(None)})


def _plain(value: Any) -> Any:
    if type(value) in _SCALARS or not exact_isinstance(value, _CONVERTED):
        return value
    return plain_data(value, copy_leaves=False, expand_dataclasses=False)


def _is_member(actual: Any, expected: Any) -> bool:
    """Whether actual is in the membership filter expected, an enum member seen as its value.

    The plain membership test runs first, as it always has; only a miss
    reads the filter's items, and a filter whose own methods fail while it
    is read is refused with ConfigurationError rather than raising raw.
    """
    try:
        if actual in expected:
            return True
        candidates = [_plain(item) for item in expected]
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"A membership filter could not be read: {exception_text(exc)}"
        ) from exc
    return _plain(actual) in candidates


__all__ = ["MetadataFilter", "metadata_matches"]
