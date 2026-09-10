"""Metadata filtering helpers for vector-store retrieval."""

from __future__ import annotations

from typing import Any, Mapping

from fairlib.core.json_utils import plain_data

MetadataFilter = Mapping[str, Any]


def metadata_matches(
    metadata: Mapping[str, Any] | None, filters: MetadataFilter | None = None
) -> bool:
    """Return True when document metadata satisfies all filter predicates.

    Supported predicate values:
    - scalar: exact equality
    - list/tuple/set/frozenset: metadata value must be a member
    - callable: called with the actual metadata value and must return truthy

    Equality and membership compare values as plain data, so an enum member
    on either side compares as its value: a filter written with a member
    matches metadata stored as the member or as its value (the form a
    persisted store holds), and the reverse.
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
            if _plain(actual) not in [_plain(item) for item in expected]:
                return False
        else:
            if _plain(actual) != _plain(expected):
                return False
    return True


def _plain(value: Any) -> Any:
    return plain_data(value, copy_leaves=False)


__all__ = ["MetadataFilter", "metadata_matches"]
