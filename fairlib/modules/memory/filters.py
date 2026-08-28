"""Metadata filtering helpers for vector-store retrieval."""

from __future__ import annotations

from typing import Any, Mapping

MetadataFilter = Mapping[str, Any]


def metadata_matches(
    metadata: Mapping[str, Any] | None, filters: MetadataFilter | None = None
) -> bool:
    """Return True when document metadata satisfies all filter predicates.

    Supported predicate values:
    - scalar: exact equality
    - list/tuple/set/frozenset: metadata value must be a member
    - callable: called with the actual metadata value and must return truthy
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
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


__all__ = ["MetadataFilter", "metadata_matches"]
