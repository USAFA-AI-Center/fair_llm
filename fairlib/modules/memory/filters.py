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
    inside a dict, a read-only mapping proxy, a list or a tuple, so a filter
    written with a member matches metadata stored as the member or as its
    value (the form a persisted store holds), and the reverse. Every other
    value, a dataclass included, compares with its own equality. A metadata
    value or filter whose own methods fail while they are compared is
    refused with ConfigurationError; a callable predicate's own failure
    propagates unchanged.
    """

    if not filters:
        return True
    metadata = metadata or {}
    for key, expected in filters.items():
        actual = metadata.get(key)
        if callable(expected):
            if not expected(actual):
                return False
        elif not _compare(actual, expected):
            return False
    return True


# Only an enum member, or a container that may hold one, is converted; any
# other value keeps its own equality and skips the walk.
_CONVERTED = (Enum, dict, MappingProxyType, list, tuple)
_SCALARS = frozenset({str, int, float, bool, type(None)})


def _converts(value: Any) -> bool:
    return type(value) not in _SCALARS and exact_isinstance(value, _CONVERTED)


def _plain(value: Any) -> Any:
    if not _converts(value):
        return value
    return plain_data(value, copy_leaves=False, expand_dataclasses=False)


def _compare(actual: Any, expected: Any) -> bool:
    """Whether actual satisfies the equality or membership filter expected.

    Every comparison and every read of the filter runs on the typed channel:
    a failure raised by the value's or the filter's own methods is refused
    with ConfigurationError rather than raising raw.
    """
    try:
        if isinstance(expected, (set, frozenset, list, tuple)):
            return _is_member(actual, expected)
        return not _plain(actual) != _plain(expected)
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(
            f"A metadata filter could not be compared: {exception_text(exc)}"
        ) from exc


def _is_member(actual: Any, expected: Any) -> bool:
    """Whether actual is in expected, an enum member seen as its value.

    The plain membership test runs first; a miss compares the converted
    value again only against the items the conversion can change, or every
    item when actual itself converts.
    """
    if actual in expected:
        return True
    if _converts(actual):
        items = list(expected)
    elif set(map(type, expected)) <= _SCALARS:
        return False
    else:
        items = [item for item in expected if _converts(item)]
    if not items:
        return False
    return _plain(actual) in [_plain(item) for item in items]


__all__ = ["MetadataFilter", "metadata_matches"]
