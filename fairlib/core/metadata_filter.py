# <NOT_REVIEWED>
# fairlib/core/metadata_filter.py
"""The one reading of document metadata and of a vector store's filter.

checked_metadata_filter, checked_document_metadata and metadata_matches are what
every AbstractVectorStore reads them through, so stores agree.

A filter maps a str key to a value, and a document matches when every key
matches. A value is a scalar (the document's metadata value equals it) or a
list, tuple, set or frozenset of scalars (it equals one of them; an empty one
matches nothing, and one membership may mix value types). A scalar is a str, a
bool, an enum member (compared as its value), or an int or finite float from
-2**63 up to, but not reaching, 2**63 as a float, so the 512 largest ints below
2**63, whose nearest float is 2**63, are refused. A bool matches only a bool; an
int and a float compare by value (1 matches 1.0, 1.5 matches neither 1 nor 2,
and 2**53 + 1 does not match the float 2.0**53). Python merges equal set members
before a store sees them (1 and True are one member), so a set or frozenset
holding a bool beside an int or a float is refused; write it as a list. A key
that is not a str, starts with $ or holds a lone surrogate, and a value of any
other kind (None, a mapping, a callable, NaN, a number outside the range, a str
holding a lone surrogate) is refused with ConfigurationError naming the key.

A document's metadata maps a str key to a scalar under the same rules, and a
membership is not a metadata value.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from enum import Enum
from typing import Any, Iterable, Optional, Tuple, Union, cast

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.text_hygiene import LONE_SURROGATE

FilterScalar = Union[str, int, float, bool]
FilterValue = Union[FilterScalar, "tuple[FilterScalar, ...]"]

# Stores compare numbers as 64-bit integers or doubles; a number outside
# this band saturates on one of them, so it is refused on every store.
_INT64_MIN = -(2**63)
_FLOAT_TOP = float(2**63)
_MEMBERSHIP = (list, tuple, set, frozenset)


_FILTER = "metadata_filter"
_METADATA = "Document metadata"
_SCALARS = "a str, int, float, bool or enum member"
_WANTED = {
    _FILTER: f"a filter value is {_SCALARS}, or a list, tuple, set or frozenset of them",
    _METADATA: f"a metadata value is {_SCALARS}",
}
_HINT = {_FILTER: " (filter the returned documents instead)", _METADATA: ""}

# The kind a value is compared within: a bool never equals a number, and an
# int and a float compare by value (Python compares them exactly).
_BOOL, _NUMBER, _TEXT = 0, 1, 2


def _label(key: str) -> str:
    return json.dumps(key[:MAX_QUOTED_KEY_CHARS])


def _refused(key: str, reason: str, what: str = _FILTER) -> ConfigurationError:
    return ConfigurationError(f"{what} key {_label(key)}: {reason}{_HINT[what]}.")


def _enum_value(key: str, member: Enum, what: str) -> object:
    """The value an enum member stores, read without the member's own methods."""
    try:
        return object.__getattribute__(member, "_value_")
    except Exception as exc:
        raise _refused(
            key,
            f"an enum member whose value cannot be read ({exception_text(exc)})",
            what,
        ) from exc


def _scalar(key: str, value: object, what: str = _FILTER) -> FilterScalar:
    """A scalar by its real type, or a refusal naming the key."""
    if exact_isinstance(value, Enum):
        value = _enum_value(key, value, what)
        if exact_isinstance(value, Enum):
            raise _refused(
                key, "an enum member whose value is another enum member", what
            )
    # type() first, so isinstance (which narrows the type) never reads a
    # __class__ the value defines itself.
    if type(value) is bool and isinstance(value, bool):
        return value
    if type(value) is int and isinstance(value, int):
        if not _INT64_MIN <= value < 2**63 or float(value) >= _FLOAT_TOP:
            raise _refused(
                key,
                "an int outside -2**63 up to the ints whose nearest float is below 2**63",
                what,
            )
        return value
    if type(value) is float and isinstance(value, float):
        if not math.isfinite(value):
            raise _refused(key, "NaN or an infinity", what)
        if not _INT64_MIN <= value < _FLOAT_TOP:
            raise _refused(
                key, "a float outside -2**63 up to, not reaching, 2**63", what
            )
        return value
    if type(value) is str and isinstance(value, str):
        if LONE_SURROGATE.search(value):
            raise _refused(key, "a str holding a lone surrogate", what)
        return value
    raise _refused(key, f"a value of type {type_name(value)}; {_WANTED[what]}", what)


def _value(key: str, value: object) -> FilterValue:
    if type(value) not in _MEMBERSHIP:
        return _scalar(key, value)
    items = tuple(_scalar(key, item) for item in cast(Iterable[object], value))
    if type(value) in (set, frozenset):
        kinds = {type(item) for item in items}
        if bool in kinds and kinds & {int, float}:
            raise _refused(
                key,
                "a set holding a bool beside a number, which Python may merge "
                "(1 == True); write it as a list",
            )
    return items


def _key(key: object, what: str = _FILTER) -> str:
    if not (type(key) is str and isinstance(key, str)):
        raise ConfigurationError(
            f"{what} keys are str; a key of type {type_name(key)} is refused."
        )
    if LONE_SURROGATE.search(key):
        raise _refused(key, "a key holding a lone surrogate", what)
    if key.startswith("$"):
        raise _refused(key, "a key starting with $, an operator no store shares", what)
    return key


def _items(mapping: object, what: str) -> list[tuple[object, object]]:
    """The mapping's items, or a refusal when it is no mapping or cannot be read."""
    if not exact_isinstance(mapping, Mapping):
        raise ConfigurationError(
            f"{what} must be a mapping of str keys, not {type_name(mapping)}."
        )
    try:
        return list(mapping.items())
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"{what} could not be read: {exception_text(exc)}"
        ) from exc


def checked_metadata_filter(
    metadata_filter: object, *, required: bool = False
) -> dict[str, FilterValue]:
    """Return metadata_filter as plain values, or refuse it.

    A store calls this before it searches. None and an empty mapping return
    an empty dict (no filter), or raise when required is True, as a delete
    reads them. A membership comes back as a tuple of scalars and an enum
    member as its value, so a store translates only str, int, float and bool.

    Raises:
        ConfigurationError: Naming the key, for anything outside the
            vocabulary this module states, or for no filter when required.
    """
    checked: dict[str, FilterValue] = {}
    if metadata_filter is not None:
        for key, value in _items(metadata_filter, _FILTER):
            name = _key(key)
            checked[name] = _value(name, value)
    if required and not checked:
        raise ConfigurationError(
            "metadata_filter must name what it matches here; None and an empty "
            "mapping are refused, so no call removes everything by leaving it out."
        )
    return checked


def checked_document_metadata(metadata: object) -> dict[str, FilterScalar]:
    """Return a document's metadata as plain scalars, or refuse it.

    A store calls this where a document enters it, before it stores anything.
    None returns an empty dict, and an enum member comes back as its value.

    Raises:
        ConfigurationError: Naming the key, for a key or a value outside the
            rules this module states.
    """
    checked: dict[str, FilterScalar] = {}
    if metadata is not None:
        for key, value in _items(metadata, _METADATA):
            name = _key(key, _METADATA)
            checked[name] = _scalar(name, value, _METADATA)
    return checked


def metadata_matches(
    metadata: Optional[Mapping[str, Any]], filters: object = None
) -> bool:
    """Return True when document metadata satisfies every filter key.

    The filter is read through checked_metadata_filter. A metadata value of
    any kind but a scalar matches nothing and is never compared, so its own
    methods never run.

    Raises:
        ConfigurationError: Naming the key, for a filter outside the
            vocabulary, or when the metadata mapping cannot be read.
    """
    checked = checked_metadata_filter(filters)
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


def _read(metadata: Optional[Mapping[str, Any]], key: str) -> Any:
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
