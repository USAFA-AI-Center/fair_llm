# <NOT_REVIEWED>
"""The one check of a vector store's metadata filter: checked_metadata_filter.

A metadata filter maps a str key to a scalar (equality) or to a list, tuple,
set or frozenset of scalars (membership). This module checks a filter
against that vocabulary by real type and returns it as plain values, so
every store reads the same filter the same way. The rules are stated on
AbstractVectorStore.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from enum import Enum
from typing import Iterable, Union, cast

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


def _label(key: str) -> str:
    return json.dumps(key[:MAX_QUOTED_KEY_CHARS])


def _refused(key: str, reason: str) -> ConfigurationError:
    return ConfigurationError(
        f"metadata_filter key {_label(key)}: {reason} (filter the returned "
        "documents instead)."
    )


def _enum_value(key: str, member: Enum) -> object:
    """The value an enum member stores, read without the member's own methods."""
    try:
        return object.__getattribute__(member, "_value_")
    except Exception as exc:
        raise _refused(
            key, f"an enum member whose value cannot be read ({exception_text(exc)})"
        ) from exc


def _scalar(key: str, value: object) -> FilterScalar:
    """A filter scalar by its real type, or a refusal naming the key."""
    if exact_isinstance(value, Enum):
        value = _enum_value(key, value)
        if exact_isinstance(value, Enum):
            raise _refused(key, "an enum member whose value is another enum member")
    # type() first, so isinstance (which narrows the type) never reads a
    # __class__ the value defines itself.
    if type(value) is bool and isinstance(value, bool):
        return value
    if type(value) is int and isinstance(value, int):
        if not _INT64_MIN <= value < 2**63 or float(value) >= _FLOAT_TOP:
            raise _refused(
                key,
                "an int outside -2**63 up to the ints whose nearest float is below 2**63",
            )
        return value
    if type(value) is float and isinstance(value, float):
        if not math.isfinite(value):
            raise _refused(key, "NaN or an infinity")
        if not _INT64_MIN <= value < _FLOAT_TOP:
            raise _refused(key, "a float outside -2**63 up to, not reaching, 2**63")
        return value
    if type(value) is str and isinstance(value, str):
        if LONE_SURROGATE.search(value):
            raise _refused(key, "a str holding a lone surrogate")
        return value
    raise _refused(
        key,
        f"a value of type {type_name(value)}; a filter value is a str, int, float, "
        "bool or enum member, or a list, tuple, set or frozenset of them",
    )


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


def _key(key: object) -> str:
    if not (type(key) is str and isinstance(key, str)):
        raise ConfigurationError(
            f"metadata_filter keys are str; a key of type {type_name(key)} is refused."
        )
    if LONE_SURROGATE.search(key):
        raise _refused(key, "a key holding a lone surrogate")
    if key.startswith("$"):
        raise _refused(key, "a key starting with $, an operator no store shares")
    return key


def checked_metadata_filter(metadata_filter: object) -> dict[str, FilterValue]:
    """Return metadata_filter as plain values, or refuse it.

    A store calls this before it searches. None and an empty mapping return
    an empty dict (no filter). A membership comes back as a tuple of scalars
    and an enum member as its value, so a store translates only str, int,
    float and bool.

    Raises:
        ConfigurationError: Naming the key, for anything outside the
            vocabulary AbstractVectorStore states.
    """
    if metadata_filter is None:
        return {}
    if not exact_isinstance(metadata_filter, Mapping):
        raise ConfigurationError(
            "metadata_filter must be a mapping of str keys, not "
            f"{type_name(metadata_filter)}."
        )
    try:
        items = list(metadata_filter.items())
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"metadata_filter could not be read: {exception_text(exc)}"
        ) from exc
    checked: dict[str, FilterValue] = {}
    for key, value in items:
        name = _key(key)
        checked[name] = _value(name, value)
    return checked
