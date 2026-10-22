# <NOT_REVIEWED>
"""The one walk behind the record ABCs' checked_read_members.

A record ABC declares its read members as annotated attributes. This module
reads that table from the ABC's own annotations and checks a value against
it, member by member, by real type, so a store that receives a record it did
not build reads only what the ABC promises.
"""

from __future__ import annotations

import functools
import types
import typing
from enum import Enum
from typing import Any, Callable, Union

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exact_isinstance, exception_text, type_name

_Check = Callable[[object, str], None]


def _refuse(where: str, value: object, expected: str) -> ConfigurationError:
    return ConfigurationError(
        f"{where} is {type_name(value)}; the member is declared as {expected}."
    )


def _exact(kind: type) -> _Check:
    def check(value: object, where: str) -> None:
        if type(value) is not kind:
            raise _refuse(where, value, f"exactly {kind.__name__}")

    return check


def _instance(kind: type) -> _Check:
    def check(value: object, where: str) -> None:
        if not exact_isinstance(value, kind):
            raise _refuse(where, value, f"a {kind.__name__}")

    return check


def _optional(inner: _Check) -> _Check:
    def check(value: object, where: str) -> None:
        if value is not None:
            inner(value, where)

    return check


def _tuple_of(element: _Check) -> _Check:
    def check(value: object, where: str) -> None:
        if type(value) is not tuple:
            raise _refuse(where, value, "a tuple")
        for index, item in enumerate(tuple.__iter__(value)):  # type: ignore[arg-type]
            element(item, f"{where}[{index}]")

    return check


def _record(abc_class: Any) -> _Check:
    def check(value: object, where: str) -> None:
        try:
            abc_class.checked_read_members(value)
        except ConfigurationError as exc:
            raise ConfigurationError(f"{where}: {exception_text(exc)}") from exc

    return check


def _check_for(annotation: Any) -> _Check:
    """Return the check one declared member type means."""
    if isinstance(annotation, typing.TypeVar):
        return _record(annotation.__bound__)
    origin = typing.get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        others = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(others) != 1:
            raise ConfigurationError(
                f"The read-member type {annotation!r} unions more than one "
                "non-None type; declare one type, or one type or None."
            )
        return _optional(_check_for(others[0]))
    if origin is tuple:
        return _tuple_of(_check_for(typing.get_args(annotation)[0]))
    if origin is dict:
        return _instance(dict)
    if annotation in (int, str):
        return _exact(annotation)
    if exact_isinstance(annotation, type) and issubclass(annotation, Enum):
        return _exact(annotation)
    if exact_isinstance(annotation, type) and hasattr(
        annotation, "checked_read_members"
    ):
        return _record(annotation)
    if exact_isinstance(annotation, type):
        return _instance(annotation)
    raise ConfigurationError(f"No read-member check for the type {annotation!r}.")


@functools.lru_cache(maxsize=None)
def _member_checks(abc_class: type) -> tuple[tuple[str, _Check], ...]:
    """The declared members of abc_class itself, in declaration order, with their checks."""
    hints = typing.get_type_hints(abc_class)
    own = abc_class.__dict__.get("__annotations__", {})
    return tuple((name, _check_for(hints[name])) for name in own)


def read_members(abc_class: type, value: object) -> dict[str, Any]:
    """Return the value of each declared member of abc_class, read once and checked.

    value must be an abc_class instance. A member that is missing, or whose
    value does not have its declared type, is refused with
    ConfigurationError naming the class and the member; a FairlibError the
    read raises propagates, and any other exception from the read becomes
    ConfigurationError carrying its text. A seam that builds its own record
    from a foreign one builds it from these values, so no member is read
    twice.
    """
    if not exact_isinstance(value, abc_class):
        raise ConfigurationError(f"A {type_name(value)} is not a {abc_class.__name__}.")
    owner = f"{type_name(value)} (a {abc_class.__name__})"
    members: dict[str, Any] = {}
    for name, check in _member_checks(abc_class):
        try:
            member = getattr(value, name)
        except FairlibError:
            raise
        except AttributeError:
            raise ConfigurationError(f"{owner} has no read member {name}.") from None
        except Exception as exc:
            raise ConfigurationError(
                f"{owner} member {name} could not be read: {exception_text(exc)}"
            ) from exc
        check(member, f"{owner} member {name}")
        members[name] = member
    return members


def checked_members(abc_class: type, value: object) -> Any:
    """Return value once read_members accepts it."""
    read_members(abc_class, value)
    return value
