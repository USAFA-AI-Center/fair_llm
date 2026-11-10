# <NOT_REVIEWED>
# fairlib/core/construction.py
"""Reaching a class or function that a settings row or an agent document names.

It is the adopter's code, so nothing raw crosses the boundary: its signature is read
and bound before it runs, and a failure of any step is typed. what names it, for the
refusal.
"""

from inspect import Signature, signature
from typing import Any, Callable, TypeVar

from fairlib.core.errors import ConfigurationError, FairlibError
from fairlib.core.limits import exact_isinstance, exception_text, exception_type_name

_Built = TypeVar("_Built")


def named_signature(target: Any, what: str) -> Signature:
    """Return target's signature, or refuse a target whose signature cannot be read.

    Raises:
        ConfigurationError: When reading it raises, naming what, the type and the text.
    """
    try:
        return signature(target)
    except Exception as exc:  # noqa: BLE001 - the target is the adopter's code
        raise ConfigurationError(
            f"Cannot construct {what}: its signature cannot be read: "
            f"{exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc


def checked_binding(
    accepted: Signature, what: str, rule: str, /, *args: Any, **kwargs: Any
) -> None:
    """Refuse arguments accepted cannot take, before anything is built.

    rule states what the target must take. The first three are positional-only, since
    kwargs are a settings row's and may use any name.

    Raises:
        ConfigurationError: When they do not bind, naming what and rule.
    """
    try:
        accepted.bind(*args, **kwargs)
    except TypeError as exc:
        raise ConfigurationError(
            f"Cannot construct {what}: {rule}: {exception_text(exc)}"
        ) from exc


def constructed(build: Callable[[], _Built], what: str) -> _Built:
    """Run an adopter's constructor, so nothing raw crosses the boundary.

    A FairlibError keeps its type and gains a note naming what, and an ImportError
    passes, since a missing extra must say what to install. Any other exception becomes
    a ConfigurationError naming what, the exception's type and its text. A cancellation
    or an interrupt is no Exception and passes.
    """
    try:
        return build()
    except Exception as exc:  # noqa: BLE001 - the constructor is the adopter's code
        if exact_isinstance(exc, FairlibError):
            exc.add_note(f"{what} raised this.")
            raise
        if exact_isinstance(exc, ImportError):
            raise
        raise ConfigurationError(
            f"{what} raised {exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
