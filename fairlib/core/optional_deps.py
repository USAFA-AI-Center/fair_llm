# <NOT_REVIEWED>
# fairlib/core/optional_deps.py
"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

from typing import NoReturn


class MissingExtraError(ImportError):
    """The deliberate missing-optional-dependency signal.

    Raised only by missing_extra_error, so callers that skip files or
    degrade features on a missing extra can catch this subclass without
    also swallowing unrelated ImportErrors from inside third-party
    libraries. The read-only extra names the fair-llm extra that installs
    the missing package, and package names the missing distribution, so a
    caller routes on the fields, never on the message text.
    """

    def __init__(self, message: str, *, extra: str, package: str) -> None:
        super().__init__(message)
        self._extra = extra
        self._package = package

    @property
    def extra(self) -> str:
        """The fair-llm extra that installs the missing package."""
        return self._extra

    @property
    def package(self) -> str:
        """The missing distribution."""
        return self._package


def missing_extra_error(*, purpose: str, package: str, extra: str) -> NoReturn:
    """Raise MissingExtraError naming the missing package and the pip extra to install."""
    raise MissingExtraError(
        f"{purpose} requires the '{extra}' optional dependency"
        f" ({package} is not installed)."
        f" Install with: pip install 'fair-llm[{extra}]'",
        extra=extra,
        package=package,
    )
