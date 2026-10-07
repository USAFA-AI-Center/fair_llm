"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

from typing import NoReturn, Optional


class MissingExtraError(ImportError):
    """The deliberate missing-optional-dependency signal.

    Raised only by missing_extra_error, so callers that skip files or
    degrade features on a missing extra can catch this subclass without
    also swallowing unrelated ImportErrors from inside third-party
    libraries. The read-only extra names the fair-llm extra that installs
    the missing package (None when the package is part of the base
    install), and package names the missing distribution (None when the
    guard names none), so a caller routes on the fields, never on the
    message text.
    """

    def __init__(
        self,
        message: str,
        *,
        extra: Optional[str] = None,
        package: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self._extra = extra
        self._package = package

    @property
    def extra(self) -> Optional[str]:
        """The fair-llm extra that installs the missing package, or None."""
        return self._extra

    @property
    def package(self) -> Optional[str]:
        """The missing distribution, or None when the guard names none."""
        return self._package


def missing_extra_error(
    *,
    purpose: str,
    package: str | None = None,
    install: str | None = None,
    extra: str | None = None,
) -> NoReturn:
    """Raise MissingExtraError naming the pip extra (and optional package) to install."""
    detail = f" ({package} is not installed)" if package else ""
    install_cmd = install or (
        f"pip install 'fair-llm[{extra}]'" if extra else "pip install fair-llm"
    )
    if extra:
        requirement = f"the '{extra}' optional dependency"
    else:
        requirement = "an additional package"
    raise MissingExtraError(
        f"{purpose} requires {requirement}{detail}. Install with: {install_cmd}",
        extra=extra,
        package=package,
    )
