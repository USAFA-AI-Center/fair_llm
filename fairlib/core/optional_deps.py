"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

from typing import NoReturn


class MissingExtraError(ImportError):
    """The deliberate missing-optional-dependency signal.

    Raised only by missing_extra_error, so callers that skip files or
    degrade features on a missing extra can catch this subclass without
    also swallowing unrelated ImportErrors from inside third-party
    libraries.
    """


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
        f"{purpose} requires {requirement}{detail}. Install with: {install_cmd}"
    )
