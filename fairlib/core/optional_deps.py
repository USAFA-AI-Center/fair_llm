"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

from typing import NoReturn


def missing_extra_error(
    *,
    purpose: str,
    package: str | None = None,
    install: str | None = None,
    extra: str | None = None,
) -> NoReturn:
    """Raise ImportError naming the pip extra (and optional package) to install."""
    detail = f" ({package} is not installed)" if package else ""
    install_cmd = install or (f"pip install 'fair-llm[{extra}]'" if extra else "pip install fair-llm")
    if extra:
        requirement = f"the '{extra}' optional dependency"
    else:
        requirement = "an additional package"
    raise ImportError(
        f"{purpose} requires {requirement}{detail}. "
        f"Install with: {install_cmd}"
    ) from None
