"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

from typing import NoReturn


def missing_extra_error(
    *, extra: str, purpose: str, package: str | None = None, install: str | None = None
) -> NoReturn:
    """Raise ImportError naming the pip extra (and optional package) to install."""
    detail = f" ({package} is not installed)" if package else ""
    install_cmd = install or f"pip install 'fair-llm[{extra}]'"
    raise ImportError(
        f"{purpose} requires the '{extra}' optional dependency{detail}. "
        f"Install with: {install_cmd}"
    )
