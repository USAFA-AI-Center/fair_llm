"""Helpers for optional install extras with actionable ImportError messages."""

from __future__ import annotations

import importlib
from typing import NoReturn


def require_module(module_name: str, *, extra: str, purpose: str) -> None:
    """Import module_name or raise ImportError naming the pip extra to install."""
    try:
        importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"{purpose} requires the '{extra}' optional dependency. "
            f"Install with: pip install 'fair-llm[{extra}]'"
        ) from exc


def missing_extra_error(*, extra: str, purpose: str) -> NoReturn:
    raise ImportError(
        f"{purpose} requires the '{extra}' optional dependency. "
        f"Install with: pip install 'fair-llm[{extra}]'"
    )
