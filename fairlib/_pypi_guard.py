"""Warn when the unrelated PyPI ``fairlib`` distribution is installed."""

from __future__ import annotations

import warnings

try:
    from importlib import metadata as _importlib_metadata
except ImportError:  # pragma: no cover
    import importlib_metadata as _importlib_metadata  # type: ignore[no-redef]

_EXPECTED_FAIR_LLM_VERSION = "0.6.0"


def warn_if_wrong_fairlib_distribution(
    expected_version: str = _EXPECTED_FAIR_LLM_VERSION,
) -> None:
    try:
        wrong = _importlib_metadata.distribution("fairlib")
    except _importlib_metadata.PackageNotFoundError:
        return
    warnings.warn(
        "PyPI package 'fairlib' "
        f"({wrong.version}) is not FAIR-LLM. Install 'fair-llm=="
        f"{expected_version}' instead and import as fairlib.",
        UserWarning,
        stacklevel=2,
    )
