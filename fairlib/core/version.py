# <NOT_REVIEWED>
# fairlib/core/version.py
"""Package version without importing the fairlib package root."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

try:
    __version__ = _distribution_version("fair-llm")
except PackageNotFoundError:
    __version__ = "0.0.0"
