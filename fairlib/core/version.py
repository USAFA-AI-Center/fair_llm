# fairlib/core/version.py
"""Package version without importing the fairlib package root."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

try:
    __version__ = _distribution_version("fair-llm")
    """The installed version of the fair-llm distribution.

    It is 0.0.0 when the distribution is not installed.
    """
except PackageNotFoundError:
    __version__ = "0.0.0"
