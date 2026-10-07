"""The supported Python range is stated once and agrees everywhere it appears.

pyproject's requires-python, its classifiers and the lock's requires-python
line name the same interpreters: 3.11 through 3.14, with no upper cap on
requires-python (a cap makes an installer fall back to an older release
instead of failing clearly).
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]

SUPPORTED = ("3.11", "3.12", "3.13", "3.14")
REQUIRES_PYTHON = ">=3.11"


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_requires_python_is_the_floor_with_no_cap() -> None:
    stated = _pyproject()["project"]["requires-python"]
    assert stated == REQUIRES_PYTHON
    specifier = SpecifierSet(stated)
    assert all(f"{minor}.0" in specifier for minor in SUPPORTED)
    assert "3.10.12" not in specifier


def test_the_classifiers_name_each_supported_python() -> None:
    classifiers = _pyproject()["project"]["classifiers"]
    minors = sorted(
        match.group(1)
        for classifier in classifiers
        if (
            match := re.fullmatch(
                r"Programming Language :: Python :: (3\.\d+)", classifier
            )
        )
    )
    assert tuple(minors) == SUPPORTED
    assert "Programming Language :: Python :: 3 :: Only" in classifiers


def test_no_license_classifier_beside_the_license_expression() -> None:
    project = _pyproject()["project"]
    assert project["license"] == "MIT"
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]


def test_the_lock_records_the_same_requires_python() -> None:
    with (ROOT / "uv.lock").open("rb") as handle:
        locked = tomllib.load(handle)["requires-python"]
    assert SpecifierSet(locked) == SpecifierSet(REQUIRES_PYTHON)


def test_the_tool_targets_are_the_floor() -> None:
    tool = _pyproject()["tool"]
    assert tool["ruff"]["target-version"] == "py311"
    assert tool["pyright"]["pythonVersion"] == "3.11"
