# <NOT_REVIEWED>
# tests/test_packaging_typed.py
"""Packaging declares what the typed public API needs to ship and to be checked."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_package_ships_a_py_typed_marker() -> None:
    assert (ROOT / "fairlib" / "py.typed").is_file()


def test_package_data_declares_the_py_typed_marker() -> None:
    package_data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "py.typed" in package_data["fairlib"]


def test_the_mcp_extra_is_declared_and_included_in_all() -> None:
    extras = _pyproject()["project"]["optional-dependencies"]
    assert any(entry.startswith("mcp>=") for entry in extras["mcp"])
    (all_entry,) = extras["all"]
    included = all_entry.split("[", 1)[1].rstrip("]").split(",")
    assert "mcp" in included
