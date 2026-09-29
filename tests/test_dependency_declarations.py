"""The declared dependency set matches what fairlib imports.

Two rules, read from pyproject.toml without installing anything: packages
fairlib never imports are not declared as runtime dependencies, and every
third-party module fairlib imports resolves to a declared distribution
(runtime or an optional extra). Transitive exact pins are not required to be
imported; ranges and transitive pins are a separate concern.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path
from typing import Dict, Iterator, Set

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Import names that differ from their distribution name.
IMPORT_TO_DISTRIBUTION: Dict[str, str] = {
    "PIL": "pillow",
    "docx": "python-docx",
    "faiss": "faiss-cpu",
    "google": "google-genai",
    "pptx": "python-pptx",
    "yaml": "pyyaml",
}

# Distributions fairlib does not import; they are not runtime dependencies.
UNDECLARED_RUNTIME = (
    "beautifulsoup4",
    "bs4",
    "matplotlib",
    "pypdf",
    "pypdf2",
    "python-dotenv",
    "typer",
)


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    assert match is not None, requirement
    return _normalize(match.group(1))


def _project() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]


def _runtime_names() -> Set[str]:
    return {_requirement_name(r) for r in _project()["dependencies"]}


def _declared_names() -> Set[str]:
    names = set(_runtime_names())
    for requirements in _project()["optional-dependencies"].values():
        for requirement in requirements:
            name = _requirement_name(requirement)
            if name != "fair-llm":
                names.add(name)
    return names


def _third_party_imports() -> Iterator[tuple[str, Path]]:
    stdlib = set(sys.stdlib_module_names)
    for path in sorted((ROOT / "fairlib").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in stdlib or top == "fairlib":
                    continue
                yield top, path


@pytest.mark.parametrize("name", UNDECLARED_RUNTIME)
def test_unused_distribution_is_not_a_runtime_dependency(name: str) -> None:
    assert _normalize(name) not in _runtime_names()


def test_matplotlib_is_a_test_dependency() -> None:
    test_extra = {
        _requirement_name(r) for r in _project()["optional-dependencies"]["test"]
    }
    assert "matplotlib" in test_extra


def test_every_fairlib_import_resolves_to_a_declared_distribution() -> None:
    declared = _declared_names()
    missing = sorted(
        {
            f"{top} ({path.relative_to(ROOT)})"
            for top, path in _third_party_imports()
            if _normalize(IMPORT_TO_DISTRIBUTION.get(top, top)) not in declared
        }
    )
    assert missing == []


def test_the_import_walk_sees_third_party_modules() -> None:
    tops = {top for top, _ in _third_party_imports()}
    assert {"pydantic", "yaml", "numpy"} <= tops
