# <NOT_REVIEWED>
# tests/test_public_api_docs_audit.py
"""README and docs import what they teach from the fairlib top level.

Every python code block in README.md and the markdown under docs/ (the
changelog excepted, since it records history) is parsed, and its fairlib
imports are held to the exported surface: a name imported from fairlib must
be in __all__, and a name that is in __all__ must not be imported from a
deep module path. The tests read the source tree, so they skip where it is
absent, such as an installed wheel.
"""

import ast
import re
from pathlib import Path

import pytest

import fairlib

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FENCE = "`" * 3
_PYTHON_BLOCK = re.compile(
    "^" + _FENCE + r"(?:python|py)[ \t]*\n(.*?)^" + _FENCE,
    re.MULTILINE | re.DOTALL,
)


def _doc_files() -> list[Path]:
    readme = _REPO_ROOT / "README.md"
    if not readme.is_file():
        pytest.skip("README.md is not present in this install")
    docs = sorted(
        path
        for path in (_REPO_ROOT / "docs").rglob("*.md")
        if path.name != "CHANGELOG.md"
    )
    return [readme, *docs]


def _fairlib_imports() -> list[tuple[str, str, str]]:
    """Return (location, module, name) for every fairlib import in a python block."""
    found: list[tuple[str, str, str]] = []
    for path in _doc_files():
        text = path.read_text(encoding="utf-8")
        for match in _PYTHON_BLOCK.finditer(text):
            first_line = text.count("\n", 0, match.start(1)) + 1
            relative = path.relative_to(_REPO_ROOT).as_posix()
            try:
                tree = ast.parse(match.group(1))
            except SyntaxError as exc:
                pytest.fail(
                    f"{relative}:{first_line} python block does not parse: {exc}"
                )
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.module != "fairlib" and not node.module.startswith("fairlib."):
                    continue
                location = f"{relative}:{first_line + node.lineno - 1}"
                found.extend(
                    (location, node.module, alias.name) for alias in node.names
                )
    if not found:
        pytest.fail(
            "No fairlib import found in any python block of README.md or docs/, "
            "so the audit would check nothing."
        )
    return found


def test_readme_and_docs_import_only_exported_names_from_fairlib() -> None:
    exported = set(fairlib.__all__)
    misses = [
        f"{location} imports {name}"
        for location, module, name in _fairlib_imports()
        if module == "fairlib" and name not in exported
    ]
    assert not misses, "Not exported from fairlib: " + "; ".join(misses)


def test_readme_and_docs_import_exported_names_from_the_top_level() -> None:
    exported = set(fairlib.__all__)
    deep = [
        f"{location} imports {name} from {module}"
        for location, module, name in _fairlib_imports()
        if module != "fairlib" and name in exported
    ]
    assert not deep, "Import these from fairlib instead: " + "; ".join(deep)
