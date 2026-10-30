# <NOT_REVIEWED>
# tests/test_demo_imports.py
"""Demos import fairlib's public names from the package root.

A demo is what a new adopter copies first, so it imports only what an
adopter can import: names listed in fairlib.__all__, through from fairlib
import. A deep import from a fairlib submodule teaches a path that is not
part of the public contract, and a name the root does not export is one an
adopter cannot reach through it.
"""

import ast
from pathlib import Path
from typing import List

import fairlib

DEMOS_DIR = Path(__file__).resolve().parent.parent / "demos"


def _demo_files() -> List[Path]:
    """Every Python file under demos/, in a stable order."""
    return sorted(DEMOS_DIR.rglob("*.py"))


def _violations(path: Path, base: Path) -> List[str]:
    """Each fairlib import in one file that bypasses the public root.

    Each hit names the file relative to base and the line of the import.
    """
    public = set(fairlib.__all__)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    where = path.relative_to(base).as_posix()
    found = []
    nodes = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.stmt)),
        key=lambda node: node.lineno,
    )
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("fairlib."):
                    found.append(f"{where}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.startswith("fairlib."):
                names = ", ".join(alias.name for alias in node.names)
                found.append(
                    f"{where}:{node.lineno}: from {node.module} import {names}"
                )
            elif node.module == "fairlib":
                for alias in node.names:
                    if alias.name not in public:
                        found.append(
                            f"{where}:{node.lineno}: from fairlib import "
                            f"{alias.name} (not in fairlib.__all__)"
                        )
    return found


def test_demos_are_found():
    """The scan sees the demos folder, so an empty result is not vacuous."""
    assert len(_demo_files()) > 10


def test_demos_import_public_names_from_the_root():
    """No demo imports a fairlib submodule or a name the root does not export."""
    base = DEMOS_DIR.parent
    found = [hit for path in _demo_files() for hit in _violations(path, base)]
    assert not found, "Demos bypass the fairlib root:\n" + "\n".join(found)


def test_scan_flags_each_bypass_form(tmp_path):
    """A submodule import, a deep from-import and an unexported name are flagged."""
    demos = tmp_path / "demos"
    demos.mkdir()
    (demos / "sample.py").write_text(
        "import fairlib.core.events\n"
        "from fairlib.core.message import Message\n"
        "from fairlib import SimpleAgent, not_a_public_name\n"
        "def f():\n"
        "    from fairlib.modules.mcp.client.mcp_tool_registry import MCPToolRegistry\n",
        encoding="utf-8",
    )
    found = _violations(demos / "sample.py", tmp_path)
    assert found == [
        "demos/sample.py:1: import fairlib.core.events",
        "demos/sample.py:2: from fairlib.core.message import Message",
        "demos/sample.py:3: from fairlib import not_a_public_name "
        "(not in fairlib.__all__)",
        "demos/sample.py:5: from fairlib.modules.mcp.client.mcp_tool_registry "
        "import MCPToolRegistry",
    ]
