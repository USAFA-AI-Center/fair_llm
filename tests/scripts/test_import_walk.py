# <NOT_REVIEWED>
"""The import walk: every module imports or names an extra the environment lacks."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from typing import Iterator

import pytest

from scripts.import_walk import installed_extras, main, module_names, walk

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A throwaway package on sys.path; its modules are dropped afterwards."""
    name = f"walked_{uuid.uuid4().hex}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield root
    for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[module]


def _write(root: Path, relative: str, body: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


_REFUSES = """
    from fairlib.core.optional_deps import missing_extra_error
    missing_extra_error(purpose="This module", extra={extra!r}, package="pkg")
"""


def test_the_names_cover_nested_packages_and_skip_main(package: Path) -> None:
    _write(package, "a.py", "")
    _write(package, "sub/__init__.py", "")
    _write(package, "sub/b.py", "")
    _write(package, "__main__.py", "raise SystemExit(3)")
    name = package.name
    assert module_names(name) == [name, f"{name}.a", f"{name}.sub", f"{name}.sub.b"]


def test_a_module_refusing_an_absent_extra_is_reported_not_failed(
    package: Path,
) -> None:
    _write(package, "ok.py", "")
    _write(package, "needs.py", _REFUSES.format(extra="rag"))
    failures, refused = walk(package.name, installed=frozenset({"openai"}))
    assert failures == []
    assert refused == {"rag": [f"{package.name}.needs"]}


def test_a_module_refusing_an_installed_extra_fails(package: Path) -> None:
    _write(package, "needs.py", _REFUSES.format(extra="rag"))
    failures, _ = walk(package.name, installed=frozenset({"rag"}))
    assert len(failures) == 1
    assert f"{package.name}.needs" in failures[0]
    assert "'rag'" in failures[0]


def test_a_refusal_naming_no_extra_fails(package: Path) -> None:
    _write(package, "needs.py", _REFUSES.format(extra=None))
    failures, _ = walk(package.name, installed=frozenset())
    assert len(failures) == 1
    assert "base" in failures[0]


def test_an_unguarded_import_fails(package: Path) -> None:
    _write(package, "raw.py", "import a_distribution_that_is_never_installed_x\n")
    failures, _ = walk(package.name, installed=frozenset())
    assert len(failures) == 1
    assert "ModuleNotFoundError" in failures[0]


def test_an_extra_counts_as_installed_only_when_its_closure_is() -> None:
    extras = {
        "one": ["pytest>=1"],
        "two": ["a-distribution-that-is-never-installed-x>=1"],
        "both": ["fair-llm[one]", "fair-llm[two]"],
        "alias": ["fair-llm[one]"],
        "marked": ["a-distribution-that-is-never-installed-x; python_version < '3'"],
    }
    assert installed_extras(extras) == frozenset({"one", "alias", "marked"})


def test_a_required_extra_that_is_not_installed_fails_the_walk(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--require", "a-name-no-extra-has"]) == 1
    assert "a-name-no-extra-has" in capsys.readouterr().out


def test_fairlib_walks_clean_where_every_extra_is_installed() -> None:
    """Every fairlib module imports in an environment with every extra."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "import_walk.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


def test_the_command_line_runs_with_docstrings_stripped() -> None:
    """Under python -OO the module has no docstring; the help still prints."""
    done = subprocess.run(
        [sys.executable, "-OO", str(ROOT / "scripts" / "import_walk.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Import every fairlib module" in done.stdout
