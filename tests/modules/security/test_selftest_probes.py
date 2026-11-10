# <NOT_REVIEWED>
# tests/modules/security/test_selftest_probes.py
"""The selftest's probe programs are plain stdlib files, started by path.

Each probe is read here only as source (an AST check) or started by a
launcher whose process call is replaced, so no probe runs in this process:
the escape probe calls unshare, setsid and setrlimit on whatever process
runs it. The probes' measurements themselves are proved through bounded and
isolated children by the sandbox worker, bounded runner and isolation escape
suites.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from fairlib.modules.security import sandbox_selftest

PROBES = ("sleeper", "descriptors", "escapes")

PROBE_DIR = Path(sandbox_selftest.__file__).resolve().parent / "selftest_probes"


def _tree(name: str) -> ast.Module:
    path = Path(sandbox_selftest._probe_path(name))
    return ast.parse(path.read_text(), str(path))


@pytest.mark.parametrize("name", PROBES)
def test_each_probe_file_is_where_its_launcher_looks(name: str) -> None:
    path = Path(sandbox_selftest._probe_path(name))
    assert path.is_absolute()
    assert path.resolve() == PROBE_DIR / f"{name}.py"
    assert path.is_file()


def test_the_probe_folder_holds_the_three_probes_and_nothing_else() -> None:
    assert sorted(
        path.name for path in PROBE_DIR.iterdir() if path.suffix == ".py"
    ) == [
        "descriptors.py",
        "escapes.py",
        "sleeper.py",
    ]
    assert not (PROBE_DIR / "__init__.py").exists()


@pytest.mark.parametrize("name", PROBES)
def test_each_probe_imports_only_the_standard_library(name: str) -> None:
    roots: list[str] = []
    for node in ast.walk(_tree(name)):
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a probe has no package to import from"
            assert node.module is not None
            roots.append(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "__import__"
    assert roots
    assert [root for root in roots if root not in sys.stdlib_module_names] == []


@pytest.mark.parametrize("name", PROBES)
def test_each_probe_runs_main_under_the_main_guard(name: str) -> None:
    body = _tree(name).body
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "main" for node in body
    )
    guard = body[-1]
    assert isinstance(guard, ast.If)
    assert ast.unparse(guard.test) == "__name__ == '__main__'"
    assert [ast.unparse(node) for node in guard.body] == ["main()"]
    top_level_calls = [
        node
        for node in body[:-1]
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    ]
    assert top_level_calls == []


def _argv_head(argv: list[str]) -> list[str]:
    return argv[:3]


def test_the_sleeper_launcher_starts_the_sleeper_by_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[list[str]] = []

    class _Started:
        pid = 4321

    def fake_popen(argv: list[str], **kwargs: Any) -> _Started:
        started.append(list(argv))
        os.write(int(argv[-1]), b"1")
        return _Started()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert sandbox_selftest._start_grandchild(1.5, True, False, False) == 4321
    (argv,) = started
    assert _argv_head(argv) == [
        sys.executable,
        "-I",
        sandbox_selftest._probe_path("sleeper"),
    ]
    assert argv[3:5] == ["1.5", "1"]


def test_the_descriptor_launcher_starts_the_scan_by_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        started.append(list(argv))
        os.write(int(argv[3]), json.dumps([0, 1, 2, int(argv[3])]).encode("ascii"))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert sandbox_selftest.grandchild_descriptors() == [0, 1, 2]
    (argv,) = started
    assert _argv_head(argv) == [
        sys.executable,
        "-I",
        sandbox_selftest._probe_path("descriptors"),
    ]
    assert argv[4] == str(sandbox_selftest._DESCRIPTOR_SCAN_LIMIT)


def test_the_escape_launcher_starts_the_escape_probe_by_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        started.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout='{"setsid": "EPERM"}\n')

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert sandbox_selftest._grandchild_attempts(77) == {
        "grandchild python": "ok",
        "grandchild setsid": "EPERM",
    }
    assert started == [
        [sys.executable, "-I", sandbox_selftest._probe_path("escapes"), "77"]
    ]
