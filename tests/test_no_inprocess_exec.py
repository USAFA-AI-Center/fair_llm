"""No shipped path runs code it was handed as text in the agent's process.

An AST scan of fairlib/: the only call to exec, eval or compile - by bare
name, as an attribute of builtins, or through getattr on builtins - is in
modules/security/code_run.py, whose entry point refuses to run unless its
process is confined. runpy and code are never imported in fairlib/, and
pickle and marshal never in the security package or core/sandbox.py, the
code that reads what a child sends back.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import fairlib

FAIRLIB = Path(fairlib.__file__).resolve().parent

EXEC_NAMES = frozenset({"exec", "eval", "compile"})
BUILTINS_NAMES = frozenset({"builtins", "__builtins__"})
ALLOWED_EXEC_FILES = frozenset({Path("modules/security/code_run.py")})
BANNED_EVERYWHERE = frozenset({"runpy", "code"})
BANNED_IN_SANDBOX_CODE = frozenset({"pickle", "marshal"})


def _sources() -> list[Path]:
    return sorted(FAIRLIB.rglob("*.py"))


def _exec_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Every call that runs text as code, with its line and spelling."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in EXEC_NAMES:
            found.append((node.lineno, func.id))
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in EXEC_NAMES
            and isinstance(func.value, ast.Name)
            and func.value.id in BUILTINS_NAMES
        ):
            found.append((node.lineno, f"{func.value.id}.{func.attr}"))
        elif (
            isinstance(func, ast.Name)
            and func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in BUILTINS_NAMES
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in EXEC_NAMES
        ):
            found.append((node.lineno, f"getattr(builtins, {node.args[1].value!r})"))
    return found


def _imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    roots: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend((node.lineno, a.name.split(".")[0]) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append((node.lineno, node.module.split(".")[0]))
    return roots


def test_the_scan_sees_the_whole_package() -> None:
    names = {path.relative_to(FAIRLIB) for path in _sources()}
    assert ALLOWED_EXEC_FILES <= names
    assert len(names) > 100


def test_code_run_is_the_only_exec_site() -> None:
    offenders: list[str] = []
    for path in _sources():
        relative = path.relative_to(FAIRLIB)
        if relative in ALLOWED_EXEC_FILES:
            continue
        for line, spelling in _exec_calls(ast.parse(path.read_text(), str(path))):
            offenders.append(f"{relative}:{line}: {spelling}")
    assert offenders == []


def test_code_run_calls_exec_on_compiled_source_once() -> None:
    path = FAIRLIB / "modules/security/code_run.py"
    calls = sorted(name for _, name in _exec_calls(ast.parse(path.read_text())))
    assert calls == ["compile", "exec"]


@pytest.mark.parametrize(
    "source, spelling",
    [
        ("exec(text)", "exec"),
        ("eval(text)", "eval"),
        ("compile(text, 'x', 'exec')", "compile"),
        ("builtins.exec(text)", "builtins.exec"),
        ("__builtins__.eval(text)", "__builtins__.eval"),
        ("getattr(builtins, 'compile')(text)", "getattr(builtins, 'compile')"),
    ],
)
def test_the_scan_catches_every_spelling(source: str, spelling: str) -> None:
    assert [name for _, name in _exec_calls(ast.parse(source))] == [spelling]


def test_the_scan_leaves_method_calls_of_the_same_name_alone() -> None:
    source = "import re\nre.compile('x')\npattern.exec()\n"
    assert _exec_calls(ast.parse(source)) == []


def test_runpy_and_code_are_never_imported() -> None:
    offenders = [
        f"{path.relative_to(FAIRLIB)}:{line}: {root}"
        for path in _sources()
        for line, root in _imported_roots(ast.parse(path.read_text(), str(path)))
        if root in BANNED_EVERYWHERE
    ]
    assert offenders == []


def test_pickle_and_marshal_stay_out_of_the_sandbox_code() -> None:
    scoped = sorted((FAIRLIB / "modules/security").rglob("*.py"))
    scoped.append(FAIRLIB / "core/sandbox.py")
    offenders = [
        f"{path.relative_to(FAIRLIB)}:{line}: {root}"
        for path in scoped
        for line, root in _imported_roots(ast.parse(path.read_text(), str(path)))
        if root in BANNED_IN_SANDBOX_CODE
    ]
    assert offenders == []
