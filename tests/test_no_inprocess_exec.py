"""No shipped path runs code it was handed as text in the agent's process.

An AST scan of fairlib/: the only reference to exec, eval or compile - by
bare name (called or bound to another name), as an attribute of builtins
under any alias, imported from builtins under any name, or through getattr
on builtins - is in modules/security/code_run.py, whose entry point refuses to run unless its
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


def _builtins_aliases(tree: ast.AST) -> frozenset[str]:
    """The names the builtins module is reachable by in tree, aliases included."""
    names = set(BUILTINS_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(
                alias.asname
                for alias in node.names
                if alias.name == "builtins" and alias.asname
            )
    return frozenset(names)


def _exec_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Every reference that can run text as code, with its line and spelling.

    A reference is enough: exec bound to another name, or imported from
    builtins under another name, runs text as code when the new name is
    called.
    """
    modules = _builtins_aliases(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in EXEC_NAMES:
            found.append((node.lineno, node.id))
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in EXEC_NAMES
            and isinstance(node.value, ast.Name)
            and node.value.id in modules
        ):
            found.append((node.lineno, f"{node.value.id}.{node.attr}"))
        elif isinstance(node, ast.ImportFrom) and node.module == "builtins":
            found.extend(
                (node.lineno, f"from builtins import {alias.name}")
                for alias in node.names
                if alias.name in EXEC_NAMES or alias.name == "*"
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in modules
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
        ("from builtins import exec as run\nrun(text)", "from builtins import exec"),
        ("from builtins import *\nrun(text)", "from builtins import *"),
        ("run = builtins.exec\nrun(text)", "builtins.exec"),
        ("import builtins as b\nb.exec(text)", "b.exec"),
        ("import builtins as b\ngetattr(b, 'eval')(text)", "getattr(builtins, 'eval')"),
        ("e = exec\ne(text)", "exec"),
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
