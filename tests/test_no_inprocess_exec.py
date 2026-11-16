# tests/test_no_inprocess_exec.py
"""No shipped path runs code it was handed as text in the agent's process.

An AST scan of fairlib/: no file references exec, eval or compile - by
bare name (called or bound to another name), as an attribute or item of
builtins however the module is reached (an import alias, a name it is
assigned to, sys.modules, an import by a constant name, vars or __dict__),
imported from builtins under any name, or through getattr on builtins with
any name, a computed one included. code is never imported in fairlib/, and
runpy and pytest only in modules/security/code_drivers.py, inside a driver
and after its confinement check: each driver refuses to run unless its
process is confined. pickle and marshal are never imported in the security package
or core's sandbox, sandbox_worker, bounded_io, stream_run and managed_workspace
modules, the code that drives a child and reads what it sends back, nor in the
memory package, whose stores read index files from disk. A module is loaded
from a file path (spec_from_file_location, exec_module, run_path) only by the
sandbox launcher, which loads fairlib's own worker and confinement module, and
by the script driver's run_path, which runs the model's file after that same
check.

Starting a process is held to a fixed set of files: the bounded runner that
spawns every child, its launcher, the selftest tool that proves a child's
confinement, the conformance partners, whose minimal workspace starts the
watcher of each command it runs, the workspace suite, whose agent death row
spawns the agent it then kills and whose Python run row executes the ELF loader
inside the backend's child, and the session store suite, whose crash row spawns
the appending child it then kills. The shipped tools that run model-written text reach it
only through their call's workspace: the shell runs its command by exec, the
run-Python tool and the code execution tool run their drivers by
run_entry_point, and none starts anything itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import fairlib

FAIRLIB = Path(fairlib.__file__).resolve().parent

EXEC_NAMES = frozenset({"exec", "eval", "compile"})
BUILTINS_NAMES = frozenset({"builtins", "__builtins__"})
BANNED_EVERYWHERE = frozenset({"runpy", "code", "pytest", "_pytest"})
FILE_LOAD_NAMES = frozenset({"spec_from_file_location", "exec_module", "run_path"})
ALLOWED_FILE_LOAD_FILES = frozenset({Path("modules/security/sandbox_launcher.py")})
SANDBOX_CODE_IN_CORE = (
    "sandbox",
    "sandbox_worker",
    "bounded_io",
    "stream_run",
    "managed_workspace",
)
DRIVER_FILE = Path("modules/security/code_drivers.py")
DRIVER_IMPORTS = frozenset({"runpy", "pytest"})
DRIVER_FILE_LOADS = frozenset({".run_path"})
DRIVER_CHECK = "_refuse_below_isolated"
IMPORT_FUNCTIONS = frozenset({"__import__", "import_module"})
BANNED_IN_SANDBOX_CODE = frozenset({"pickle", "marshal"})

PROCESS_MODULES = frozenset({"subprocess", "multiprocessing", "pty"})
PROCESS_CALLS = frozenset(
    {
        "fork",
        "forkpty",
        "system",
        "popen",
        "posix_spawn",
        "posix_spawnp",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "create_subprocess_exec",
        "create_subprocess_shell",
        "subprocess_exec",
        "subprocess_shell",
        "ProcessPoolExecutor",
    }
)
ALLOWED_PROCESS_FILES = frozenset(
    {
        Path("modules/security/bounded_runner.py"),
        Path("modules/security/sandbox_launcher.py"),
        Path("modules/security/sandbox_selftest.py"),
        Path("conformance/partners.py"),
        Path("conformance/session_stores.py"),
        Path("conformance/workspaces.py"),
        Path("core/session_log.py"),
    }
)


def _sources() -> list[Path]:
    return sorted(FAIRLIB.rglob("*.py"))


def _is_message_factory(node: ast.Attribute) -> bool:
    """Whether node is Message.system, the factory for a system turn, not os.system."""
    return (
        node.attr == "system"
        and isinstance(node.value, ast.Name)
        and node.value.id == "Message"
    )


def _is_builtins(node: ast.AST, modules: frozenset[str]) -> bool:
    """Whether node reaches the builtins module or its namespace.

    modules are the names the module is bound to. sys.modules["builtins"],
    an import of it by a constant name, and vars or __dict__ of it reach it
    too.
    """
    if isinstance(node, ast.Name):
        return node.id in modules
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "builtins"
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return _is_builtins(node.value, modules)
    if isinstance(node, ast.Call):
        if _constant_import(node) == "builtins":
            return True
        return (
            isinstance(node.func, ast.Name)
            and node.func.id == "vars"
            and len(node.args) == 1
            and _is_builtins(node.args[0], modules)
        )
    return False


def _builtins_aliases(tree: ast.AST) -> frozenset[str]:
    """The names the builtins module is reachable by in tree.

    The import aliases, and every name a reference to the module is
    assigned to, followed until no new name appears.
    """
    names = set(BUILTINS_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(
                alias.asname
                for alias in node.names
                if alias.name == "builtins" and alias.asname
            )
    assignments: list[tuple[ast.expr, list[ast.expr]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            assignments.append((node.value, node.targets))
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            assignments.append((node.value, [node.target]))
    grown = True
    while grown:
        grown = False
        for value, targets in assignments:
            if not _is_builtins(value, frozenset(names)):
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in names:
                    names.add(target.id)
                    grown = True
    return frozenset(names)


def _exec_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Every reference that can run text as code, with its line and spelling.

    A reference is enough: exec bound to another name, or imported from
    builtins under another name, runs text as code when the new name is
    called. A getattr on builtins whose name is computed is a reference
    too, since the scan cannot tell which name it reads.
    """
    modules = _builtins_aliases(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in EXEC_NAMES:
            found.append((node.lineno, node.id))
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in EXEC_NAMES
            and _is_builtins(node.value, modules)
        ):
            found.append((node.lineno, f"{ast.unparse(node.value)}.{node.attr}"))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value in EXEC_NAMES
            and _is_builtins(node.value, modules)
        ):
            found.append(
                (node.lineno, f"{ast.unparse(node.value)}[{node.slice.value!r}]")
            )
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
            and _is_builtins(node.args[0], modules)
        ):
            name = node.args[1]
            if not isinstance(name, ast.Constant):
                found.append((node.lineno, "getattr(builtins, <computed>)"))
            elif name.value in EXEC_NAMES:
                found.append((node.lineno, f"getattr(builtins, {name.value!r})"))
    return found


def _imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    roots: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend((node.lineno, a.name.split(".")[0]) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append((node.lineno, node.module.split(".")[0]))
        elif isinstance(node, ast.Call):
            name = _constant_import(node)
            if name is not None:
                roots.append((node.lineno, name.split(".")[0]))
    return roots


def _constant_import(node: ast.AST) -> "str | None":
    """The module a call of __import__ or import_module names by a constant, or None."""
    if not isinstance(node, ast.Call) or not node.args:
        return None
    func = node.func
    called = (
        func.id
        if isinstance(func, ast.Name)
        else func.attr
        if isinstance(func, ast.Attribute)
        else None
    )
    first = node.args[0]
    if (
        called in IMPORT_FUNCTIONS
        and isinstance(first, ast.Constant)
        and isinstance(first.value, str)
    ):
        return first.value
    return None


def _file_loads(tree: ast.AST) -> list[tuple[int, str]]:
    """Every reference that loads a module from a file path, with its spelling."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FILE_LOAD_NAMES:
            found.append((node.lineno, f".{node.attr}"))
        elif isinstance(node, ast.Name) and node.id in FILE_LOAD_NAMES:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.ImportFrom):
            found.extend(
                (node.lineno, f"from {node.module} import {alias.name}")
                for alias in node.names
                if alias.name in FILE_LOAD_NAMES
            )
    return found


def test_the_scan_sees_the_whole_package() -> None:
    names = {path.relative_to(FAIRLIB) for path in _sources()}
    assert DRIVER_FILE in names
    assert len(names) > 100


def test_no_shipped_file_runs_text_by_exec_eval_or_compile() -> None:
    offenders: list[str] = []
    for path in _sources():
        relative = path.relative_to(FAIRLIB)
        for line, spelling in _exec_calls(ast.parse(path.read_text(), str(path))):
            offenders.append(f"{relative}:{line}: {spelling}")
    assert offenders == []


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
        ("__builtins__['eval'](text)", "__builtins__['eval']"),
        ("b = builtins\nb.eval(text)", "b.eval"),
        ("b = builtins\nc = b\nc.exec(text)", "c.exec"),
        ("sys.modules['builtins'].eval(text)", "sys.modules['builtins'].eval"),
        ("vars(builtins)['eval'](text)", "vars(builtins)['eval']"),
        ("builtins.__dict__['exec'](text)", "builtins.__dict__['exec']"),
        (
            "importlib.import_module('builtins').eval(text)",
            "importlib.import_module('builtins').eval",
        ),
        ("__import__('builtins').exec(text)", "__import__('builtins').exec"),
        ("getattr(builtins, 'ex' + 'ec')(text)", "getattr(builtins, <computed>)"),
        (
            "getattr(sys.modules['builtins'], 'eval')(text)",
            "getattr(builtins, 'eval')",
        ),
    ],
)
def test_the_scan_catches_every_spelling(source: str, spelling: str) -> None:
    assert [name for _, name in _exec_calls(ast.parse(source))] == [spelling]


def test_the_scan_leaves_method_calls_of_the_same_name_alone() -> None:
    source = (
        "import re\nre.compile('x')\npattern.exec()\n"
        "table['eval'](x)\ngetattr(obj, name)\nb = other\nb.exec()\n"
    )
    assert _exec_calls(ast.parse(source)) == []


@pytest.mark.parametrize(
    "source, root",
    [
        ("import pytest", "pytest"),
        ("from _pytest.config import main", "_pytest"),
        ("__import__('pytest')", "pytest"),
        ("importlib.import_module('runpy')", "runpy"),
        ("import_module('_pytest.main')", "_pytest"),
    ],
)
def test_the_import_scan_catches_every_spelling(source: str, root: str) -> None:
    assert [name for _, name in _imported_roots(ast.parse(source))] == [root]


def test_only_the_sandbox_launcher_loads_a_module_from_a_file() -> None:
    loading = {
        path.relative_to(FAIRLIB)
        for path in _sources()
        if [
            spelling
            for _, spelling in _file_loads(ast.parse(path.read_text(), str(path)))
            if path.relative_to(FAIRLIB) != DRIVER_FILE
            or spelling not in DRIVER_FILE_LOADS
        ]
    }
    assert loading == ALLOWED_FILE_LOAD_FILES


def test_the_driver_loads_a_file_only_by_run_path() -> None:
    path = FAIRLIB / DRIVER_FILE
    loads = {spelling for _, spelling in _file_loads(ast.parse(path.read_text()))}
    assert loads == DRIVER_FILE_LOADS


@pytest.mark.parametrize(
    "source, spelling",
    [
        (
            "importlib.util.spec_from_file_location('m', p)",
            ".spec_from_file_location",
        ),
        ("spec.loader.exec_module(module)", ".exec_module"),
        ("runpy.run_path(p)", ".run_path"),
        (
            "from importlib.util import spec_from_file_location",
            "from importlib.util import spec_from_file_location",
        ),
    ],
)
def test_the_file_load_scan_catches_every_spelling(source: str, spelling: str) -> None:
    assert [name for _, name in _file_loads(ast.parse(source))] == [spelling]


def test_runpy_code_and_pytest_are_never_imported_outside_the_driver() -> None:
    offenders = [
        f"{path.relative_to(FAIRLIB)}:{line}: {root}"
        for path in _sources()
        for line, root in _imported_roots(ast.parse(path.read_text(), str(path)))
        if root in BANNED_EVERYWHERE
        and (path.relative_to(FAIRLIB) != DRIVER_FILE or root not in DRIVER_IMPORTS)
    ]
    assert offenders == []


def _checks_first(function: ast.FunctionDef, index: int) -> bool:
    """Whether a statement before index of function's body calls the confinement check."""
    return any(
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == DRIVER_CHECK
        for statement in function.body[:index]
    )


def test_the_drivers_import_runpy_and_pytest_only_after_their_confinement_check() -> (
    None
):
    """Each runner import sits in a module-level function, after a statement that checks."""
    tree = ast.parse((FAIRLIB / DRIVER_FILE).read_text())
    imports = [root for _, root in _imported_roots(tree) if root in DRIVER_IMPORTS]
    checked = [
        (function.name, root, _checks_first(function, index))
        for function in tree.body
        if isinstance(function, ast.FunctionDef)
        for index, statement in enumerate(function.body)
        for _, root in _imported_roots(statement)
        if root in DRIVER_IMPORTS
    ]
    assert checked == [("run_script", "runpy", True), ("run_tests", "pytest", True)]
    assert len(imports) == len(checked)


def test_pickle_and_marshal_stay_out_of_the_sandbox_code() -> None:
    scoped = sorted((FAIRLIB / "modules/security").rglob("*.py"))
    scoped += [FAIRLIB / f"core/{name}.py" for name in SANDBOX_CODE_IN_CORE]
    offenders = [
        f"{path.relative_to(FAIRLIB)}:{line}: {root}"
        for path in scoped
        for line, root in _imported_roots(ast.parse(path.read_text(), str(path)))
        if root in BANNED_IN_SANDBOX_CODE
    ]
    assert offenders == []


def test_pickle_and_marshal_stay_out_of_the_memory_stores() -> None:
    offenders = [
        f"{path.relative_to(FAIRLIB)}:{line}: {root}"
        for path in sorted((FAIRLIB / "modules/memory").rglob("*.py"))
        for line, root in _imported_roots(ast.parse(path.read_text(), str(path)))
        if root in BANNED_IN_SANDBOX_CODE
    ]
    assert offenders == []


def _process_sites(tree: ast.AST) -> list[tuple[int, str]]:
    """Every import of a process module and every reference that starts a process."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(
                (node.lineno, f"import {alias.name}")
                for alias in node.names
                if alias.name.split(".")[0] in PROCESS_MODULES
            )
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] in PROCESS_MODULES:
                found.append((node.lineno, f"from {node.module}"))
            found.extend(
                (node.lineno, f"from {node.module} import {alias.name}")
                for alias in node.names
                if alias.name in PROCESS_CALLS
            )
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in PROCESS_CALLS
            and not _is_message_factory(node)
        ):
            found.append((node.lineno, f".{node.attr}"))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in PROCESS_CALLS
        ):
            found.append((node.lineno, f"getattr({node.args[1].value!r})"))
        elif isinstance(node, ast.Call):
            name = _constant_import(node)
            if name is not None and name.split(".")[0] in PROCESS_MODULES:
                found.append((node.lineno, f"import {name}"))
    return found


def test_only_the_known_files_start_processes() -> None:
    starting = {
        path.relative_to(FAIRLIB)
        for path in _sources()
        if _process_sites(ast.parse(path.read_text(), str(path)))
    }
    assert starting == ALLOWED_PROCESS_FILES


def test_the_launcher_starts_a_process_only_at_its_two_forks_and_its_exec() -> None:
    """A new start in the launcher, which runs unconfined, is named here first."""
    launcher = FAIRLIB / "modules/security/sandbox_launcher.py"
    sites = [name for _, name in _process_sites(ast.parse(launcher.read_text()))]
    assert sorted(sites) == [".execvpe", ".fork", ".fork"]


def test_the_partners_start_a_process_only_at_the_minimal_workspace_watcher() -> None:
    partners = FAIRLIB / "conformance/partners.py"
    sites = [name for _, name in _process_sites(ast.parse(partners.read_text()))]
    assert sites == [".create_subprocess_exec"]


def test_the_workspace_suite_starts_a_process_only_from_a_spawn_context() -> None:
    """The agent death row starts the agent it kills by spawn, never by a fork.

    The one other start is the Python run row's, inside the backend's child: its
    entry point executes the ELF loader, which the run is held to reach.
    """
    suite = FAIRLIB / "conformance/workspaces.py"
    tree = ast.parse(suite.read_text())
    assert sorted(name for _, name in _process_sites(tree)) == [
        "import multiprocessing",
        "import subprocess",
    ]
    (entry,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(inner, ast.Import)
            and any(alias.name == "subprocess" for alias in inner.names)
            for inner in ast.walk(node)
        )
    ]
    assert entry.name == "_reach_what_it_starts_from"
    contexts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get_context"
    ]
    assert [ast.literal_eval(call.args[0]) for call in contexts] == ["spawn"]


def test_the_session_log_starts_no_process_its_fork_being_the_stores() -> None:
    """The only fork site in the session log is SessionLog.fork calling its store's fork."""
    log = FAIRLIB / "core/session_log.py"
    tree = ast.parse(log.read_text())
    assert {name for _, name in _process_sites(tree)} == {".fork"}
    forks = [
        node.func
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fork"
    ]
    assert forks and {ast.unparse(func.value) for func in forks} == {"self._store"}


def test_the_session_store_suite_starts_a_process_only_from_a_spawn_context() -> None:
    """The crash row starts the child it kills by spawn, never by a fork.

    The fork sites the scan finds are calls of the store contract's fork member
    on the subject, never of os.
    """
    suite = FAIRLIB / "conformance/session_stores.py"
    tree = ast.parse(suite.read_text())
    assert {name for _, name in _process_sites(tree)} == {
        "import multiprocessing",
        ".fork",
    }
    forks = [
        node.func
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fork"
    ]
    assert forks and {ast.unparse(func.value) for func in forks} == {"store"}
    contexts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get_context"
    ]
    assert [ast.literal_eval(call.args[0]) for call in contexts] == ["spawn"]


def test_the_worker_in_core_starts_no_process() -> None:
    worker = FAIRLIB / "core/sandbox_worker.py"
    assert _process_sites(ast.parse(worker.read_text())) == []


@pytest.mark.parametrize(
    "source, spelling",
    [
        ("import subprocess", "import subprocess"),
        ("import multiprocessing.pool", "import multiprocessing.pool"),
        ("from subprocess import run", "from subprocess"),
        ("import pty", "import pty"),
        ("os.fork()", ".fork"),
        ("os.system('x')", ".system"),
        ("os.posix_spawn('x', [], {})", ".posix_spawn"),
        ("os.execv('x', [])", ".execv"),
        ("from os import spawnv", "from os import spawnv"),
        ("asyncio.create_subprocess_exec('x')", ".create_subprocess_exec"),
        ("loop.subprocess_exec(factory, 'x')", ".subprocess_exec"),
        (
            "from concurrent.futures import ProcessPoolExecutor",
            "from concurrent.futures import ProcessPoolExecutor",
        ),
        ("getattr(os, 'fork')()", "getattr('fork')"),
        ("getattr(os, 'posix_spawn')('x', [], {})", "getattr('posix_spawn')"),
        ("__import__('subprocess').run(['x'])", "import subprocess"),
        ("importlib.import_module('multiprocessing')", "import multiprocessing"),
    ],
)
def test_the_process_scan_catches_every_spelling(source: str, spelling: str) -> None:
    assert [name for _, name in _process_sites(ast.parse(source))] == [spelling]


def test_the_message_factory_for_a_system_turn_starts_no_process() -> None:
    assert _process_sites(ast.parse("Message.system('x')")) == []
    assert [name for _, name in _process_sites(ast.parse("messages.system('x')"))] == [
        ".system"
    ]
