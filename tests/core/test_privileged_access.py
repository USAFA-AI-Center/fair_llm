# tests/core/test_privileged_access.py
"""fairlib's own code reaches another component only through its contract.

The scope rule: a private name, or any name of a private module, is imported or
read only inside the package that holds it, subpackages included. The walk
covers fairlib/ only, tests and demos are free, and a dynamic form is left to
review.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterator, Set, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The composition roots of fairlib/ that build agents from shipped classes and
# need the allowance.
COMPOSITION_ROOTS = (
    "fairlib/modules/agent/factory.py",
    "fairlib/modules/agent/worker_manager.py",
)

# The files that read a contract member by name, each with its reason.
MEMBER_BY_NAME = {
    "fairlib/conformance/tools.py": "a suite reports a missing or broken member",
    "fairlib/conformance/session_stores.py": "a suite reads back what a store returned",
    "fairlib/core/managed_workspace.py": "a tool class resolved from a carried import path",
    "fairlib/core/tool_declarations.py": "refuses a tool missing a member with no default",
    "fairlib/modules/memory/retriever_rerank.py": "a third-party scorer read once",
}

# The concrete owners whose public members count as contract members here.
OWNERS = {"AgentEventBus", "ChatModel", "ManagedWorkspace", "SecurityManager"}
OWNERS |= {"SessionLog", "ToolExecutor", "ToolRegistry"}

Sources = Dict[str, ast.Module]
INTERFACES = "fairlib/core/interfaces/"


def _private(name: str) -> bool:
    return name.startswith("_") and not name.endswith("__")


def _package(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".").rpartition(".")[0]


def _inside(path: str, holder: str) -> bool:
    return (path.removesuffix(".py").replace("/", ".") + ".").startswith(holder + ".")


def _names(node: ast.AST) -> Set[str]:
    nodes = [n for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))]
    return {n.id if isinstance(n, ast.Name) else n.attr for n in nodes}


def _nodes(sources: Sources) -> Iterator[Tuple[str, ast.AST]]:
    return ((path, node) for path, tree in sources.items() for node in ast.walk(tree))


def _defined(node: ast.AST) -> Set[str]:
    """The names a definition or an assignment statement binds."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    targets = getattr(node, "targets", [getattr(node, "target", None)])
    return {target.id for target in targets if isinstance(target, ast.Name)}


def private_imports(sources: Sources) -> Iterator[str]:
    for path, node in _nodes(sources):
        if isinstance(node, ast.Import):
            pairs = [(alias.name, "") for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (
                _package(path).split(".")[: 1 - node.level or None]
                if node.level
                else []
            )
            target = ".".join(base + ([node.module] if node.module else []))
            pairs = [(target, alias.name) for alias in node.names]
        else:
            continue
        for target, name in pairs:
            parts = target.split(".")
            cut = next((i for i, part in enumerate(parts) if _private(part)), None)
            if cut is not None:
                holder = ".".join(parts[:cut])
            elif _private(name):
                is_package = target.replace(".", "/") + "/__init__.py" in sources
                holder = target if is_package else target.rpartition(".")[0]
            else:
                continue
            if parts[0] == "fairlib" and not _inside(path, holder):
                yield f"{path}:{node.lineno} imports {target}:{name}"


def private_attributes(sources: Sources) -> Iterator[str]:
    holders: Dict[str, Set[str]] = defaultdict(set)
    for path, node in _nodes(sources):
        stored = (
            {node.attr}
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
            else set()
        )
        for name in _defined(node) | stored:
            holders[name].add(_package(path))
    for path, node in _nodes(sources):
        if isinstance(node, ast.Attribute) and _private(node.attr):
            receiver = _names(node.value) if isinstance(node.value, ast.Call) else set()
            if ast.unparse(node.value) in ("self", "cls") or receiver == {"super"}:
                continue
            if node.attr in holders and not any(
                _inside(path, holder) for holder in holders[node.attr]
            ):
                yield f"{path}:{node.lineno} reads {node.attr}"


def shipped_type_checks(sources: Sources) -> Iterator[str]:
    bases: Dict[str, Set[str]] = defaultdict(set)
    interfaces = set()
    for path, node in _nodes(sources):
        if isinstance(node, ast.ClassDef):
            bases[node.name] |= {name for base in node.bases for name in _names(base)}
            interfaces |= {node.name} if path.startswith(INTERFACES) else set()
    reached = set(interfaces)
    while grown := {name for name, of in bases.items() if of & reached} - reached:
        reached |= grown
    for path, node in _nodes(sources):
        checked: list = []
        if isinstance(node, ast.Call) and len(node.args) > 1:
            if _names(node.func) & {"isinstance", "issubclass", "exact_isinstance"}:
                checked = [node.args[1]]
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(
                isinstance(o, ast.Call) and _names(o.func) == {"type"} for o in operands
            ):
                checked = operands
        hit = sorted(set().union(*map(_names, checked)) & (reached - interfaces))
        if hit and path not in COMPOSITION_ROOTS:
            assert isinstance(node, ast.expr)
            yield f"{path}:{node.lineno} checks {hit}"


def members_by_name(sources: Sources) -> Iterator[str]:
    members = set()
    for path, node in _nodes(sources):
        if isinstance(node, ast.ClassDef) and (
            path.startswith(INTERFACES) or node.name in OWNERS
        ):
            members |= {name for s in node.body for name in _defined(s)}
    for path, node in _nodes(sources):
        if isinstance(node, ast.Call) and len(node.args) > 1:
            name = node.args[1]
            probes = _names(node.func) & {"getattr", "hasattr", "setattr", "delattr"}
            if (
                probes
                and isinstance(name, ast.Constant)
                and isinstance(name.value, str)
                and name.value in members
            ):
                if not _private(name.value) and path not in MEMBER_BY_NAME:
                    yield f"{path}:{node.lineno} reads {name.value} by name"


RULES: Dict[str, tuple[Callable[[Sources], Iterator[str]], Dict[str, str], str]] = {
    "private import": (
        private_imports,
        {"fairlib/modules/planted.py": "from fairlib.core._planted import anything"},
        "fairlib/modules/planted.py:1 imports fairlib.core._planted:anything",
    ),
    "private attribute": (
        private_attributes,
        {
            "fairlib/core/planted.py": "_planted_member = 1",
            "fairlib/modules/planted.py": "core._planted_member",
        },
        "fairlib/modules/planted.py:1 reads _planted_member",
    ),
    "shipped type check": (
        shipped_type_checks,
        {"fairlib/modules/planted.py": "isinstance(agent, SimpleAgent)"},
        "fairlib/modules/planted.py:1 checks ['SimpleAgent']",
    ),
    "member by name": (
        members_by_name,
        {"fairlib/modules/planted.py": "getattr(agent, 'llm', None)"},
        "fairlib/modules/planted.py:1 reads llm by name",
    ),
}


@pytest.fixture(scope="module")
def sources() -> Sources:
    paths = sorted((ROOT / "fairlib").rglob("*.py"))
    return {
        p.relative_to(ROOT).as_posix(): ast.parse(p.read_text(encoding="utf-8"))
        for p in paths
    }


@pytest.mark.parametrize("rule", RULES)
def test_only_the_planted_source_breaks_the_rule(rule: str, sources: Sources) -> None:
    check, plant, planted_line = RULES[rule]
    assert list(check(sources)) == []
    assert list(
        check({**sources, **{path: ast.parse(text) for path, text in plant.items()}})
    ) == [planted_line]
