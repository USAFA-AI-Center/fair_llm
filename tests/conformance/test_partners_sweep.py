# <NOT_REVIEWED>
"""The sweep that holds the minimal partners, and the suites' imports, to their rules.

The rules are read from the source by an AST walk, not by a reviewer: a
partner subclasses its interface directly, imports nothing from
fairlib.modules, adds no public member its interface does not declare, takes
no keyword catch-all, and never asks a peer what it is. A partner is found by
walking the module, so one added later is held to the same rules with no
change here. The walk is a syntax check, so a dynamic form, such as an import
through importlib, is left to review.
"""

from __future__ import annotations

import abc
import ast
import builtins
import importlib
import inspect
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Set, Tuple

import pytest

import fairlib
import fairlib.conformance
from fairlib.conformance import partners

_INTERFACES = "fairlib.core.interfaces"
_MODULES = "fairlib.modules"
_REACHES_PAST_THE_CONTRACT = {"getattr", "hasattr", "setattr", "type"}
_CLASSIFIES = {"isinstance", "issubclass", "exact_isinstance"}

# Concrete owners a suite may drive, and what the tool suite still reaches for.
# This table only shrinks; the one exception is the driver of every suite's
# last row, which runs its subject through the real agent and its owners.
_SUITE_IMPORTS: Mapping[str, Set[str]] = {
    "_with_partners.py": {
        "fairlib.modules.agent.simple_agent",
        "fairlib.modules.agent.worker_manager",
        "fairlib.modules.agent.worker_tool",
        "fairlib.modules.orchestration.job_runner",
    },
    "tools.py": {
        "fairlib.core.tool_executor",
        "fairlib.core.tool_registry",
    },
}


def _root_owner(name: str) -> str:
    """The module the package root loads name from, or the root for its own names."""
    return fairlib._LAZY_LOAD_MAP.get(name, fairlib.__name__)


def _imports(tree: ast.AST) -> Iterator[Tuple[ast.AST, str]]:
    """Every module an import statement names, at any depth."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node, node.module
            for alias in node.names:
                yield node, f"{node.module}.{alias.name}"
                if node.module == fairlib.__name__:
                    yield node, _root_owner(alias.name)


def _names_in_scope(tree: ast.Module) -> Dict[str, object]:
    """What each name imported at the module's top level resolves to."""
    scope: Dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "__future__" or node.module.startswith(_MODULES):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if node.module == fairlib.__name__ and _root_owner(
                    alias.name
                ).startswith(_MODULES):
                    continue
                scope[alias.asname or alias.name] = getattr(module, alias.name, None)
    return scope


def _declared(interface: type) -> Set[str]:
    """Every name the interface declares, annotated attributes included."""
    declared = set(dir(interface))
    for klass in inspect.getmro(interface):
        declared.update(getattr(klass, "__annotations__", {}))
    return declared


def _public_members(node: ast.ClassDef) -> Iterator[Tuple[int, str]]:
    """Each public name the class body defines or a method sets on self."""
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield item.lineno, item.name
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    yield item.lineno, target.id
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            yield item.lineno, item.target.id
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Store):
            if isinstance(item.value, ast.Name) and item.value.id == "self":
                yield item.lineno, item.attr


def _class_violations(node: ast.ClassDef, scope: Mapping[str, object]) -> Iterator[str]:
    bases = [
        scope.get(base.id) if isinstance(base, ast.Name) else None
        for base in node.bases
    ]
    interface: Optional[type] = None
    for base in bases:
        if inspect.isclass(base) and base.__module__.startswith(_INTERFACES):
            interface = base
    if interface is None:
        yield f"{node.name}: subclasses no interface of {_INTERFACES} directly"
        return
    declared = _declared(interface)
    for line, member in _public_members(node):
        if not member.startswith("_") and member not in declared:
            yield (
                f"{node.name}.{member} (line {line}): "
                f"{interface.__name__} does not declare it"
            )


def _peer_type(argument: ast.expr, scope: Mapping[str, object]) -> bool:
    """Whether a classify call's type argument could be a component, not a value type."""
    if isinstance(argument, ast.Tuple):
        return any(_peer_type(item, scope) for item in argument.elts)
    if not isinstance(argument, ast.Name):
        return True
    named = scope.get(argument.id, getattr(builtins, argument.id, None))
    return not inspect.isclass(named) or abc.ABC in named.__mro__


def _call_violations(tree: ast.AST, scope: Mapping[str, object]) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if node.args.kwarg is not None:
                yield f"line {node.lineno}: takes **{node.args.kwarg.arg}"
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name in _REACHES_PAST_THE_CONTRACT:
            yield f"line {node.lineno}: calls {name}"
        elif name in _CLASSIFIES and (
            len(node.args) < 2 or _peer_type(node.args[1], scope)
        ):
            yield f"line {node.lineno}: {name} on a peer"


def _import_violations(tree: ast.AST) -> Iterator[str]:
    for node, module in _imports(tree):
        if module == _MODULES or module.startswith(f"{_MODULES}."):
            yield f"line {getattr(node, 'lineno', 0)}: imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(_MODULES):
                yield f"line {node.lineno}: names {node.value!r}"


def partner_violations(source: str) -> List[str]:
    """Every rule the partner source breaks; empty when it holds them all."""
    tree = ast.parse(source)
    scope = _names_in_scope(tree)
    found = list(_import_violations(tree))
    found.extend(_call_violations(tree, scope))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            found.extend(_class_violations(node, scope))
    return found


def partner_classes(source: str) -> List[str]:
    """The partners a walk of the source finds: its public module-level classes."""
    return [
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    ]


def suite_import_violations(name: str, source: str) -> List[str]:
    """fairlib.modules imports of a conformance module the table does not name."""
    allowed = _SUITE_IMPORTS.get(name, set())
    found = []
    for node, module in _imports(ast.parse(source)):
        if module.startswith(f"{_MODULES}.") or module == _MODULES:
            if not any(
                module == owner or module.startswith(f"{owner}.") for owner in allowed
            ):
                found.append(f"{name}: imports {module}")
    return found


_SOURCE = Path(partners.__file__).read_text(encoding="utf-8")
_HEADER = "from fairlib.core.interfaces.embedder import AbstractEmbedder\n"
_BODY = """
class Planted(AbstractEmbedder):
    async def aembed_documents(self, texts):
        return []

    async def aembed_query(self, text):
        return []
"""


def test_the_shipped_partners_hold_every_rule() -> None:
    assert partner_violations(_SOURCE) == []


def test_the_walk_finds_the_partners_by_reading_the_module() -> None:
    assert "MinimalEmbedder" in partner_classes(_SOURCE)
    assert "MinimalEmbedder" in partners.__all__
    assert set(partner_classes(_SOURCE)) <= set(partners.__all__)


def test_every_public_partner_function_is_exported_and_async() -> None:
    """A callable contract's partner is one plain async function, found by the walk."""
    public = [
        node
        for node in ast.parse(_SOURCE).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]
    assert {node.name for node in public} == {
        name for name in partners.__all__ if name.startswith("minimal_")
    }
    assert all(isinstance(node, ast.AsyncFunctionDef) for node in public)


def test_a_clean_partner_passes() -> None:
    assert partner_violations(_HEADER + _BODY) == []


def test_a_partner_may_read_an_interface_through_the_root() -> None:
    """The root's map says where a name lives, so an interface stays legal there."""
    source = "from fairlib import AbstractEmbedder\n" + _BODY
    assert partner_violations(source) == []


def test_a_partner_added_to_the_module_is_held_to_the_rules() -> None:
    planted = _SOURCE + (
        "\n\nclass MinimalWidget(AbstractEmbedder):\n"
        "    async def aembed_documents(self, texts):\n        return []\n"
        "    async def aembed_query(self, text):\n        return []\n"
        "    def reset(self):\n        return None\n"
    )
    assert "MinimalWidget" in partner_classes(planted)
    assert partner_violations(planted) == [
        "MinimalWidget.reset (line "
        + str(planted.splitlines().index("    def reset(self):") + 1)
        + "): AbstractEmbedder does not declare it"
    ]


@pytest.mark.parametrize(
    ("snippet", "needle"),
    [
        ("import fairlib.modules.memory\n" + _BODY, "imports fairlib.modules"),
        (
            "from fairlib.modules.memory import vector_inmemory\n" + _BODY,
            "imports fairlib.modules",
        ),
        (
            _BODY + "\ndef later():\n    import fairlib.modules.agent\n",
            "imports fairlib.modules.agent",
        ),
        (
            _BODY + "\nNAME = 'fairlib.modules.agent.simple_agent'\n",
            "names 'fairlib.modules",
        ),
        (
            _BODY + "\n    def reset(self):\n        return None\n",
            "Planted.reset",
        ),
        (
            _BODY + "\n    dimension = 4\n",
            "Planted.dimension",
        ),
        (
            _BODY + "\n    size: int = 4\n",
            "Planted.size",
        ),
        (
            _BODY + "\n    def __init__(self):\n        self.history = []\n",
            "Planted.history",
        ),
        (
            _BODY + "\n    def _private(self, **options):\n        return options\n",
            "takes **options",
        ),
        (
            _BODY + "\ndef helper(**options):\n    return options\n",
            "takes **options",
        ),
        (
            _BODY + "\nHELPER = lambda **options: options\n",
            "takes **options",
        ),
        (
            _BODY + "\n    def _read(self, peer):\n        return getattr(peer, 'x')\n",
            "calls getattr",
        ),
        (
            _BODY + "\n    def _read(self, peer):\n        return hasattr(peer, 'x')\n",
            "calls hasattr",
        ),
        (
            _BODY + "\n    def _read(self, peer):\n        setattr(peer, 'x', 1)\n",
            "calls setattr",
        ),
        (
            _BODY + "\n    def _read(self, peer):\n        return type(peer)\n",
            "calls type",
        ),
        (
            "from fairlib import InMemoryVectorStore\n" + _BODY,
            "imports fairlib.modules.memory.vector_inmemory",
        ),
        (
            "from fairlib import InMemoryVectorStore as Store\n" + _BODY,
            "imports fairlib.modules.memory.vector_inmemory",
        ),
        (
            _BODY
            + "\n    def _read(self, peer):\n"
            + "        return isinstance(peer, AbstractEmbedder)\n",
            "isinstance on a peer",
        ),
        (
            _BODY
            + "\n    def _read(self, peer):\n"
            + "        return isinstance(peer, (str, AbstractEmbedder))\n",
            "isinstance on a peer",
        ),
        (
            _BODY
            + "\n    def _read(self, peer):\n"
            + "        return isinstance(peer, UnknownThing)\n",
            "isinstance on a peer",
        ),
        (
            "class Planted:\n    pass\n",
            "subclasses no interface",
        ),
        (
            "class Base(AbstractEmbedder):\n    pass\n\n\nclass Planted(Base):\n"
            "    pass\n",
            "subclasses no interface",
        ),
    ],
)
def test_the_sweep_catches_each_planted_breach(snippet: str, needle: str) -> None:
    found = partner_violations(_HEADER + snippet)
    assert any(needle in violation for violation in found), found


def test_a_subclass_hook_does_not_make_a_value_a_peer() -> None:
    """What the worker imported first cannot change the answer: an abc.ABC subclass
    with a subclass hook makes issubclass say yes for a type that is not an ABC."""

    class Value:
        pass

    class Hooked(abc.ABC):
        @classmethod
        def __subclasshook__(cls, candidate: type) -> bool:
            return True if candidate is Value else NotImplemented

    assert issubclass(Value, abc.ABC) and issubclass(Value, Hooked)
    assert not _peer_type(ast.Name("Value"), {"Value": Value})


def test_asking_a_value_what_it_is_stays_legal() -> None:
    """A value type is not a peer: a partner may branch on what it was handed."""
    clean = (
        _HEADER
        + _BODY
        + "\n    def _read(self, value):\n"
        + "        return isinstance(value, (str, int))\n"
    )
    assert partner_violations(clean) == []


def _conformance_modules() -> List[Path]:
    return sorted(Path(fairlib.conformance.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("path", _conformance_modules(), ids=lambda path: path.name)
def test_a_suite_imports_no_module_it_is_not_allowed(path: Path) -> None:
    assert suite_import_violations(path.name, path.read_text(encoding="utf-8")) == []


def test_the_suite_sweep_can_fail() -> None:
    source = "from fairlib.modules.memory.vector_inmemory import InMemoryVectorStore\n"
    assert suite_import_violations("vector_stores.py", source)
    assert suite_import_violations("new_suite.py", source)
    assert suite_import_violations(
        "tools.py", "from fairlib.modules.memory import vector_inmemory\n"
    )
    assert suite_import_violations(
        "vector_stores.py", "from fairlib import InMemoryVectorStore\n"
    )
    assert not suite_import_violations(
        "vector_stores.py", "from fairlib import AbstractVectorStore\n"
    )


def test_the_suite_import_table_holds_nothing_stale() -> None:
    """An entry a suite no longer needs is removed, so the table can only shrink."""
    by_name = {path.name: path for path in _conformance_modules()}
    for name, allowed in _SUITE_IMPORTS.items():
        modules = {
            module for _, module in _imports(ast.parse(by_name[name].read_text()))
        }
        assert allowed <= modules, name


def test_no_suite_reads_its_report_from_the_tool_suite() -> None:
    names = {"CheckStatus", "ConformanceFinding", "ConformanceReport"}
    for path in _conformance_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == (
                "fairlib.conformance.tools"
            ):
                imported = {alias.name for alias in node.names}
                assert not imported & names, path.name
