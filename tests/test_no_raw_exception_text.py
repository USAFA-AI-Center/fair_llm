# tests/test_no_raw_exception_text.py
"""Every use of a caught raw exception in fairlib is a permitted use.

A raw exception (one that is not a fairlib error type) comes from a plugin, a
provider SDK, a tool or the standard library, and its __str__, __repr__,
__bool__ and attributes are its raiser's code. fairlib renders such a value
only through exception_text and exception_type_name, classifies it only
through exact_isinstance and the exact classifiers, and otherwise only moves
it as an object (raise, raise from, a future's set_exception, the
context-manager exit triple) or reads an attribute its library defines.

The guard below is an AST walk of the package. It tracks the value bound by
an except clause whose types are not all fairlib error types, every alias of
it in the enclosing function (nested functions included), a self attribute it
is stored to (followed into every method of the class), a function that
returns it (followed into the callers), a future's or task's exception() and
every __cause__ / __context__ load, and fails on every use outside the
allowlist of permitted uses. A fairlib function whose parameter is only ever
used in permitted ways is a derived sink: passing an untrusted value to it is
a permitted use. Calls resolve to defs by qualified name, so a lookalike
method on another object is never a sink or a classifier.

Its stated limits: a call through a receiver the guard cannot resolve is not
known to return an untrusted value; a value read back out of a container is
not a source (storing one into a container is refused instead); exception()
called with arguments, sys.exc_info() and gather(return_exceptions=True)
results are not sources. The review rule covers those.

tests/raw_exception_exemptions.txt lists what the guard does not analyze: a
module the bounded child runs before it confines itself (it cannot import
fairlib) and a reviewed renderer whose source digest reopens the review on
any edit. Its contents are pinned here, so the list can only shrink.
"""

from __future__ import annotations

import ast
import builtins
import collections
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pytest

REPO = Path(__file__).resolve().parents[1]
EXEMPTIONS = REPO / "tests" / "raw_exception_exemptions.txt"

PINNED_EXEMPTIONS = (
    "fairlib/core/sandbox_worker.py module  # stdlib-only child (module "
    "docstring): it cannot import fairlib.core.limits before it confines itself; its "
    "own exact-type renderers are pinned by the protocol tests in "
    "tests/modules/security/test_bounded_tool.py\n"
    "fairlib/modules/mcp/client/mcp_client.py::_connect_failure_text sink "
    "sha=34c0bd892679  # reviewed renderer: a leaf that is an "
    "httpx.HTTPStatusError by exact type whose response status is 401 or 403 "
    "reads as the credential refusal by that status alone, nothing of the "
    "request, whose headers hold the token, being read; otherwise it walks "
    "exception groups and cause chains through the base descriptors (a list work "
    "queue, id() for cycles), bounded by _MAX_FAILURE_NODES, renders each part "
    "through exception_type_name/exception_text and cuts the whole to "
    "_FAILURE_TEXT_CHARS; the digest covers _refused_credentials_status, "
    "_leaf_failures, _root_cause and _described too\n"
    "fairlib/modules/security/code_drivers.py::_print_traceback sink "
    "sha=74c92e12ff02  # reviewed renderer: it prints the script's own exception "
    "with traceback.print_exception, as the interpreter would, inside the confined "
    "child the script runs in, where the code that raised it already runs; the text "
    "reaches the parent as the run's captured standard error\n"
    "fairlib/modules/security/sandbox_launcher.py module  # stdlib-only launcher: it "
    "runs before the child confines itself, so it cannot import fairlib.core.limits; "
    "it renders through the worker's own exact-type describe_exception\n"
)

# Library classes known by more than one import path, read as one class.
_CLASS_ALIASES = {
    "json.decoder.JSONDecodeError": "json.JSONDecodeError",
    "pydantic_core.ValidationError": "pydantic.ValidationError",
    "pydantic_core._pydantic_core.ValidationError": "pydantic.ValidationError",
    "pydantic.error_wrappers.ValidationError": "pydantic.ValidationError",
    "requests.RequestException": "requests.exceptions.RequestException",
    "requests.HTTPError": "requests.exceptions.HTTPError",
    "requests.ConnectionError": "requests.exceptions.ConnectionError",
    "requests.Timeout": "requests.exceptions.Timeout",
    "builtins.IOError": "builtins.OSError",
    "builtins.EnvironmentError": "builtins.OSError",
    "socket.error": "builtins.OSError",
    "asyncio.futures.Future": "asyncio.Future",
}

_BUILTIN_EXCEPTIONS = {
    f"builtins.{name}"
    for name in dir(builtins)
    if isinstance(getattr(builtins, name), type)
    and issubclass(getattr(builtins, name), BaseException)
}
_OSERROR_FAMILY = {
    f"builtins.{name}"
    for name in dir(builtins)
    if isinstance(getattr(builtins, name), type)
    and issubclass(getattr(builtins, name), OSError)
}

# The attributes a library defines on its exception class, readable on a
# value classified as that class (by its except clause, an enclosing
# exact_isinstance branch, or a parameter annotation).
_TRUSTED_ATTRS: Dict[str, Set[str]] = {
    "json.JSONDecodeError": {"msg", "lineno", "colno", "pos", "doc"},
    "pydantic.ValidationError": {"errors", "error_count"},
    "requests.exceptions.RequestException": {"response"},
    "requests.exceptions.HTTPError": {"response"},
    "requests.exceptions.ConnectionError": {"response"},
    "requests.exceptions.Timeout": {"response"},
    "google.genai.errors.APIError": {"code"},
    "sqlite3.OperationalError": {"sqlite_errorcode"},
    "builtins.ImportError": {"name"},
    "builtins.ModuleNotFoundError": {"name"},
    "builtins.UnicodeDecodeError": {"start"},
    "builtins.SystemExit": {"code"},
}
for _name in _OSERROR_FAMILY:
    _TRUSTED_ATTRS.setdefault(_name, set()).add("errno")
_ALWAYS_ATTRS = {"__traceback__"}

_FUTURE_CTORS = {
    "asyncio.Future",
    "concurrent.futures.Future",
    "concurrent.futures._base.Future",
}
_LOOP_GETTERS = {
    "asyncio.get_running_loop",
    "asyncio.get_event_loop",
    "asyncio.new_event_loop",
}

_FunctionNode = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True)
class Hit:
    """One use of an untrusted value outside the allowlist."""

    path: str
    line: int
    form: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line} [{self.form}]"


class _Scope:
    """Per outermost function: its class, futures, loops, constructed locals, globals."""

    def __init__(self, guard: "RawExceptionGuard", path: Path, fn: ast.AST) -> None:
        self.path = path
        self.fn = fn
        parents = guard.parents[path]
        cls = (
            None
            if isinstance(fn, ast.Module)
            else guard.enclosing(fn, parents, (ast.ClassDef,))
        )
        qual = (
            f"{guard.module[path]}.{cls.name}"
            if isinstance(cls, ast.ClassDef)
            else None
        )
        self.cls = qual if qual in guard.classes else None
        self.futures: Set[str] = set()
        self.loops: Set[str] = set()
        self.globals: Set[str] = set()
        built: Dict[str, Set[Optional[str]]] = collections.defaultdict(set)
        for node in ast.walk(fn):
            if isinstance(node, ast.Global):
                self.globals |= set(node.names)
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    value = node.value
                    if isinstance(value, ast.Call):
                        called = guard.resolve(value.func, path)
                        if (
                            isinstance(value.func, ast.Attribute)
                            and value.func.attr == "create_future"
                        ) or called in _FUTURE_CTORS:
                            self.futures.add(target.id)
                        if called in _LOOP_GETTERS:
                            self.loops.add(target.id)
                        built[target.id].add(
                            called if called in guard.classes else None
                        )
                    else:
                        built[target.id].add(None)
        self.built: Dict[str, str] = {
            name: kind
            for name, kinds in built.items()
            for kind in kinds
            if len(kinds) == 1 and kind is not None
        }


class RawExceptionGuard:
    """The allowlist walk over one package directory under base."""

    def __init__(self, base: Path, exemptions: str, package: str = "fairlib") -> None:
        self.base = base
        self.files: Dict[Path, ast.Module] = {
            path.relative_to(base): ast.parse(path.read_text(encoding="utf-8"))
            for path in sorted((base / package).rglob("*.py"))
        }
        self.module = {path: self._module_name(path) for path in self.files}
        self.path_of = {name: path for path, name in self.module.items()}
        self._bind_names(package)
        self._index_classes()
        self.exempt_modules: Set[Path] = set()
        self.exempt_sinks: Set[str] = set()
        self.exemption_errors: List[str] = []
        self.parents = {
            path: {
                child: node
                for node in ast.walk(tree)
                for child in ast.iter_child_nodes(node)
            }
            for path, tree in self.files.items()
        }
        self._read_exemptions(exemptions)
        self.sinks: Dict[str, Set[int]] = {}
        self.keyword_sinks: Dict[str, Set[str]] = {}
        self.untrusted_returning: Set[str] = set()

    # Names and bindings.

    @staticmethod
    def _module_name(path: Path) -> str:
        parts = list(path.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    def _bind_names(self, package: str) -> None:
        self.bindings: Dict[Path, Dict[str, str]] = {}
        self.top_defs: Dict[Path, Set[str]] = {}
        for path, tree in self.files.items():
            names: Dict[str, str] = {}
            is_package = path.name == "__init__.py"
            module = self.module[path]
            parent_package = module if is_package else module.rsplit(".", 1)[0]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname:
                            names[alias.asname] = alias.name
                        else:
                            head = alias.name.split(".")[0]
                            names[head] = head
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        base = parent_package.split(".")
                        if node.level > 1:
                            base = base[: len(base) - (node.level - 1)]
                        source = ".".join(base + ([node.module] if node.module else []))
                    else:
                        source = node.module or ""
                    for alias in node.names:
                        names[alias.asname or alias.name] = f"{source}.{alias.name}"
            defined = set()
            for node in tree.body:
                if isinstance(node, (*_FunctionNode, ast.ClassDef)):
                    names[node.name] = f"{module}.{node.name}"
                    defined.add(node.name)
            self.bindings[path] = names
            self.top_defs[path] = defined
        self.lazy: Dict[str, str] = {}
        init = Path(package) / "__init__.py"
        for node in ast.walk(
            self.files.get(init, ast.Module(body=[], type_ignores=[]))
        ):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_LAZY_LOAD_MAP"
                for t in node.targets
            ):
                if isinstance(node.value, ast.Dict):
                    for key, value in zip(node.value.keys, node.value.values):
                        if isinstance(key, ast.Constant) and isinstance(
                            value, ast.Constant
                        ):
                            self.lazy[str(key.value)] = str(value.value)
        self.package = package

    def canonical(self, qual: str) -> str:
        """Follow re-exports and the package's lazy map to the defining name."""
        for _ in range(12):
            if qual in _CLASS_ALIASES:
                qual = _CLASS_ALIASES[qual]
                continue
            if "." not in qual:
                return qual
            module, name = qual.rsplit(".", 1)
            if module == self.package and name in self.lazy:
                qual = f"{self.lazy[name]}.{name}"
                continue
            path = self.path_of.get(module)
            if path is None or name in self.top_defs[path]:
                return qual
            bound = self.bindings[path].get(name)
            if bound is not None and bound != qual:
                qual = bound
                continue
            return qual
        return qual

    def resolve(self, expr: ast.AST, path: Path) -> Optional[str]:
        """The qualified canonical name of a Name or Attribute chain, or None."""
        if isinstance(expr, ast.Name):
            if expr.id in self.bindings[path]:
                return self.canonical(self.bindings[path][expr.id])
            if hasattr(builtins, expr.id):
                return f"builtins.{expr.id}"
            return None
        if isinstance(expr, ast.Attribute):
            base = self.resolve(expr.value, path)
            return self.canonical(f"{base}.{expr.attr}") if base else None
        return None

    # Classes and defs.

    def _index_classes(self) -> None:
        self.classes: Dict[str, Tuple[Path, ast.ClassDef]] = {}
        self.defs: Dict[str, Tuple[Path, ast.AST, Optional[str]]] = {}
        for path, tree in self.files.items():
            module = self.module[path]
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    cls = f"{module}.{node.name}"
                    self.classes[cls] = (path, node)
                    for member in node.body:
                        if isinstance(member, _FunctionNode):
                            self.defs[f"{cls}.{member.name}"] = (path, member, cls)
                elif isinstance(node, _FunctionNode):
                    self.defs[f"{module}.{node.name}"] = (path, node, None)
        self.def_qual = {id(node): qual for qual, (_, node, _) in self.defs.items()}
        self.bases = {
            cls: [self.resolve(base, path) for base in node.bases]
            for cls, (path, node) in self.classes.items()
        }
        self.subclasses: Dict[str, Set[str]] = collections.defaultdict(set)
        for cls, bases in self.bases.items():
            for base in bases:
                if base in self.classes:
                    self.subclasses[base].add(cls)
        fairlib_errors = {f"{self.package}.core.errors.FairlibError"}
        changed = True
        while changed:
            changed = False
            for cls, bases in self.bases.items():
                if cls not in fairlib_errors and any(
                    b in fairlib_errors for b in bases
                ):
                    fairlib_errors.add(cls)
                    changed = True
        private = {
            cls
            for cls, bases in self.bases.items()
            if cls.rsplit(".", 1)[1].startswith("_")
            and any(b in _BUILTIN_EXCEPTIONS for b in bases)
        }
        self.trusted_types = fairlib_errors | private
        limits = f"{self.package}.core.limits"
        errors = f"{self.package}.core.errors"
        self.exact_isinstance = f"{limits}.exact_isinstance"
        self.safe_functions = {
            f"{limits}.exception_text",
            f"{limits}.exception_type_name",
            self.exact_isinstance,
        }
        self.exact_classifiers = {
            (f"{errors}.DegradedResponse", "classify"): 0,
            (f"{errors}.ToolInvocationError", "classify"): 0,
            (f"{errors}.ToolInvocationError", "wrap"): 1,
        }

    def ancestors(self, cls: str) -> List[str]:
        out: List[str] = []
        todo = [cls]
        while todo:
            current = todo.pop(0)
            if current in out:
                continue
            out.append(current)
            todo += [b for b in self.bases.get(current, []) if b in self.classes]
        return out

    def descendants(self, cls: str) -> Set[str]:
        out: Set[str] = set()
        todo = [cls]
        while todo:
            current = todo.pop()
            for sub in self.subclasses.get(current, ()):
                if sub not in out:
                    out.add(sub)
                    todo.append(sub)
        return out

    def method_upward(self, cls: str, name: str) -> Optional[str]:
        for current in self.ancestors(cls):
            if f"{current}.{name}" in self.defs:
                return f"{current}.{name}"
        return None

    # Exemptions.

    def digest(self, qual: str) -> str:
        """Source digest of a def and every same-module def it calls, transitively."""
        path = self.defs[qual][0]
        todo, seen = [qual], []
        while todo:
            current = todo.pop(0)
            if current in seen:
                continue
            seen.append(current)
            for node in ast.walk(self.defs[current][1]):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    called = self.resolve(node.func, path)
                    if called in self.defs and self.defs[called][0] == path:
                        todo.append(called)
        source = (self.base / path).read_text(encoding="utf-8")
        text = "".join(
            ast.get_source_segment(source, self.defs[q][1]) or "" for q in sorted(seen)
        )
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def _read_exemptions(self, text: str) -> None:
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            ref, kind, *rest = line.split()
            where, _, qual = ref.partition("::")
            path = Path(where)
            if path not in self.files:
                self.exemption_errors.append(f"exemption names a missing file: {raw}")
            elif kind == "module":
                self.exempt_modules.add(path)
            elif kind == "sink":
                full = f"{self.module[path]}.{qual}"
                want = dict(item.split("=", 1) for item in rest).get("sha")
                if full not in self.defs:
                    self.exemption_errors.append(
                        f"exemption names a missing def: {raw}"
                    )
                elif self.digest(full) != want:
                    self.exemption_errors.append(
                        f"exempt def changed, re-review it: {full} sha={self.digest(full)}"
                    )
                else:
                    self.exempt_sinks.add(full)
            else:
                self.exemption_errors.append(f"unknown exemption kind: {raw}")

    # Structure helpers.

    @staticmethod
    def enclosing(
        node: ast.AST, parents: Dict[ast.AST, ast.AST], types: tuple
    ) -> Optional[ast.AST]:
        while node in parents:
            node = parents[node]
            if isinstance(node, types):
                return node
        return None

    def outermost_function(
        self, node: ast.AST, parents: Dict[ast.AST, ast.AST]
    ) -> Optional[ast.AST]:
        fn = self.enclosing(node, parents, (*_FunctionNode, ast.Lambda))
        if fn is None:
            return None
        while True:
            outer = self.enclosing(
                fn, parents, (*_FunctionNode, ast.Lambda, ast.ClassDef)
            )
            if outer is None or isinstance(outer, ast.ClassDef):
                return fn
            fn = outer

    def resolve_call(self, func: ast.AST, scope: _Scope) -> Optional[List[str]]:
        """The fairlib defs a call may run, or None when the call cannot be resolved."""
        path = scope.path
        if isinstance(func, ast.Name):
            qual = self.resolve(func, path)
            return [qual] if qual in self.defs else None
        if not isinstance(func, ast.Attribute):
            return None
        name = func.attr
        receiver = func.value
        if (
            isinstance(receiver, ast.Name)
            and receiver.id in ("self", "cls")
            and scope.cls
        ):
            upward = self.method_upward(scope.cls, name)
            found = [upward] if upward else []
            found += [
                f"{d}.{name}"
                for d in self.descendants(scope.cls)
                if f"{d}.{name}" in self.defs
            ]
            return found or None
        if isinstance(receiver, ast.Name) and receiver.id in scope.built:
            upward = self.method_upward(scope.built[receiver.id], name)
            return [upward] if upward else None
        qual = self.resolve(func, path)
        if qual in self.defs:
            return [qual]
        receiver_class = self.resolve(receiver, path)
        if receiver_class in self.classes:
            upward = self.method_upward(receiver_class, name)
            return [upward] if upward else None
        return None

    def narrowing(
        self, node: ast.AST, parents: Dict[ast.AST, ast.AST], scope: _Scope
    ) -> Optional[Set[Optional[str]]]:
        """The types of the innermost enclosing exact_isinstance(<same name>, T) body."""
        if not isinstance(node, ast.Name):
            return None
        current: ast.AST = node
        while current in parents:
            parent = parents[current]
            if (
                isinstance(parent, ast.If)
                and current in parent.body
                and isinstance(parent.test, ast.Call)
                and self.resolve(parent.test.func, scope.path) == self.exact_isinstance
                and len(parent.test.args) > 1
                and isinstance(parent.test.args[0], ast.Name)
                and parent.test.args[0].id == node.id
            ):
                kinds = parent.test.args[1]
                elements = kinds.elts if isinstance(kinds, ast.Tuple) else [kinds]
                return {self.resolve(e, scope.path) for e in elements}
            current = parent
        return None

    def caught(self, handler: ast.ExceptHandler, path: Path) -> Set[Optional[str]]:
        if handler.type is None:
            return {"builtins.BaseException"}
        elements = (
            handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        )
        return {self.resolve(e, path) for e in elements}

    def annotated_types(self, arg: Optional[ast.arg], path: Path) -> Set[Optional[str]]:
        if arg is None or arg.annotation is None:
            return set()
        annotation: ast.AST = arg.annotation
        if (
            isinstance(annotation, ast.Subscript)
            and ast.unparse(annotation.value).split(".")[-1] == "Optional"
        ):
            annotation = annotation.slice
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return set()
        elements = (
            annotation.elts if isinstance(annotation, ast.Tuple) else [annotation]
        )
        return {self.resolve(e, path) for e in elements}

    def untrusted_source(self, expr: ast.AST, scope: _Scope) -> bool:
        """A source expression that is untrusted wherever it appears."""
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "exception"
            and not expr.args
            and not expr.keywords
        ):
            return True
        if isinstance(expr, ast.Call):
            quals = self.resolve_call(expr.func, scope)
            return bool(quals) and any(
                q in self.untrusted_returning for q in quals or ()
            )
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.ctx, ast.Load)
            and expr.attr in ("__cause__", "__context__")
        ):
            return True
        return False

    # Classification.

    def classify_use(
        self,
        node: ast.AST,
        parents: Dict[ast.AST, ast.AST],
        handler_types: Set[Optional[str]],
        scope: _Scope,
        events: List[Tuple[str, Optional[str]]],
    ) -> Optional[str]:
        """None for a permitted use, else the name of the forbidden form."""
        narrowed = self.narrowing(node, parents, scope)
        types = narrowed if narrowed is not None else set(handler_types or ())
        if narrowed and all(t in self.trusted_types for t in narrowed):
            return None
        above = parents.get(node)
        if (
            isinstance(above, ast.Attribute)
            and above.value is node
            and above.attr in ("__cause__", "__context__")
            and isinstance(above.ctx, ast.Load)
        ):
            return None
        current = node
        while True:
            parent = parents.get(current)
            if isinstance(parent, ast.IfExp) and current is not parent.test:
                current = parent
                continue
            if isinstance(parent, ast.BoolOp):
                if current is not parent.values[-1]:
                    return "truthiness (and/or operand)"
                current = parent
                continue
            if isinstance(parent, ast.NamedExpr) and current is parent.value:
                events.append(("alias", parent.target.id))
                current = parent
                continue
            if isinstance(parent, ast.Await) and isinstance(current, ast.Call):
                current = parent
                continue
            break
        parent = parents.get(current)
        if (
            isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.Assert))
            and getattr(parent, "test", None) is current
        ):
            return "truthiness (bool() of the object)"
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            return "truthiness (not)"
        if isinstance(parent, ast.Compare) and all(
            isinstance(o, (ast.Is, ast.IsNot)) for o in parent.ops
        ):
            return None
        if isinstance(parent, (ast.Raise, ast.Expr)):
            return None
        if isinstance(parent, ast.Return):
            events.append(("return", None))
            return None
        if isinstance(parent, (ast.Assign, ast.AnnAssign)) and current is parent.value:
            targets = (
                parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            )
            refused = None
            for target in targets:
                if isinstance(target, ast.Name):
                    if target.id in scope.globals or isinstance(scope.fn, ast.Module):
                        refused = "store to a global or module-scope name"
                    else:
                        events.append(("alias", target.id))
                elif isinstance(target, ast.Attribute) and target.attr == "__cause__":
                    pass
                elif (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    events.append(("attr", target.attr))
                else:
                    refused = "store to a container or foreign attribute"
            return refused
        if isinstance(parent, ast.keyword):
            call = parents.get(parent)
            if parent.arg == "exc_info":
                return None
            quals = (
                self.resolve_call(call.func, scope)
                if isinstance(call, ast.Call)
                else None
            )
            if quals and all(
                q in self.exempt_sinks or parent.arg in self.keyword_sinks.get(q, ())
                for q in quals
            ):
                return None
            called = (
                ast.unparse(call.func).split(".")[-1]
                if isinstance(call, ast.Call)
                else "?"
            )
            return f"keyword {parent.arg}= of {called}()"
        if isinstance(parent, ast.Attribute) and parent.value is current:
            if parent.attr in _ALWAYS_ATTRS:
                return None
            if (
                types
                and None not in types
                and all(
                    t in self.trusted_types
                    or parent.attr in _TRUSTED_ATTRS.get(str(t), ())
                    for t in types
                )
            ):
                return None
            return f"name.{parent.attr}"
        if (
            isinstance(parent, ast.Call)
            and isinstance(current, ast.expr)
            and current in parent.args
        ):
            index = parent.args.index(current)
            func = parent.func
            called = self.resolve(func, scope.path)
            short = ast.unparse(func).split(".")[-1]
            if called in self.safe_functions and index == 0:
                return None
            if isinstance(func, ast.Attribute):
                receiver = self.resolve(func.value, scope.path)
                if self.exact_classifiers.get((str(receiver), func.attr)) == index:
                    return None
                if (
                    func.attr == "set_exception"
                    and index == 0
                    and isinstance(func.value, ast.Name)
                    and func.value.id in scope.futures
                ):
                    return None
                if (
                    func.attr in ("call_soon_threadsafe", "call_soon")
                    and index >= 1
                    and isinstance(func.value, ast.Name)
                    and func.value.id in scope.loops
                    and isinstance(parent.args[0], ast.Attribute)
                    and parent.args[0].attr == "set_exception"
                    and isinstance(parent.args[0].value, ast.Name)
                    and parent.args[0].value.id in scope.futures
                ):
                    return None
                if func.attr in ("__exit__", "__aexit__"):
                    return None
            quals = self.resolve_call(func, scope)
            if quals and all(
                q in self.exempt_sinks or index in self.sinks.get(q, ()) for q in quals
            ):
                return None
            if short in (
                "str",
                "repr",
                "print",
                "type",
                "isinstance",
                "getattr",
                "hasattr",
                "format",
            ):
                return f"{short}(name)"
            if short in (
                "debug",
                "info",
                "warning",
                "error",
                "exception",
                "critical",
                "log",
            ):
                return "logger arg"
            return f"passed to {short}()"
        if isinstance(parent, ast.Call) and parent.func is current:
            return "called"
        if isinstance(parent, ast.FormattedValue):
            return "f-string"
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Mod):
            return "'%' formatting"
        if isinstance(parent, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
            return "inside a container"
        if isinstance(parent, ast.Await):
            return "awaited"
        return f"other ({type(parent).__name__})"

    @staticmethod
    def _exit_triple(node: ast.AST, parents: Dict[ast.AST, ast.AST]) -> bool:
        parent = parents.get(node)
        if isinstance(parent, ast.Call) and ast.unparse(parent.func) == "type":
            above = parents.get(parent)
            while isinstance(above, ast.IfExp):
                above = parents.get(above)
            if (
                isinstance(above, ast.Call)
                and isinstance(above.func, ast.Attribute)
                and above.func.attr in ("__exit__", "__aexit__")
            ):
                return True
        return False

    def analyze(
        self,
        path: Path,
        fn: ast.AST,
        seeds: List[Tuple[ast.ExceptHandler, str]],
        class_attrs: Dict[str, Set[str]],
        param: Optional[Tuple[str, Set[Optional[str]]]] = None,
    ) -> Tuple[List[Hit], int, bool, Set[str]]:
        """Walk fn from its seeds; return hits, permitted count, returns-untrusted, followed attrs."""
        parents = self.parents[path]
        scope = _Scope(self, path, fn)
        hits: List[Hit] = []
        permitted = 0
        returns = False
        new_attrs: Set[str] = set()
        tainted: Dict[str, Set[Optional[str]]] = {}
        if param:
            tainted[param[0]] = set(param[1])
        followed = set(class_attrs.get(scope.cls, ())) if scope.cls else set()
        handlers: Dict[str, List[ast.ExceptHandler]] = collections.defaultdict(list)
        for handler, name in seeds:
            handlers[name].append(handler)
        seen: Set[ast.AST] = set()
        work = True
        while work:
            work = False
            for node in ast.walk(fn):
                if node in seen:
                    continue
                target: Optional[Tuple[ast.AST, Set[Optional[str]]]] = None
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    inside = None
                    for handler in handlers.get(node.id, ()):
                        if any(node is m for s in handler.body for m in ast.walk(s)):
                            inside = handler
                            break
                    if inside is not None:
                        target = (node, self.caught(inside, path))
                    elif node.id in tainted:
                        target = (node, tainted[node.id])
                elif (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                    and node.attr in followed
                ):
                    target = (node, set())
                elif (
                    param is None
                    and isinstance(node, (ast.Call, ast.Attribute))
                    and self.untrusted_source(node, scope)
                    and (
                        self.outermost_function(node, parents) is fn
                        or (
                            isinstance(fn, ast.Module)
                            and self.outermost_function(node, parents) is None
                        )
                    )
                ):
                    target = (node, set())
                if target is None:
                    continue
                seen.add(node)
                value, types = target
                if self._exit_triple(value, parents):
                    permitted += 1
                    continue
                events: List[Tuple[str, Optional[str]]] = []
                form = self.classify_use(value, parents, types, scope, events)
                for kind, name in events:
                    if kind == "alias" and name is not None and name not in tainted:
                        tainted[name] = (
                            set(types) if isinstance(value, ast.Name) else set()
                        )
                        work = True
                    elif kind == "attr" and name is not None:
                        new_attrs.add(name)
                    elif kind == "return":
                        returns = True
                if form is None:
                    permitted += 1
                else:
                    hits.append(Hit(path.as_posix(), getattr(value, "lineno", 0), form))
        return hits, permitted, returns, new_attrs

    def _outer_functions(self, path: Path) -> List[ast.AST]:
        parents = self.parents[path]
        return [
            node
            for node in ast.walk(self.files[path])
            if isinstance(node, _FunctionNode)
            and self.outermost_function(node, parents) is None
        ]

    def _param_is_sink(self, qual: str, name: str) -> bool:
        path, node, _ = self.defs[qual]
        assert isinstance(node, _FunctionNode)
        args = node.args.args + node.args.kwonlyargs + node.args.posonlyargs
        arg = next((a for a in args if a.arg == name), None)
        hits, permitted, returns, attrs = self.analyze(
            path, node, [], {}, param=(name, self.annotated_types(arg, path))
        )
        return not hits and not returns and not attrs and permitted > 0

    def _derive_sinks(self) -> None:
        changed = True
        while changed:
            changed = False
            for qual, (path, node, _) in self.defs.items():
                if path in self.exempt_modules or not isinstance(node, _FunctionNode):
                    continue
                params = [a.arg for a in node.args.posonlyargs + node.args.args]
                offset = 1 if params[:1] in (["self"], ["cls"]) else 0
                for index, name in enumerate(params[offset:]):
                    if index in self.sinks.get(qual, ()):
                        continue
                    if self._param_is_sink(qual, name):
                        self.sinks.setdefault(qual, set()).add(index)
                        self.keyword_sinks.setdefault(qual, set()).add(name)
                        changed = True
                for arg in node.args.kwonlyargs:
                    if arg.arg in self.keyword_sinks.get(qual, ()):
                        continue
                    if self._param_is_sink(qual, arg.arg):
                        self.keyword_sinks.setdefault(qual, set()).add(arg.arg)
                        changed = True

    def run(self) -> List[Hit]:
        """Every use outside the allowlist, plus every exemption-file error."""
        class_attrs: Dict[str, Set[str]] = collections.defaultdict(set)
        all_hits: List[Hit] = []
        for _ in range(6):
            self._derive_sinks()
            all_hits = []
            grew = False
            for path, tree in self.files.items():
                if path in self.exempt_modules:
                    continue
                parents = self.parents[path]
                groups: Dict[ast.AST, List[Tuple[ast.ExceptHandler, str]]] = (
                    collections.defaultdict(list)
                )
                for handler in ast.walk(tree):
                    if isinstance(handler, ast.ExceptHandler) and handler.name:
                        caught = self.caught(handler, path)
                        if (
                            caught
                            and None not in caught
                            and all(t in self.trusted_types for t in caught)
                        ):
                            continue
                        fn = self.outermost_function(handler, parents) or tree
                        groups[fn].append((handler, handler.name))
                for fn in self._outer_functions(path):
                    groups.setdefault(fn, [])
                for fn, seeds in groups.items():
                    hits, _, returns, attrs = self.analyze(path, fn, seeds, class_attrs)
                    all_hits += hits
                    qual = self.def_qual.get(id(fn))
                    if returns and qual and qual not in self.untrusted_returning:
                        self.untrusted_returning.add(qual)
                        grew = True
                    cls = (
                        None
                        if isinstance(fn, ast.Module)
                        else _Scope(self, path, fn).cls
                    )
                    if cls and attrs - class_attrs[cls]:
                        class_attrs[cls] |= attrs
                        grew = True
            if not grew:
                break
        hits = sorted(set(all_hits), key=lambda h: (h.path, h.line, h.form))
        return hits + [Hit("<exemptions>", 0, e) for e in self.exemption_errors]


def test_fairlib_renders_no_raw_exception_outside_the_allowlist() -> None:
    hits = RawExceptionGuard(REPO, EXEMPTIONS.read_text(encoding="utf-8")).run()
    assert not hits, (
        "uses of a raw caught exception outside the allowlist:\n"
        + "\n".join(str(h) for h in hits)
    )


def test_exemption_file_contents_are_pinned() -> None:
    assert EXEMPTIONS.read_text(encoding="utf-8") == PINNED_EXEMPTIONS


# Self-test fixtures.

_STUB_LIMITS = """
def exception_text(exc):
    return "x"
def exception_type_name(exc):
    return "x"
def exact_isinstance(value, types):
    return False
"""

_STUB_ERRORS = """
class FairlibError(Exception):
    pass
class DegradedResponse(FairlibError):
    @classmethod
    def classify(cls, exc, provider=""):
        raise cls() from exc
class ToolInvocationError(FairlibError):
    @classmethod
    def wrap(cls, tool_name, exc):
        return cls()
"""

_PRELUDE = """\
import asyncio, json, logging
from fairlib.core.errors import DegradedResponse, FairlibError, ToolInvocationError
from fairlib.core.limits import exact_isinstance, exception_text, exception_type_name
logger = logging.getLogger(__name__)
"""


def _guard_over(
    tmp_path: Path, body: str, exemptions: str = ""
) -> Tuple[List[Hit], Set[int], Set[int]]:
    """Run the guard on a one-module package; return hits and the marked line numbers."""
    package = tmp_path / "fairlib"
    (package / "core").mkdir(parents=True)
    (package / "__init__.py").write_text("_LAZY_LOAD_MAP = {}\n", encoding="utf-8")
    (package / "core" / "__init__.py").write_text("", encoding="utf-8")
    (package / "core" / "limits.py").write_text(_STUB_LIMITS, encoding="utf-8")
    (package / "core" / "errors.py").write_text(_STUB_ERRORS, encoding="utf-8")
    source = _PRELUDE + body
    (package / "cases.py").write_text(source, encoding="utf-8")
    forbid = {i for i, line in enumerate(source.splitlines(), 1) if "# FORBID" in line}
    permit = {i for i, line in enumerate(source.splitlines(), 1) if "# PERMIT" in line}
    return RawExceptionGuard(tmp_path, exemptions).run(), forbid, permit


_FORBIDDEN_FORMS = {
    "str": """
def f():
    try: pass
    except ValueError as e: return str(e)  # FORBID
""",
    "repr": """
def f():
    try: pass
    except ValueError as e: return repr(e)  # FORBID
""",
    "f-string": """
def f():
    try: pass
    except ValueError as e: return f"{e}"  # FORBID
""",
    "percent": """
def f():
    try: pass
    except ValueError as e: return "%s" % e  # FORBID
""",
    "format": """
def f():
    try: pass
    except ValueError as e: return "{}".format(e)  # FORBID
""",
    "args": """
def f():
    try: pass
    except ValueError as e: return e.args  # FORBID
""",
    "print": """
def f():
    try: pass
    except ValueError as e: print(e)  # FORBID
""",
    "error-constructor-argument": """
def f():
    try: pass
    except ValueError as e: raise FairlibError(e)  # FORBID
""",
    "alias-rendered": """
def f():
    caught = None
    try: pass
    except ValueError as e: caught = e
    if caught is not None:
        logger.warning("failed: %s", caught)  # FORBID
""",
    "returned-then-rendered": """
class Other:
    def returned(self):
        caught = None
        try: pass
        except BaseException as e: caught = e
        return caught
    def renders(self):
        got = self.returned()
        return f"{got}"  # FORBID
""",
    "followed-attribute-rendered": """
class Other:
    def store(self):
        try: pass
        except Exception as e: self._bad = e
    def render(self):
        return str(self._bad)  # FORBID
""",
    "truthiness": """
def f(other):
    try: pass
    except ValueError as e:
        if e: pass  # FORBID
        return e or other  # FORBID
""",
    "container-store": """
def f():
    box = []
    try: pass
    except ValueError as e: box.append(e)  # FORBID
""",
    "attribute-not-on-the-allowlist": """
def f():
    try: pass
    except ValueError as e: return e.msg  # FORBID
""",
    "lookalike-classifier": """
def f(other):
    try: pass
    except Exception as e: other.classify(e)  # FORBID
""",
    "attribute-not-on-every-caught-type": """
def f():
    try: pass
    except (json.JSONDecodeError, ValueError) as e: return e.msg  # FORBID
""",
    "builtin-connection-error-response": """
def f():
    try: pass
    except ConnectionError as e: return e.response  # FORBID
""",
    "errno-on-an-unclassified-value": """
def f():
    try: pass
    except Exception as e: return f"code {e.errno}"  # FORBID
""",
    "lookalike-render-helper": """
def f(other):
    try: pass
    except Exception as e: return other.exception_text(e)  # FORBID
""",
    "inline-future-exception-rendered": """
def f(task):
    return f"task failed: {task.exception()}"  # FORBID
""",
    "cause-rendered": """
def f():
    try: pass
    except FairlibError as e: return str(e.__cause__)  # FORBID
""",
    "global-store": """
_LAST = None
def f():
    global _LAST
    try: pass
    except Exception as e: _LAST = e  # FORBID
""",
    "set-exception-on-any-object": """
def f(other):
    try: pass
    except Exception as e: other.set_exception(e)  # FORBID
""",
    "inline-call-of-an-untrusted-returning-def": """
class Other:
    def returns_exc(self):
        caught = None
        try: pass
        except BaseException as e: caught = e
        return caught
def f():
    other = Other()
    return f"{other.returns_exc()}"  # FORBID
""",
    "module-scope-store": """
try:
    pass
except Exception as _module_exc:
    _SAVED = _module_exc  # FORBID
""",
    "module-level-render-helper-twin": """
def exception_text(e):
    return f"{e}"
def a():
    try: pass
    except ValueError as exc:
        return exception_text(exc)  # FORBID
""",
    "set-exception-on-a-plugin": """
class _Sink:
    def set_exception(self, e):
        logger.error("x %s", e)
def b(plugin):
    try: pass
    except ValueError as exc:
        plugin.set_exception(exc)  # FORBID
""",
}


@pytest.mark.parametrize("form", sorted(_FORBIDDEN_FORMS))
def test_the_guard_flags_a_forbidden_form(tmp_path: Path, form: str) -> None:
    hits, forbid, _ = _guard_over(tmp_path, _FORBIDDEN_FORMS[form])
    lines = {h.line for h in hits if h.path == "fairlib/cases.py"}
    assert forbid, "the fixture marks its forbidden line"
    assert forbid <= lines, [str(h) for h in hits]


_PERMITTED_GROUPS = {
    "forwarded-alias": """
def f(cm):
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    caught = None
    try: pass
    except BaseException as e: caught = e
    if caught is not None:  # PERMIT
        fut.set_exception(caught)  # PERMIT
        loop.call_soon_threadsafe(fut.set_exception, caught)  # PERMIT
        cm.__exit__(type(caught), caught, caught.__traceback__)  # PERMIT
        raise caught  # PERMIT
""",
    "returned-then-raised": """
class Thing:
    def returned(self):
        caught = None
        try: pass
        except BaseException as e: caught = e
        return caught  # PERMIT
    def caller(self):
        got = self.returned()
        if got is not None:  # PERMIT
            raise got  # PERMIT
""",
    "followed-attribute-raised": """
class Thing:
    def store(self):
        try: pass
        except Exception as e: self._err = e  # PERMIT
    def read(self):
        if self._err is not None:  # PERMIT
            raise RuntimeError("x") from self._err  # PERMIT
""",
    "typed-attribute-reads": """
def f():
    try: pass
    except json.JSONDecodeError as e: return (e.msg, e.lineno, e.colno)  # PERMIT
def g():
    try: pass
    except Exception as e:
        if exact_isinstance(e, json.JSONDecodeError):
            return e.pos  # PERMIT
def h():
    try: pass
    except OSError as e:
        return e.errno  # PERMIT
def i():
    try: pass
    except ModuleNotFoundError as e:
        return e.name == "torch"  # PERMIT
def errno_helper(err: OSError) -> int:
    return err.errno  # PERMIT
""",
    "fairlib-error-branch-and-private-class": """
class _Refused(Exception):
    pass
def f():
    try: pass
    except Exception as e:
        if exact_isinstance(e, FairlibError):
            return str(e)  # PERMIT
def g():
    try: pass
    except _Refused as r:
        return r.reason  # PERMIT
""",
    "classifiers-render-helpers-and-derived-sinks": """
def sink_pos(x):
    return exception_text(x)
def sink_kw(*, err):
    return exception_type_name(err)
def f():
    try: pass
    except OSError as e:
        DegradedResponse.classify(e, provider="x")  # PERMIT
        logger.warning("x", exc_info=e)  # PERMIT
        sink_pos(e)  # PERMIT
        sink_kw(err=e)  # PERMIT
        err = FairlibError("x"); err.__cause__ = e  # PERMIT
        exception_type_name(e)  # PERMIT
        raise ToolInvocationError.wrap("t", e)  # PERMIT
""",
    "untrusted-sources-used-safely": """
def f(task):
    task.exception()  # PERMIT
def g():
    try: pass
    except FairlibError as e:
        return exception_text(e.__cause__)  # PERMIT
""",
    "receiver-bound-from-a-fairlib-class": """
class Recorder:
    def finish(self, *, error=None):
        return exception_type_name(error) if error is not None else None
def f():
    rec = Recorder()
    try: pass
    except BaseException as e:
        rec.finish(error=e)  # PERMIT
""",
}


@pytest.mark.parametrize("group", sorted(_PERMITTED_GROUPS))
def test_the_guard_passes_a_permitted_form(tmp_path: Path, group: str) -> None:
    hits, _, permit = _guard_over(tmp_path, _PERMITTED_GROUPS[group])
    assert permit, "the fixture marks its permitted lines"
    assert not hits, [str(h) for h in hits]


def test_a_stale_reviewed_sink_digest_fails(tmp_path: Path) -> None:
    body = """
def render(exc):
    return exception_text(exc)
def f():
    try: pass
    except ValueError as e: return render(e)
"""
    stale = "fairlib/cases.py::render sink sha=000000000000  # reviewed renderer\n"
    hits, _, _ = _guard_over(tmp_path, body, stale)
    assert [h.form for h in hits if h.path == "<exemptions>"] == [
        f"exempt def changed, re-review it: fairlib.cases.render "
        f"sha={RawExceptionGuard(tmp_path, '').digest('fairlib.cases.render')}"
    ]
