# <NOT_REVIEWED>
"""The interface directory holds contracts only, and its known violations only shrink.

The checker below parses source text with ast and imports nothing from fairlib.
Each scope states what it may hold, and every other form is a violation. It
checks the forms a contract is written in, so a call hidden inside an annotation,
a type subscript or an f-string is left to review.
tests/core/interface_contract_allowed.txt lists the violations still in the
tree. A new violation fails, a listed line that no longer exists fails, and an
unsorted or duplicated list fails.

A second walk holds the import paths: a name is read through an interface module
only when that module defines it or holds it from a sibling interface, so a value
type an interface merely imports for its signatures is read from its own home.
"""

import ast
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
INTERFACES = REPOSITORY / "fairlib" / "core" / "interfaces"
ALLOWED = Path(__file__).with_name("interface_contract_allowed.txt")
SOURCE_TREES = ("fairlib", "tests", "demos")
INTERFACE_PACKAGE = "fairlib.core.interfaces"
# An import written inside a string: source a test or a tool writes to a file.
_EMBEDDED_IMPORT = re.compile(
    r"from\s+fairlib\.core\.interfaces\.(\w+)\s+import\s+(\([^)]*\)|[^\n]*)"
)

# Plain sync members a contract keeps on purpose, because they are pure and do no
# I/O. Each key is file::qualname and each value is a one-line reason. It stays
# apart from the allowed list, which must end empty while this need not.
SYNC_BY_CONTRACT: dict[str, str] = {
    "compactor.py::Compactor.bind_event_bus": (
        "No I/O by its docstring: it replaces the bus the compactor's model calls reach."
    ),
    "context_provider.py::ContextProvider.bind_event_bus": (
        "No I/O by its docstring: it replaces the bus the provider's own events reach."
    ),
    "model_adapter.py::AbstractModelAdapter.control_token_texts": (
        "No I/O by its docstring: a declaration read before a request is built."
    ),
    "model_adapter.py::AbstractModelAdapter.describe_config": (
        "No I/O by its docstring: a declaration of the adapter's identity."
    ),
    "model_adapter.py::AbstractModelAdapter.estimate_token_count": (
        "No I/O by its docstring: a provider's counting endpoint is not called here."
    ),
    "model_adapter.py::AbstractModelAdapter.get_model_capabilities": (
        "No I/O by its docstring: a declaration a caller reads for each decision."
    ),
    "model_adapter.py::AbstractModelAdapter.network_egress": (
        "No I/O by its docstring: a declaration of where the transport call goes."
    ),
    "model_adapter.py::AbstractModelAdapter.prepare": (
        "Pure by contract: the same request gives the same payload, with no I/O."
    ),
    "model_adapter.py::AbstractModelAdapter.response_schema_refusal": (
        "No I/O by its docstring: an answer read before a request is built."
    ),
    "orchestration.py::AbstractWorkQueue.bind_event_bus": (
        "No I/O by its docstring: it replaces the bus the queue emits on."
    ),
    "planner.py::AbstractPlanner.bind_event_bus": (
        "No I/O by its docstring: it replaces the bus the planner emits on."
    ),
    "planner.py::AbstractPlanner.format_observation_for_memory": (
        "Pure by contract: a function of the result and the planner's configuration."
    ),
    "planner.py::AbstractPlanner.format_turn_for_memory": (
        "Pure by contract: a function of the step and the planner's configuration."
    ),
    "planner.py::AbstractPlanner.stream_filter": (
        "Pure by contract: a fresh filter built from the planner's configuration."
    ),
    "streaming.py::AbstractStreamFilter.feed": (
        "No I/O by its docstring: an incremental text transform over one delta."
    ),
    "streaming.py::AbstractStreamFilter.finish": (
        "No I/O by its docstring: it releases the text the filter held back."
    ),
}

MODULE = "<module>"

RULES: dict[str, str] = {
    "private-file": "A module in the interface directory must not have a private name.",
    "concrete-class": "A class with any base or decorator a contract may not have belongs in core/, not here.",
    "module-binding": "A module-level name must be a TypeVar or a type alias, not a value.",
    "module-function": "A module-level function is working code and belongs outside the interfaces.",
    "module-statement": "A module holds only a docstring, imports, classes, type declarations and a literal __all__.",
    "private-name": "An interface exposes contract only, so it binds, defines and imports no private name.",
    "working-body": "A class holds only methods and constant declarations (a literal, or a member of a value enum the file imports), and a method only plain decorators, plain defaults and a body that is empty, refuses with a lone raise, or returns a constant.",
    "no-abstract-member": "An ABC must declare at least one abstract member.",
    "sync-twin": "A class offers one async form of an operation, not a sync and an async pair.",
    "sync-method": "A public method or __call__ is async, a property, or returns an async iterator.",
    "var-keyword": "A contract names its parameters, so its signatures take no **kwargs.",
    "file-length": "A file in the interface directory stays within 150 lines.",
    "class-docstring": "A class docstring stays within 15 lines.",
    "method-docstring": "A method docstring stays within 10 lines.",
}

_FILE_LINES = 150
_CLASS_DOCSTRING_LINES = 15
_METHOD_DOCSTRING_LINES = 10

# What each scope may hold. Every form not named here is a violation.
_CONTRACT_ROOTS = frozenset({"ABC", "abc.ABC", "Protocol", "typing.Protocol"})
_GENERIC_BASES = frozenset({"Generic", "typing.Generic"})
_ABC_METACLASSES = frozenset({"ABCMeta", "abc.ABCMeta"})
_CLASS_DECORATORS = frozenset(
    {"final", "typing.final", "runtime_checkable", "typing.runtime_checkable"}
)
_METHOD_DECORATORS = frozenset(
    {
        "abstractmethod",
        "abc.abstractmethod",
        "property",
        "classmethod",
        "staticmethod",
        "overload",
        "typing.overload",
    }
)
_TYPE_CHECKING_GUARDS = frozenset({"TYPE_CHECKING", "typing.TYPE_CHECKING"})
_TYPE_VARIABLE_FACTORIES = frozenset({"TypeVar", "ParamSpec", "TypeVarTuple"})
_PROPERTY_DECORATORS = frozenset({"property", "setter"})
_ASYNC_ITERATOR_RETURNS = frozenset({"AsyncIterator", "AsyncGenerator"})
_EMPTY_FACTORIES = frozenset({"frozenset", "set", "dict", "list", "tuple"})
_EMPTY_LITERALS = frozenset({"()", "[]", "{}"})
# The value enums whose members a class attribute may hold, by the module each
# lives in. A class attribute reads one only through a from-import of that
# module in its own file; the checker imports nothing from fairlib.
_VALUE_ENUMS: Mapping[str, frozenset[str]] = {
    "fairlib.core.types": frozenset({"Taint"}),
}
_BUILTIN_TYPES = frozenset(
    {
        "bool",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
        "type",
    }
)


def _is_dunder(name: str) -> bool:
    """Say whether name is a dunder such as __all__ or __init__."""
    return name.startswith("__") and name.endswith("__")


def _is_private(name: str) -> bool:
    """Say whether name is private: a leading underscore that is not a dunder."""
    return name.startswith("_") and not _is_dunder(name)


def _tail_name(node: ast.expr | None) -> str:
    """Return the last name of a dotted, subscripted, called or quoted expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _tail_name(node.value)
    if isinstance(node, ast.Call):
        return _tail_name(node.func)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _tail_name(ast.parse(node.value, mode="eval").body)
        except SyntaxError:
            return ""
    return ""


def _root_name(node: ast.expr) -> str:
    """Return the first name of a plain name or attribute read: a.b.c gives a, f().c nothing."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _target_texts(target: ast.expr) -> Iterator[str]:
    """Yield each name an assignment target binds: a, (b, c) gives a, b and c."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_texts(element)
    elif isinstance(target, ast.Starred):
        yield from _target_texts(target.value)
    else:
        yield ast.unparse(target)


def _bound_names(statement: ast.stmt) -> list[str]:
    """Return the names an assignment binds, none for any other statement: a = b, c = 1, 2 gives a, b, c."""
    if isinstance(statement, ast.Assign):
        targets = statement.targets
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        targets = [statement.target]
    else:
        targets = []
    return [text for target in targets for text in _target_texts(target)]


def _targets_are_names(statement: ast.Assign | ast.AnnAssign) -> bool:
    """Say whether an assignment binds plain names, not a.b, d["k"] or an unpacking."""
    targets = (
        statement.targets if isinstance(statement, ast.Assign) else [statement.target]
    )
    return all(isinstance(target, ast.Name) for target in targets)


def _private_imports(statement: ast.stmt) -> Iterator[str]:
    """Yield a qualname for each private name or module an import touches: from ._m import f gives import:._m.f."""
    if isinstance(statement, ast.Import):
        for alias in statement.names:
            parts = [*alias.name.split("."), alias.asname or ""]
            if any(_is_private(part) for part in parts):
                yield f"import:{alias.name}"
    elif isinstance(statement, ast.ImportFrom):
        module = "." * statement.level + (statement.module or "")
        prefix = module if module.endswith(".") else f"{module}."
        for alias in statement.names:
            parts = [*module.split("."), alias.name, alias.asname or ""]
            if any(_is_private(part) for part in parts):
                yield f"import:{prefix}{alias.name}"


def _is_type_name(name: str) -> bool:
    """Say whether name reads as a type: capitalized or a builtin, not a SCREAMING constant."""
    if name in _BUILTIN_TYPES:
        return True
    return name[:1].isupper() and (len(name) == 1 or not name.isupper())


def _is_type_expression(node: ast.expr, modules: set[str]) -> bool:
    """Say whether an unannotated right-hand side reads as a type alias.

    An attribute must start at an imported module: with import typing, typing.Any
    reads as a type and Settings.Limit does not.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        sides = (node.left, node.right)
        return all(
            _is_type_expression(side, modules)
            or (isinstance(side, ast.Constant) and side.value is None)
            for side in sides
        )
    if isinstance(node, ast.Subscript):
        # Default = Registry["x"] passes: syntax cannot tell it from Optional["Foo"].
        return _is_type_expression(node.value, modules)
    if isinstance(node, ast.Attribute):
        return _root_name(node) in modules and _is_type_name(node.attr)
    return isinstance(node, ast.Name) and _is_type_name(node.id)


def _declares_a_type(
    statement: ast.Assign | ast.AnnAssign | ast.AugAssign, modules: set[str]
) -> bool:
    """Say whether a module-level assignment declares a TypeVar or a type alias."""
    if isinstance(statement, ast.AugAssign) or not _targets_are_names(statement):
        return False
    value = statement.value
    if isinstance(statement, ast.AnnAssign):
        if _tail_name(statement.annotation) != "TypeAlias":
            return False
        if _is_text(value):
            return True
    elif isinstance(value, ast.Call):
        return _tail_name(value) in _TYPE_VARIABLE_FACTORIES
    return value is not None and _is_type_expression(value, modules)


def _is_literal_all(statement: ast.Assign | ast.AnnAssign | ast.AugAssign) -> bool:
    """Say whether a binding of __all__ is one plain list or tuple of strings."""
    value = statement.value
    if isinstance(statement, ast.AugAssign) or not isinstance(
        value, (ast.List, ast.Tuple)
    ):
        return False
    return len(_bound_names(statement)) == 1 and all(
        _is_text(item) for item in value.elts
    )


def _is_text(node: ast.expr | None) -> bool:
    """Say whether an expression is a string literal."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_docstring(statement: ast.stmt) -> bool:
    """Say whether a statement is a bare string, as a docstring or an attribute docstring is."""
    return isinstance(statement, ast.Expr) and _is_text(statement.value)


def _is_placeholder(statement: ast.stmt) -> bool:
    """Say whether a statement does nothing but fill a body: pass or an ellipsis."""
    if isinstance(statement, ast.Expr):
        value = statement.value
        return isinstance(value, ast.Constant) and value.value is Ellipsis
    return isinstance(statement, ast.Pass)


def _is_constant_expr(node: ast.expr) -> bool:
    """Say whether an expression is a literal, a negative number, a tuple of constants, or empty."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        operand = node.operand
        return (
            isinstance(node.op, ast.USub)
            and isinstance(operand, ast.Constant)
            and isinstance(operand.value, (int, float))
        )
    if isinstance(node, ast.Tuple):
        return all(_is_constant_expr(element) for element in node.elts)
    if isinstance(node, (ast.List, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    if isinstance(node, ast.Call) and not node.args and not node.keywords:
        return isinstance(node.func, ast.Name) and node.func.id in _EMPTY_FACTORIES
    return False


def _is_plain_value(node: ast.expr) -> bool:
    """Say whether an expression only reads: a constant, a name or an attribute, never a call."""
    if isinstance(node, ast.Call):
        return False
    return _is_constant_expr(node) or bool(_root_name(node))


def _is_refusal(statement: ast.Raise) -> bool:
    """Say whether a raise names a class, or calls one with plain arguments.

    E and E("no", self.name, f"{x}") refuse. build("no") and E(compute()) do work.
    """
    error = statement.exc
    arguments: list[ast.expr] = []
    if isinstance(error, ast.Call):
        arguments = [*error.args, *(keyword.value for keyword in error.keywords)]
        error = error.func
    return (
        statement.cause is None
        and isinstance(error, ast.Name)
        and _is_type_name(error.id)
        and all(
            isinstance(argument, ast.JoinedStr) or _is_plain_value(argument)
            for argument in arguments
        )
    )


def _is_contract_body(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Say whether a body is empty, a lone refusal, or a lone return of a constant."""
    body = function.body[1:] if _is_docstring(function.body[0]) else function.body
    if not body:
        return True
    if len(body) > 1:
        return False
    only = body[0]
    if _is_placeholder(only):
        return True
    if isinstance(only, ast.Raise):
        return _is_refusal(only)
    if isinstance(only, ast.Return):
        return only.value is None or _is_constant_expr(only.value)
    return False


def _is_method_decorator(node: ast.expr) -> bool:
    """Say whether a decorator is one a contract may use, x.setter included."""
    if isinstance(node, ast.Attribute) and node.attr == "setter":
        return isinstance(node.value, ast.Name)
    return ast.unparse(node) in _METHOD_DECORATORS


def _is_contract_function(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Say whether a function has allowed decorators, plain defaults and a contract body."""
    defaults = [
        *function.args.defaults,
        *(default for default in function.args.kw_defaults if default),
    ]
    return (
        all(_is_method_decorator(item) for item in function.decorator_list)
        and all(_is_plain_value(default) for default in defaults)
        and _is_contract_body(function)
    )


def _is_enum_member(node: ast.expr, enums: frozenset[str]) -> bool:
    """Say whether an expression is N.MEMBER for a value enum the file imports as N.

    A member is named in upper case and does not start with an underscore, so
    the enum's own attributes, such as its member table or a method, are not
    members.
    """
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in enums
        and not node.attr.startswith("_")
        and node.attr.isupper()
    )


def _is_class_member(statement: ast.stmt, enums: frozenset[str]) -> bool:
    """Say whether a non-function statement of a class body is a form a contract may hold.

    enums are the names the file binds to a value enum (_value_enum_names).
    """
    if _is_placeholder(statement) or _is_docstring(statement):
        return True
    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
        return False
    if not _targets_are_names(statement):
        return False
    if statement.value is None:
        return True
    if _bound_names(statement) == ["__slots__"]:
        return ast.unparse(statement.value) in _EMPTY_LITERALS
    return _is_constant_expr(statement.value) or _is_enum_member(statement.value, enums)


def _docstring_lines(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> int:
    """Count the lines of a docstring as they sit in the source."""
    text = ast.get_docstring(node, clean=False)
    return len(text.strip("\n").splitlines()) if text else 0


def _base_names(node: ast.ClassDef) -> set[str]:
    """Return the simple names of a class's bases and its metaclass."""
    keywords = [
        keyword.value for keyword in node.keywords if keyword.arg == "metaclass"
    ]
    return {_tail_name(base) for base in [*node.bases, *keywords]}


def _is_interface(node: ast.ClassDef, interfaces: frozenset[str]) -> bool:
    """Say whether a class has only allowed bases, keywords and decorators, and reaches a root.

    With A an interface, B(A, Generic[T]) is an interface and B(A, dict) is not.
    """
    bases = {
        ast.unparse(base.value if isinstance(base, ast.Subscript) else base)
        for base in node.bases
    }
    contract_bases = bases & (_CONTRACT_ROOTS | interfaces)
    return (
        bases <= contract_bases | _GENERIC_BASES
        and all(ast.unparse(item) in _CLASS_DECORATORS for item in node.decorator_list)
        and all(
            keyword.arg == "metaclass"
            and ast.unparse(keyword.value) in _ABC_METACLASSES
            for keyword in node.keywords
        )
        and bool(contract_bases or node.keywords)
    )


def _interface_names(classes: list[ast.ClassDef]) -> frozenset[str]:
    """Return the name of every interface, repeating so a subclass may precede its base."""
    found: frozenset[str] = frozenset()
    while True:
        more = {node.name for node in classes if _is_interface(node, found)} - found
        if not more:
            return found
        found |= more


def _functions_of(node: ast.ClassDef) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return the functions defined directly on a class."""
    return [
        member
        for member in node.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _function_names(
    node: ast.ClassDef,
    by_name: Mapping[str, ast.ClassDef],
    seen: frozenset[str] = frozenset(),
) -> set[str]:
    """Return the names of the functions a class defines or inherits within the directory."""
    names = {function.name for function in _functions_of(node)}
    for base in _base_names(node) - seen - {node.name}:
        if base in by_name:
            names |= _function_names(by_name[base], by_name, seen | {node.name})
    return names


def _open_abstract_members(
    name: str, by_name: Mapping[str, ast.ClassDef], seen: frozenset[str] = frozenset()
) -> set[str]:
    """Return the abstract members a class declares or inherits and leaves open."""
    node = by_name.get(name)
    if node is None or name in seen:
        return set()
    functions = _functions_of(node)
    open_members = {
        function.name
        for function in functions
        if any(_tail_name(item) == "abstractmethod" for item in function.decorator_list)
    }
    defined = {function.name for function in functions}
    for base in _base_names(node):
        inherited = _open_abstract_members(base, by_name, seen | {name})
        open_members |= inherited - defined
    return open_members


@dataclass(frozen=True)
class _Scope:
    """What every per-class check needs to know about the whole directory."""

    interfaces: frozenset[str]
    by_name: Mapping[str, ast.ClassDef]
    sync_by_contract: Mapping[str, str]


def _is_sync_method(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Say whether a member is a public plain def or __call__, not a declaration or a stream."""
    if isinstance(function, ast.AsyncFunctionDef):
        return False
    if function.name.startswith("_") and function.name != "__call__":
        return False
    if {_tail_name(item) for item in function.decorator_list} & _PROPERTY_DECORATORS:
        return False
    return _tail_name(function.returns) not in _ASYNC_ITERATOR_RETURNS


def _method_violations(
    file: str,
    owner: str,
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    is_interface: bool,
    scope: _Scope,
) -> Iterator[tuple[str, str]]:
    """Yield the qualname and rule of each violation one class member commits."""
    qualname = f"{owner}.{function.name}"
    if _is_private(function.name):
        yield qualname, "private-name"
    if not _is_contract_function(function):
        yield qualname, "working-body"
    if _docstring_lines(function) > _METHOD_DOCSTRING_LINES:
        yield qualname, "method-docstring"
    if is_interface:
        if function.args.kwarg:
            yield qualname, "var-keyword"
        if (
            _is_sync_method(function)
            and f"{file}::{qualname}" not in scope.sync_by_contract
        ):
            yield qualname, "sync-method"


def _class_violations(
    file: str,
    qualname: str,
    node: ast.ClassDef,
    scope: _Scope,
    enums: frozenset[str],
) -> Iterator[tuple[str, str]]:
    """Yield the qualname and rule of each violation one class and its members commit."""
    is_interface = _is_interface(node, scope.interfaces)
    if not is_interface:
        yield qualname, "concrete-class"
    elif "Protocol" not in _base_names(node):
        if not _open_abstract_members(node.name, scope.by_name):
            yield qualname, "no-abstract-member"
    if _docstring_lines(node) > _CLASS_DOCSTRING_LINES:
        yield qualname, "class-docstring"
    own = {function.name for function in _functions_of(node)}
    names = _function_names(node, scope.by_name)
    for name in sorted(names):
        if f"a{name}" in names and own & {name, f"a{name}"}:
            yield f"{qualname}.{name}+a{name}", "sync-twin"
    for member in node.body:
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _method_violations(file, qualname, member, is_interface, scope)
        elif isinstance(member, ast.ClassDef):
            nested = f"{qualname}.{member.name}"
            yield nested, "working-body"
            if _is_private(member.name):
                yield nested, "private-name"
            yield from _class_violations(file, nested, member, scope, enums)
        else:
            bound = _bound_names(member)
            for name in bound:
                if _is_private(name):
                    yield f"{qualname}.{name}", "private-name"
            if not _is_class_member(member, enums):
                for key in [f"{qualname}.{name}" for name in bound] or [qualname]:
                    yield key, "working-body"


def _module_statements(tree: ast.Module) -> Iterator[ast.stmt]:
    """Yield the statements of a module, with an if TYPE_CHECKING block of imports opened up."""
    for statement in tree.body:
        if (
            isinstance(statement, ast.If)
            and ast.unparse(statement.test) in _TYPE_CHECKING_GUARDS
            and not statement.orelse
            and all(
                isinstance(item, (ast.Import, ast.ImportFrom))
                for item in statement.body
            )
        ):
            yield from statement.body
        else:
            yield statement


def _imported_modules(tree: ast.Module) -> set[str]:
    """Return the names plain imports bind: import a.b gives a, and import a.b as c gives c."""
    return {
        alias.asname or alias.name.split(".")[0]
        for statement in _module_statements(tree)
        if isinstance(statement, ast.Import)
        for alias in statement.names
    }


def _value_enum_names(tree: ast.Module, file: str) -> frozenset[str]:
    """Return the names a file's from-imports bind to a value enum (_VALUE_ENUMS).

    from fairlib.core.types import Taint binds Taint, and ... import Taint as T
    binds T. A name of the same spelling imported from any other module binds
    nothing.
    """
    names: set[str] = set()
    for statement in _module_statements(tree):
        if not isinstance(statement, ast.ImportFrom):
            continue
        module = _imported_module(statement, f"fairlib/core/interfaces/{file}")
        listed = _VALUE_ENUMS.get(module, frozenset())
        names.update(
            alias.asname or alias.name
            for alias in statement.names
            if alias.name in listed
        )
    return frozenset(names)


def _module_violations(
    file: str, text: str, tree: ast.Module, scope: _Scope
) -> Iterator[tuple[str, str]]:
    """Yield the qualname and rule of each violation one module commits."""
    if any(_is_private(part.removesuffix(".py")) for part in file.split("/")):
        yield MODULE, "private-file"
    if text.count("\n") + (0 if text.endswith("\n") else 1) > _FILE_LINES:
        yield MODULE, "file-length"
    modules = _imported_modules(tree)
    enums = _value_enum_names(tree, file)
    for statement in _module_statements(tree):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield statement.name, "module-function"
            if _is_private(statement.name):
                yield statement.name, "private-name"
            if not _is_contract_function(statement):
                yield statement.name, "working-body"
        elif isinstance(statement, ast.ClassDef):
            if _is_private(statement.name):
                yield statement.name, "private-name"
            yield from _class_violations(file, statement.name, statement, scope, enums)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names = _bound_names(statement)
            if "__all__" in names:
                if not _is_literal_all(statement):
                    yield MODULE, "module-statement"
                continue
            for name in names:
                if _is_private(name):
                    yield name, "private-name"
                if not _declares_a_type(statement, modules):
                    yield name, "module-binding"
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            for imported in _private_imports(statement):
                yield imported, "private-name"
        elif not _is_docstring(statement):
            yield MODULE, "module-statement"


def _imported_module(statement: ast.ImportFrom, file: str) -> str:
    """Return the dotted module a from-import reads, a relative one resolved against file."""
    if not statement.level:
        return statement.module or ""
    package = file.split("/")[:-1]
    base = package[: len(package) - statement.level + 1]
    return ".".join([*base, *([statement.module] if statement.module else [])])


def _contract_names(file: str, tree: ast.Module) -> frozenset[str]:
    """Return what an interface module may be read for: its own names and its siblings' contracts.

    Its own are its classes, functions and assignments. An import from anywhere else
    does not count: that name is read from where it lives.
    """
    names: set[str] = set()
    for statement in _module_statements(tree):
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(statement.name)
        elif isinstance(statement, ast.ImportFrom):
            module = _imported_module(statement, f"fairlib/core/interfaces/{file}")
            if module.startswith(f"{INTERFACE_PACKAGE}."):
                names.update(alias.asname or alias.name for alias in statement.names)
        else:
            names.update(_bound_names(statement))
    return frozenset(names)


def _dotted(node: ast.expr) -> str:
    """Return the text of a plain dotted read: a.b.c gives a.b.c, and f().c nothing."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Yield the nodes of a scope, a nested function's body left to that function."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(ast.iter_child_nodes(node))


def _interface_module_bindings(scope: ast.AST, file: str) -> dict[str, str]:
    """Return what a scope's imports bind to an interface module: the bound text and the module.

    from fairlib.core.interfaces import tools binds tools, and
    import fairlib.core.interfaces.tools binds its whole dotted path.
    """
    bindings: dict[str, str] = {}
    prefix = f"{INTERFACE_PACKAGE}."
    for node in _own_nodes(scope):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(prefix):
                    stem = alias.name.removeprefix(prefix)
                    bindings[alias.asname or alias.name] = stem
        elif (
            isinstance(node, ast.ImportFrom)
            and _imported_module(node, file) == INTERFACE_PACKAGE
        ):
            for alias in node.names:
                bindings[alias.asname or alias.name] = alias.name
    return bindings


def _reads_of_interface_names(
    file: str, tree: ast.Module
) -> Iterator[tuple[int, str, str]]:
    """Yield the line, interface module and name of each read a file makes through a module.

    Five forms read a name: a from-import, an attribute of an imported module, a
    from-import written inside a string (source a test or a tool writes to a file),
    a dotted path in a string (a patch target) and a name-to-module entry of a dict
    literal (a lazy export map). A read made through importlib is left to review.
    """
    prefix = f"{INTERFACE_PACKAGE}."
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _imported_module(node, file)
            if module.startswith(prefix):
                stem = module.removeprefix(prefix)
                for alias in node.names:
                    yield node.lineno, stem, alias.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for stem, listed in _EMBEDDED_IMPORT.findall(node.value):
                for item in listed.strip("()").split(","):
                    name = item.split("#")[0].split(" as ")[0].strip()
                    if name:
                        yield node.lineno, stem, name
            text = node.value.removeprefix(prefix)
            if text != node.value and text.count(".") == 1 and text.isascii():
                stem, name = text.split(".")
                if stem.isidentifier() and name.isidentifier():
                    yield node.lineno, stem, name
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if _is_text(value) and _is_text(key):
                    text = str(ast.literal_eval(value))
                    stem = text.removeprefix(prefix)
                    if stem != text and stem.isidentifier():
                        yield key.lineno, stem, str(ast.literal_eval(key))
    scopes = (
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for scope in [tree, *scopes]:
        bindings = _interface_module_bindings(scope, file)
        if bindings:
            for node in ast.walk(scope):
                if isinstance(node, ast.Attribute):
                    stem = bindings.get(_dotted(node.value))
                    if stem is not None and not _is_dunder(node.attr):
                        yield node.lineno, stem, node.attr


def reads_through_interfaces(
    sources: Mapping[str, str], interfaces: Mapping[str, str]
) -> list[str]:
    """Return a line for each read of a name through an interface module that does not hold it.

    Sources map a path relative to the repository to its text. Interfaces are read
    as read_interface_sources returns them, and a module not among them holds
    nothing, so a read through a deleted module is reported too.
    """
    defined = {
        file.removesuffix(".py").replace("/", "."): _contract_names(
            file, ast.parse(text)
        )
        for file, text in interfaces.items()
    }
    return sorted(
        f"{file}:{line}: {INTERFACE_PACKAGE}.{stem}.{name}"
        for file, text in sources.items()
        for line, stem, name in _reads_of_interface_names(file, ast.parse(text))
        if name not in defined.get(stem, frozenset())
    )


def read_source_trees(root: Path = REPOSITORY) -> dict[str, str]:
    """Return every Python file of the source trees by its path relative to root.

    This file is left out: its planted snippets read the stale paths on purpose.
    """
    return {
        path.relative_to(root).as_posix(): path.read_text("utf-8")
        for tree in SOURCE_TREES
        for path in sorted((root / tree).rglob("*.py"))
        if path != Path(__file__).resolve()
    }


def violations_in(
    sources: Mapping[str, str], sync_by_contract: Mapping[str, str] = SYNC_BY_CONTRACT
) -> set[str]:
    """Return every file::qualname::rule line a set of interface sources violates.

    Sources map a path relative to the directory to its text, and are read together
    because inheriting from an interface in another file counts as being an ABC.
    """
    trees = {file: ast.parse(text) for file, text in sources.items()}
    classes = [
        node
        for tree in trees.values()
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    ]
    interfaces = _interface_names(classes)
    scope = _Scope(
        interfaces=interfaces,
        by_name={
            node.name: node for node in classes if _is_interface(node, interfaces)
        },
        sync_by_contract=sync_by_contract,
    )
    return {
        f"{file}::{qualname}::{rule}"
        for file, tree in trees.items()
        for qualname, rule in _module_violations(file, sources[file], tree, scope)
    }


def new_violation_failures(found: set[str], allowed: list[str]) -> list[str]:
    """Describe each violation in the tree that the allowed list does not hold."""
    return [
        f"{line}\n    {RULES[line.rsplit('::', 1)[1]]} Fix it rather than list it."
        for line in sorted(found - set(allowed))
    ]


def stale_line_failures(found: set[str], allowed: list[str]) -> list[str]:
    """Describe each allowed line whose violation is gone from the tree."""
    return [
        f"{line}\n    This is no longer a violation. Delete this line in this change, "
        "so the list shrinks."
        for line in sorted(set(allowed) - found)
    ]


def ordering_failures(allowed: list[str]) -> list[str]:
    """Describe each duplicated line and each line out of sorted order."""
    repeated = [line for line, count in Counter(allowed).items() if count > 1]
    failures = [f"{line}\n    This line is listed more than once." for line in repeated]
    failures += [
        f"{after}\n    This line sorts before the line above it, {before}."
        for before, after in pairwise(allowed)
        if after < before
    ]
    return failures


def stale_sync_exemptions(
    sources: Mapping[str, str], sync_by_contract: Mapping[str, str]
) -> list[str]:
    """Return each exemption that does not name a member the sync rule would report."""
    found = violations_in(sources, sync_by_contract={})
    return sorted(key for key in sync_by_contract if f"{key}::sync-method" not in found)


def read_interface_sources(directory: Path = INTERFACES) -> dict[str, str]:
    """Return every Python file under the directory by its relative path, or fail if none."""
    paths = sorted(directory.rglob("*.py"))
    if not paths:
        pytest.fail(
            f"No Python file under {directory}, so every check compares nothing."
        )
    return {
        path.relative_to(directory).as_posix(): path.read_text("utf-8")
        for path in paths
    }


def read_allowed_lines() -> list[str]:
    """Return the allowed list in file order, without comments and blank lines."""
    lines = ALLOWED.read_text("utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def trigger(
    rule: str, label: str, qualname: str, source: str, file: str = "sample.py"
) -> Any:
    """A snippet that must report rule against qualname."""
    return pytest.param(rule, qualname, source, file, id=f"{rule}-{label}")


def clean(rule: str, label: str, source: str, file: str = "sample.py") -> Any:
    """A snippet that must not report rule at all."""
    return pytest.param(rule, source, file, id=f"{rule}-{label}")


def docstring_of(lines: int, indent: str = "    ") -> str:
    """Return a triple-quoted docstring statement of exactly that many lines."""
    body = f"\n{indent}".join(f"line {number}" for number in range(lines))
    return f'{indent}"""{body}"""\n'


TRIGGERS = [
    trigger("private-file", "private module", MODULE, "", file="_hidden.py"),
    trigger("private-file", "private directory", MODULE, "", file="_x/mod.py"),
    trigger("private-file", "private module in a folder", MODULE, "", file="sub/_m.py"),
    trigger(
        "concrete-class",
        "frozen dataclass on an abc",
        "A",
        "@dataclasses.dataclass(frozen=True)\nclass A(ABC):\n    x: int\n",
    ),
    trigger("concrete-class", "enum", "A", "class A(Enum):\n    X = 1\n"),
    trigger(
        "concrete-class",
        "subclass of a local model mixed with abc",
        "B",
        "class A(BaseModel):\n    x: int\nclass B(A, ABC):\n    y: int\n",
    ),
    trigger("concrete-class", "no bases", "A", "class A:\n    x: int\n"),
    trigger("concrete-class", "unknown base", "A", "class A(Elsewhere):\n    x: int\n"),
    trigger(
        "concrete-class", "nested", "A.B", "class A(ABC):\n    class B:\n        pass\n"
    ),
    trigger("concrete-class", "abc with dict", "A", "class A(ABC, dict):\n    pass\n"),
    trigger(
        "concrete-class",
        "aliased pydantic with abc",
        "A",
        "from pydantic import BaseModel as Base\nclass A(ABC, Base):\n    pass\n",
    ),
    trigger("concrete-class", "generic alone", "A", "class A(Generic[T]):\n    pass\n"),
    trigger(
        "concrete-class",
        "another metaclass",
        "A",
        "class A(metaclass=Custom):\n    pass\n",
    ),
    trigger(
        "concrete-class", "class keyword", "A", "class A(ABC, flag=True):\n    pass\n"
    ),
    trigger("concrete-class", "define", "A", "@define\nclass A(ABC):\n    pass\n"),
    trigger(
        "concrete-class",
        "register with a call",
        "A",
        "@register(compute())\nclass A(ABC):\n    pass\n",
    ),
    trigger("module-binding", "constant", "LIMIT", "LIMIT = 200\n"),
    trigger(
        "module-binding",
        "annotated table",
        "NAMES",
        "NAMES: tuple[str, ...] = ('a',)\n",
    ),
    trigger("module-binding", "logger", "logger", "logger = get_logger(__name__)\n"),
    trigger(
        "module-binding",
        "union of constants",
        "ALL",
        "ALL = FIRST_NAMES | SECOND_NAMES\n",
    ),
    trigger("module-binding", "table lookup", "ONE", "ONE = TABLE['one']\n"),
    trigger("module-binding", "tuple target", "b", "a, b = 1, 2\n"),
    trigger("module-binding", "dunder", "__version__", "__version__ = '1'\n"),
    trigger("module-binding", "attribute alias", "Limit", "Limit = Settings.Limit\n"),
    trigger(
        "module-binding",
        "attribute alias of an imported name",
        "Limit",
        "from m import Settings\nLimit = Settings.Limit[int]\n",
    ),
    trigger("module-binding", "subscript of a call", "A", "A = Make()[int]\n"),
    trigger("module-binding", "attribute target", "Registry.x", "Registry.x = Foo\n"),
    trigger("module-binding", "augmented", "LIMIT", "LIMIT += 1\n"),
    trigger(
        "module-binding", "declared alias of a call", "V", "V: TypeAlias = compute()\n"
    ),
    trigger("module-statement", "bare call", MODULE, "setup()\n"),
    trigger("module-statement", "walrus", MODULE, "(x := 1)\n"),
    trigger("module-statement", "assert", MODULE, "assert FLAG\n"),
    trigger("module-statement", "del", MODULE, "del x\n"),
    trigger(
        "module-statement", "match", MODULE, "match x:\n    case _:\n        pass\n"
    ),
    trigger("module-statement", "guard", MODULE, "if FLAG:\n    LIMIT = 1\n"),
    trigger(
        "module-statement",
        "try around an import",
        MODULE,
        "try:\n    import m\nexcept ImportError:\n    pass\n",
    ),
    trigger(
        "module-statement",
        "binding under type checking",
        MODULE,
        "if TYPE_CHECKING:\n    LIMIT = 1\n",
    ),
    trigger(
        "module-statement",
        "else under type checking",
        MODULE,
        "if TYPE_CHECKING:\n    import m\nelse:\n    m = None\n",
    ),
    trigger(
        "module-statement",
        "comprehension in all",
        MODULE,
        "__all__ = [name for name in NAMES]\n",
    ),
    trigger("module-statement", "all extended", MODULE, "__all__ += ['A']\n"),
    trigger("module-function", "function", "f", "def f() -> None: ...\n"),
    trigger("module-function", "coroutine", "f", "async def f() -> None: ...\n"),
    trigger(
        "module-function", "module dunder", "__getattr__", "def __getattr__(n): ...\n"
    ),
    trigger("private-name", "constant", "_LIMIT", "_LIMIT = 1\n"),
    trigger("private-name", "typevar", "_T", "_T = TypeVar('_T')\n"),
    trigger("private-name", "function", "_f", "def _f() -> None: ...\n"),
    trigger("private-name", "class", "_A", "class _A(ABC):\n    pass\n"),
    trigger("private-name", "method", "A._m", "class A(ABC):\n    def _m(self): ...\n"),
    trigger(
        "private-name",
        "mangled method",
        "A.__m",
        "class A(ABC):\n    def __m(self): ...\n",
    ),
    trigger("private-name", "class attribute", "A._x", "class A(ABC):\n    _x = 1\n"),
    trigger(
        "private-name", "annotated attribute", "A._x", "class A(ABC):\n    _x: int\n"
    ),
    trigger(
        "private-name",
        "nested class",
        "A._B",
        "class A(ABC):\n    class _B(ABC): ...\n",
    ),
    trigger("private-name", "imported name", "import:m._f", "from m import _f\n"),
    trigger(
        "private-name", "alias to private", "import:m.f", "from m import f as _f\n"
    ),
    trigger(
        "private-name", "from a private module", "import:._m.f", "from ._m import f\n"
    ),
    trigger("private-name", "private module", "import:_m", "import _m\n"),
    trigger(
        "private-name",
        "under type checking",
        "import:m._f",
        "if TYPE_CHECKING:\n    from m import _f\n",
    ),
    trigger(
        "working-body",
        "delegation",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return self.x()\n",
    ),
    trigger(
        "working-body",
        "dunder init",
        "A.__init__",
        "class A(ABC):\n    def __init__(self):\n        self.x = 1\n",
    ),
    trigger(
        "working-body",
        "a statement before the raise",
        "A.m",
        "class A(ABC):\n    def m(self):\n        x = 1\n        raise E(x)\n",
    ),
    trigger(
        "working-body",
        "computed return",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return 1 + 1\n",
    ),
    trigger(
        "working-body",
        "filled container",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return [1]\n",
    ),
    trigger(
        "working-body",
        "a call with arguments",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return frozenset(x)\n",
    ),
    trigger("working-body", "module function", "f", "def f():\n    return g()\n"),
    trigger(
        "working-body",
        "return of a sentinel",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return NotImplemented\n",
    ),
    trigger(
        "working-body",
        "negative name",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return -x\n",
    ),
    trigger(
        "working-body",
        "tuple with a name",
        "A.m",
        "class A(ABC):\n    def m(self):\n        return ('a', x)\n",
    ),
    trigger(
        "working-body",
        "raise of a factory",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise build('x')\n",
    ),
    trigger(
        "working-body",
        "raise of a held object",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise self.error\n",
    ),
    trigger(
        "working-body",
        "bare raise",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise\n",
    ),
    trigger(
        "working-body",
        "raise with a computed argument",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise E(compute())\n",
    ),
    trigger(
        "working-body",
        "raise with a computed keyword",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise E(x=compute())\n",
    ),
    trigger(
        "working-body",
        "raise with a computed cause",
        "A.m",
        "class A(ABC):\n    def m(self):\n        raise E('x') from compute()\n",
    ),
    trigger(
        "working-body",
        "computed attribute",
        "A.x",
        "class A(ABC):\n    x = compute()\n",
    ),
    trigger(
        "working-body",
        "annotated computed attribute",
        "A.x",
        "class A(ABC):\n    x: int = compute()\n",
    ),
    trigger("working-body", "filled list", "A.x", "class A(ABC):\n    x = [1]\n"),
    trigger(
        "working-body", "attribute read", "A.x", "class A(ABC):\n    x = Other.VALUE\n"
    ),
    trigger(
        "working-body",
        "member of an imported class that is no value enum",
        "A.x",
        "from fairlib.core.config import Settings\n"
        "class A(ABC):\n    x = Settings.LIMIT\n",
    ),
    trigger(
        "working-body",
        "value enum name imported from elsewhere",
        "A.x",
        "from other import Taint\nclass A(ABC):\n    x = Taint.CLEAN\n",
    ),
    trigger(
        "working-body",
        "value enum called",
        "A.x",
        'from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint("clean")\n',
    ),
    trigger(
        "working-body",
        "value enum subscripted",
        "A.x",
        'from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint["CLEAN"]\n',
    ),
    trigger(
        "working-body",
        "attribute of a value enum member",
        "A.x",
        "from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint.CLEAN.value\n",
    ),
    trigger(
        "working-body",
        "value enum's member table",
        "A.x",
        "from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint.__members__\n",
    ),
    trigger(
        "working-body",
        "value enum's class dict",
        "A.x",
        "from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint.__dict__\n",
    ),
    trigger(
        "working-body",
        "value enum's method",
        "A.x",
        "from fairlib.core.types import Taint\nclass A(ABC):\n    x = Taint.mro\n",
    ),
    trigger(
        "working-body", "attribute target", "A.b.c", "class A(ABC):\n    b.c = 1\n"
    ),
    trigger(
        "working-body",
        "filled slots",
        "A.__slots__",
        'class A(ABC):\n    __slots__ = ("_a",)\n',
    ),
    trigger(
        "working-body", "bare call in a class", "A", "class A(ABC):\n    setup()\n"
    ),
    trigger(
        "working-body",
        "guard in a class",
        "A",
        "class A(ABC):\n    if FLAG:\n        x = 1\n",
    ),
    trigger(
        "working-body",
        "nested interface",
        "A.B",
        "class A(ABC):\n    class B(ABC):\n        pass\n",
    ),
    trigger(
        "working-body",
        "cached property",
        "A.x",
        "class A(ABC):\n    @cached_property\n    def x(self): ...\n",
    ),
    trigger(
        "working-body",
        "decorator with a call",
        "A.m",
        "class A(ABC):\n    @register(compute())\n    async def m(self): ...\n",
    ),
    trigger(
        "working-body",
        "setter of a dotted name",
        "A.x",
        "class A(ABC):\n    @a.x.setter\n    def x(self, v): ...\n",
    ),
    trigger(
        "working-body",
        "call as a default",
        "A.m",
        "class A(ABC):\n    async def m(self, x=compute()): ...\n",
    ),
    trigger(
        "working-body",
        "call as a keyword-only default",
        "A.m",
        "class A(ABC):\n    async def m(self, *, x=compute()): ...\n",
    ),
    trigger(
        "working-body",
        "empty factory as a default",
        "A.m",
        "class A(ABC):\n    async def m(self, x=frozenset()): ...\n",
    ),
    trigger(
        "working-body",
        "attribute of a call as a default",
        "A.m",
        "class A(ABC):\n    async def m(self, x=compute().y): ...\n",
    ),
    trigger(
        "no-abstract-member",
        "declared attributes only",
        "A",
        "class A(ABC):\n    x: int\n",
    ),
    trigger(
        "no-abstract-member",
        "defaults only",
        "A",
        "class A(ABC):\n    async def m(self):\n        return None\n",
    ),
    trigger(
        "no-abstract-member",
        "subclass that closes the inherited member",
        "B",
        "class A(ABC):\n    @abstractmethod\n    async def m(self): ...\n"
        "class B(A):\n    async def m(self):\n        return None\n",
    ),
    trigger(
        "sync-twin",
        "x and ax",
        "A.run+arun",
        "class A(ABC):\n    def run(self): ...\n    async def arun(self): ...\n",
    ),
    trigger(
        "sync-twin",
        "stream and astream",
        "A.stream+astream",
        "class A(ABC):\n"
        "    def stream(self) -> Iterator[int]: ...\n"
        "    def astream(self) -> AsyncIterator[int]: ...\n",
    ),
    trigger(
        "sync-twin",
        "sync form beside an inherited async form",
        "B.run+arun",
        "class A(ABC):\n    @abstractmethod\n    async def arun(self): ...\n"
        "class B(A):\n    def run(self): ...\n",
    ),
    trigger(
        "sync-twin",
        "async form beside an inherited sync form",
        "B.run+arun",
        "class A(ABC):\n    @abstractmethod\n    def run(self): ...\n"
        "class B(A):\n    async def arun(self): ...\n",
    ),
    trigger(
        "sync-twin",
        "form from a grandparent",
        "C.run+arun",
        "class A(ABC):\n    @abstractmethod\n    async def arun(self): ...\n"
        "class B(A):\n    x: int\n"
        "class C(B):\n    def run(self): ...\n",
    ),
    trigger(
        "sync-method",
        "abstract def",
        "A.m",
        "class A(ABC):\n    @abstractmethod\n    def m(self): ...\n",
    ),
    trigger(
        "sync-method",
        "classmethod",
        "A.m",
        "class A(ABC):\n    @classmethod\n    def m(cls): ...\n",
    ),
    trigger(
        "sync-method",
        "protocol def",
        "A.m",
        "class A(Protocol):\n    def m(self): ...\n",
    ),
    trigger(
        "sync-method",
        "optional async iterator",
        "A.m",
        "class A(ABC):\n    def m(self) -> Optional[AsyncIterator[int]]: ...\n",
    ),
    trigger(
        "sync-method",
        "sync iterator",
        "A.m",
        "class A(ABC):\n    def m(self) -> Iterator[int]: ...\n",
    ),
    trigger(
        "sync-method",
        "subclass of an interface",
        "B.m",
        "class A(ABC):\n    @abstractmethod\n    async def n(self): ...\n"
        "class B(A):\n    def m(self): ...\n",
    ),
    trigger(
        "sync-method",
        "sync call",
        "A.__call__",
        "class A(Protocol):\n    def __call__(self, x: int) -> int: ...\n",
    ),
    trigger(
        "var-keyword",
        "async method",
        "A.m",
        "class A(ABC):\n    async def m(self, **kwargs: object): ...\n",
    ),
    trigger(
        "var-keyword",
        "dunder",
        "A.__init__",
        "class A(ABC):\n    def __init__(self, **options: object): ...\n",
    ),
    trigger("file-length", "151 lines", MODULE, "# line\n" * 151),
    trigger(
        "file-length",
        "151 lines, no final newline",
        MODULE,
        "# line\n" * 150 + "# line",
    ),
    trigger("class-docstring", "16 lines", "A", "class A(ABC):\n" + docstring_of(16)),
    trigger(
        "method-docstring",
        "11 lines",
        "A.m",
        "class A(ABC):\n    async def m(self):\n" + docstring_of(11, indent="        "),
    ),
]

CLEANS = [
    clean("private-file", "public module", "", file="tools.py"),
    clean("private-file", "package init", "", file="__init__.py"),
    clean("private-file", "public folder", "", file="sub/mod.py"),
    clean("concrete-class", "abc", "class A(ABC):\n    pass\n"),
    clean("concrete-class", "qualified abc", "class A(abc.ABC):\n    pass\n"),
    clean("concrete-class", "generic abc", "class A(Generic[T], ABC):\n    pass\n"),
    clean("concrete-class", "abc metaclass", "class A(metaclass=ABCMeta):\n    pass\n"),
    clean("concrete-class", "protocol", "class A(Protocol):\n    pass\n"),
    clean(
        "concrete-class", "qualified protocol", "class A(typing.Protocol):\n    pass\n"
    ),
    clean("concrete-class", "generic protocol", "class A(Protocol[T]):\n    pass\n"),
    clean(
        "concrete-class",
        "interface subclass",
        "class A(ABC):\n    pass\nclass B(A):\n    pass\n",
    ),
    clean(
        "concrete-class",
        "subclass declared first",
        "class B(A):\n    pass\nclass A(ABC):\n    pass\n",
    ),
    clean(
        "concrete-class",
        "generic of a local interface",
        "class A(ABC):\n    pass\nclass B(A[T]):\n    pass\n",
    ),
    clean(
        "concrete-class",
        "runtime checkable",
        "@runtime_checkable\nclass A(Protocol):\n    pass\n",
    ),
    clean("concrete-class", "final", "@typing.final\nclass A(ABC):\n    pass\n"),
    clean("module-binding", "typevar", "T = TypeVar('T')\n"),
    clean(
        "module-binding", "qualified typevar", "T = typing.TypeVar('T', bound=int)\n"
    ),
    clean(
        "module-binding", "callable alias", "Run = Callable[[int], Awaitable[int]]\n"
    ),
    clean("module-binding", "pipe alias", "Context = First | Second | None\n"),
    clean("module-binding", "builtin generic alias", "Table = dict[str, int]\n"),
    clean("module-binding", "declared alias", "Value: TypeAlias = 'str | int'\n"),
    clean("module-binding", "quoted declared alias", "Value: 'TypeAlias' = int\n"),
    clean("module-binding", "name alias", "Value = Other\n"),
    clean(
        "module-binding",
        "alias through an imported module",
        "import typing\nimport collections.abc as cabc\n"
        "A = typing.Optional[int]\nB = cabc.Callable[[int], int]\n",
    ),
    # A subscript of a capitalized name reads the same as a forward-reference alias.
    clean(
        "module-binding", "subscript of a capitalized name", "Default = Registry['x']\n"
    ),
    clean("module-binding", "dunder all", "__all__ = ['A']\n"),
    clean(
        "module-binding", "attribute docstring", 'T = TypeVar("T")\n"""What T is."""\n'
    ),
    clean("module-binding", "class attribute", "class A(ABC):\n    x = 1\n"),
    clean("module-statement", "docstring", '"""A module."""\n'),
    clean("module-statement", "imports", "import m\nfrom n import f\n"),
    clean(
        "module-statement",
        "imports under type checking",
        "if typing.TYPE_CHECKING:\n    import m\n    from n import f\n",
    ),
    clean("module-statement", "tuple all", "__all__ = ('A', 'B')\n"),
    clean("module-statement", "annotated all", "__all__: list[str] = ['A']\n"),
    clean("module-function", "no function", "class A(ABC):\n    def m(self): ...\n"),
    clean("private-name", "future import", "from __future__ import annotations\n"),
    clean("private-name", "public import", "from m import f\nimport m\n"),
    clean("private-name", "public alias", "from m import f as g\n"),
    clean(
        "private-name", "dunder method", "class A(ABC):\n    def __call__(self): ...\n"
    ),
    clean(
        "private-name",
        "public members",
        "class A(ABC):\n    x: int\n    def m(self): ...\n",
    ),
    clean(
        "private-name",
        "instance attribute, which working-body reports",
        "class A(ABC):\n    def __init__(self):\n        self._x = 1\n",
    ),
    clean(
        "working-body",
        "abstract with a docstring only",
        'class A(ABC):\n    @abstractmethod\n    async def m(self):\n        """Do it."""\n',
    ),
    clean("working-body", "pass", "class A(ABC):\n    def m(self):\n        pass\n"),
    clean(
        "working-body",
        "member of an imported value enum",
        "from fairlib.core.types import Taint\n"
        "class A(ABC):\n    x: Taint = Taint.UNTRUSTED\n",
    ),
    clean(
        "working-body",
        "member of a value enum imported under another name",
        "from fairlib.core.types import Taint as Trust\n"
        "class A(ABC):\n    x = Trust.CLEAN\n",
    ),
    clean(
        "working-body",
        "typed refusal",
        'class A(ABC):\n    async def m(self):\n        raise ConfigurationError("no")\n',
    ),
    clean(
        "working-body",
        "return none",
        "class A(ABC):\n    def m(self):\n        return None\n",
    ),
    clean(
        "working-body",
        "bare return",
        "class A(ABC):\n    def m(self):\n        return\n",
    ),
    clean(
        "working-body",
        "return empty tuple",
        "class A(ABC):\n    def m(self):\n        return ()\n",
    ),
    clean(
        "working-body",
        "return empty dict",
        "class A(ABC):\n    def m(self):\n        return {}\n",
    ),
    clean(
        "working-body",
        "return empty frozenset",
        "class A(ABC):\n    def m(self):\n        return frozenset()\n",
    ),
    clean(
        "working-body",
        "return a negative number",
        "class A(ABC):\n    def m(self):\n        return -1\n",
    ),
    clean(
        "working-body",
        "return a tuple of constants",
        "class A(ABC):\n    def m(self):\n        return ('a', -1, ('b',))\n",
    ),
    clean(
        "working-body",
        "raise a class name",
        "class A(ABC):\n    def m(self):\n        raise NotImplementedError\n",
    ),
    clean(
        "working-body",
        "raise with plain arguments",
        "class A(ABC):\n    def m(self):\n"
        "        raise E('no', x, self.y, -1, z=self.w)\n",
    ),
    clean(
        "working-body",
        "raise with the f-string a refusal writes",
        "class A(ABC):\n    def m(self):\n"
        "        raise E(f'{type(self).__name__} does not')\n",
    ),
    clean("working-body", "declared attribute", "class A(ABC):\n    x: int\n"),
    clean(
        "working-body",
        "classvar constant",
        'class A(ABC):\n    x: ClassVar[str] = "none"\n',
    ),
    clean(
        "working-body",
        "tuple of constants",
        'class A(ABC):\n    x = ("a", 1)\n    y: tuple[str, ...] = ("a",)\n',
    ),
    clean("working-body", "unannotated constant", "class A(ABC):\n    x = -1\n"),
    clean(
        "working-body",
        "empty factory attribute",
        "class A(ABC):\n    x: frozenset[str] = frozenset()\n",
    ),
    clean("working-body", "empty slots", "class A(ABC):\n    __slots__ = ()\n"),
    clean(
        "working-body",
        "attribute docstring",
        'class A(ABC):\n    x: int\n    """What x is."""\n',
    ),
    clean("working-body", "placeholder body", "class A(ABC):\n    ...\n"),
    clean(
        "working-body",
        "allowed decorators",
        "class A(ABC):\n"
        "    @abc.abstractmethod\n    async def a(self): ...\n"
        "    @property\n    def b(self): ...\n"
        "    @b.setter\n    def b(self, v): ...\n"
        "    @classmethod\n    async def c(cls): ...\n"
        "    @staticmethod\n    async def d(): ...\n"
        "    @overload\n    async def e(self): ...\n",
    ),
    clean(
        "working-body",
        "plain defaults",
        "class A(ABC):\n"
        "    async def m(self, a=1, b=-1, c=None, d=(), e=NAME, *, f=SideEffect.READ_ONLY): ...\n",
    ),
    clean(
        "no-abstract-member",
        "qualified abstract method",
        "class A(ABC):\n    @abc.abstractmethod\n    async def m(self): ...\n",
    ),
    clean(
        "no-abstract-member",
        "abstract property",
        "class A(ABC):\n    @property\n    @abstractmethod\n    def x(self): ...\n",
    ),
    clean("no-abstract-member", "protocol", "class A(Protocol):\n    x: int\n"),
    clean("no-abstract-member", "dataclass", "@dataclass\nclass A:\n    x: int\n"),
    clean(
        "no-abstract-member",
        "inherits an open member",
        "class A(ABC):\n    @abstractmethod\n    async def m(self): ...\n"
        "class B(A):\n    x: int\n",
    ),
    clean("sync-twin", "async only", "class A(ABC):\n    async def arun(self): ...\n"),
    clean(
        "sync-twin",
        "async context manager",
        "class A(ABC):\n"
        "    def __enter__(self): ...\n"
        "    async def __aenter__(self): ...\n",
    ),
    clean(
        "sync-twin",
        "subclass adding neither form",
        "class A(ABC):\n    @abstractmethod\n    async def arun(self): ...\n"
        "class B(A):\n    x: int\n",
    ),
    clean("sync-method", "coroutine", "class A(ABC):\n    async def m(self): ...\n"),
    clean(
        "sync-method",
        "plain astream",
        "class A(ABC):\n    def astream(self) -> AsyncIterator[int]: ...\n",
    ),
    clean(
        "sync-method",
        "quoted async generator",
        "class A(ABC):\n    def m(self) -> 'typing.AsyncGenerator[int, None]': ...\n",
    ),
    clean(
        "sync-method",
        "property",
        "class A(ABC):\n    @property\n    def x(self): ...\n",
    ),
    clean(
        "sync-method",
        "setter",
        "class A(ABC):\n    @x.setter\n    def x(self, v): ...\n",
    ),
    clean("sync-method", "private", "class A(ABC):\n    def _m(self): ...\n"),
    clean("sync-method", "dunder", "class A(ABC):\n    def __repr__(self): ...\n"),
    clean(
        "sync-method",
        "async call",
        "class A(Protocol):\n    async def __call__(self, x: int) -> int: ...\n",
    ),
    clean(
        "sync-method",
        "call that returns a stream",
        "class A(Protocol):\n    def __call__(self) -> AsyncIterator[int]: ...\n",
    ),
    clean("sync-method", "concrete class", "class A:\n    def m(self): ...\n"),
    clean(
        "var-keyword", "star args", "class A(ABC):\n    async def m(self, *args): ...\n"
    ),
    clean("var-keyword", "concrete class", "class A:\n    def m(self, **kw): ...\n"),
    clean("file-length", "150 lines", "# line\n" * 150),
    clean("class-docstring", "15 lines", "class A(ABC):\n" + docstring_of(15)),
    clean(
        "method-docstring",
        "10 lines",
        "class A(ABC):\n    async def m(self):\n" + docstring_of(10, indent="        "),
    ),
]

CONFORMING_INTERFACE = '''"""One contract with every allowed form."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, ClassVar, Protocol, TypeVar, runtime_checkable

from fairlib.core.errors import ConfigurationError

if TYPE_CHECKING:
    from fairlib.core.types import Side

__all__ = ["Scorer", "Backend", "Runner"]

T = TypeVar("T")

Scorer = Callable[[str], Awaitable[float]]
"""One stateless operation, declared as a callable."""


class Backend(ABC):
    """Stores and serves one thing."""

    __slots__ = ()

    name: str
    side_effect: ClassVar[str] = "none"
    modes: ClassVar[tuple[str, ...]] = ("fast", "slow")
    retries = -1
    """How many retries, where -1 leaves it to the caller."""

    @property
    @abstractmethod
    def kind(self) -> str:
        """Name the kind."""

    @abstractmethod
    async def fetch(self, key: str, side: Side = Side.READ_ONLY) -> str:
        """Return the value of key."""

    @abstractmethod
    def astream(self, key: str) -> AsyncIterator[str]:
        """Yield the parts of key."""

    async def refuse(self) -> None:
        """Refuse by default."""
        raise ConfigurationError("this backend does not refuse")

    async def is_ready(self) -> bool:
        """Answer a constant by default."""
        return False

    @property
    def limit(self) -> int:
        """Declare no limit."""
        return 0


@runtime_checkable
class Runner(Protocol):
    """Runs something."""

    async def __call__(self, value: str) -> str: ...
'''


def test_a_conforming_interface_reports_nothing() -> None:
    assert violations_in({"backend.py": CONFORMING_INTERFACE}) == set()


@pytest.mark.parametrize(("rule", "qualname", "source", "file"), TRIGGERS)
def test_a_snippet_triggers_its_rule(
    rule: str, qualname: str, source: str, file: str
) -> None:
    found = violations_in({file: source})
    assert f"{file}::{qualname}::{rule}" in found, f"got {sorted(found)}"


@pytest.mark.parametrize(("rule", "source", "file"), CLEANS)
def test_a_snippet_does_not_trigger_the_rule(rule: str, source: str, file: str) -> None:
    found = violations_in({file: source})
    assert not [line for line in found if line.endswith(f"::{rule}")], (
        f"got {sorted(found)}"
    )


def test_every_rule_has_a_trigger_and_a_clean_snippet() -> None:
    assert {row.values[0] for row in TRIGGERS} == set(RULES)
    assert {row.values[0] for row in CLEANS} == set(RULES)


def test_a_sibling_interface_in_another_file_counts_as_abc() -> None:
    sources = {
        "base.py": "class Base(ABC):\n    @abstractmethod\n    async def m(self): ...\n",
        "child.py": "from fairlib.core.interfaces.base import Base\nclass Child(Base):\n    x: int\n",
    }
    assert violations_in(sources) == set()


def test_a_subclass_of_a_twin_that_adds_neither_form_is_not_reported_again() -> None:
    source = (
        "class A(ABC):\n    def run(self): ...\n    async def arun(self): ...\n"
        "class B(A):\n    x: int\n"
    )
    found = violations_in({"sample.py": source})
    assert "sample.py::A.run+arun::sync-twin" in found
    assert "sample.py::B.run+arun::sync-twin" not in found


def test_a_plain_class_named_like_an_interface_elsewhere_stays_concrete() -> None:
    sources = {
        "base.py": "class Same(ABC):\n    @abstractmethod\n    async def m(self): ...\n",
        "other.py": "class Same:\n    x: int\n",
    }
    assert violations_in(sources) == {"other.py::Same::concrete-class"}


def test_the_reader_walks_subdirectories(tmp_path: Path) -> None:
    (tmp_path / "_x").mkdir()
    (tmp_path / "_x" / "mod.py").write_text("", "utf-8")
    assert list(read_interface_sources(tmp_path)) == ["_x/mod.py"]


def test_a_missing_interface_directory_fails_instead_of_checking_nothing(
    tmp_path: Path,
) -> None:
    with pytest.raises(pytest.fail.Exception, match="moved"):
        read_interface_sources(tmp_path / "moved")


def test_a_listed_sync_member_is_exempt_from_sync_method_alone() -> None:
    source = "class A(ABC):\n    @abstractmethod\n    def m(self, **kw): ...\n"
    exempt = {"sample.py::A.m": "Pure lookup that does no I/O."}
    assert violations_in({"sample.py": source}, sync_by_contract=exempt) == {
        "sample.py::A.m::var-keyword"
    }
    assert "sample.py::A.m::sync-method" in violations_in({"sample.py": source})


def test_a_sync_exemption_that_names_nothing_is_stale() -> None:
    source = "class A(ABC):\n    @abstractmethod\n    async def m(self): ...\n"
    exempt = {
        "sample.py::A.m": "No longer sync.",
        "sample.py::A.gone": "No longer there.",
    }
    assert stale_sync_exemptions({"sample.py": source}, exempt) == sorted(exempt)


def test_a_planted_new_violation_and_stale_line_both_fail_the_comparison() -> None:
    allowed = ["kept.py::A::concrete-class", "gone.py::B.m::working-body"]
    found = {"kept.py::A::concrete-class", "fresh.py::LIMIT::module-binding"}

    new = new_violation_failures(found, allowed)
    assert len(new) == 1
    assert "fresh.py::LIMIT::module-binding" in new[0]
    assert RULES["module-binding"] in new[0]
    assert "Fix it rather than list it" in new[0]

    stale = stale_line_failures(found, allowed)
    assert len(stale) == 1
    assert "gone.py::B.m::working-body" in stale[0]
    assert "Delete this line in this change" in stale[0]


def test_a_matching_list_passes_the_comparison() -> None:
    lines = ["a.py::A::concrete-class"]
    assert new_violation_failures(set(lines), lines) == []
    assert stale_line_failures(set(lines), lines) == []


def test_an_unsorted_or_duplicated_list_fails() -> None:
    assert ordering_failures(["a", "b"]) == []
    assert ordering_failures(["b", "a"]) != []
    assert ordering_failures(["a", "a"]) != []


def test_every_current_violation_is_on_the_allowed_list() -> None:
    failures = new_violation_failures(
        violations_in(read_interface_sources()), read_allowed_lines()
    )
    assert not failures, "\n".join(failures)


def test_every_allowed_line_still_names_a_violation() -> None:
    failures = stale_line_failures(
        violations_in(read_interface_sources()), read_allowed_lines()
    )
    assert not failures, "\n".join(failures)


def test_the_allowed_list_is_sorted_without_duplicates() -> None:
    failures = ordering_failures(read_allowed_lines())
    assert not failures, "\n".join(failures)


def test_every_sync_exemption_names_a_sync_member_with_a_one_line_reason() -> None:
    assert stale_sync_exemptions(read_interface_sources(), SYNC_BY_CONTRACT) == []
    for reason in SYNC_BY_CONTRACT.values():
        assert reason.strip() and "\n" not in reason


THROUGH_INTERFACE = {
    "tools.py": "from fairlib.core.types import SideEffect\n"
    "from fairlib.core.interfaces.base import Sibling\n"
    "from .base import Other as Renamed\n"
    "class AbstractTool(ABC):\n    pass\n"
    "LIMIT: int = 1\n"
}


@pytest.mark.parametrize(
    ("source", "file"),
    [
        pytest.param(
            "from fairlib.core.interfaces.tools import SideEffect\n",
            "sample.py",
            id="from-import",
        ),
        pytest.param(
            "def f():\n    from fairlib.core.interfaces.tools import SideEffect\n",
            "sample.py",
            id="from-import in a function",
        ),
        pytest.param(
            "if TYPE_CHECKING:\n    from fairlib.core.interfaces.tools import SideEffect\n",
            "sample.py",
            id="from-import under type checking",
        ),
        pytest.param(
            "from .tools import SideEffect\n",
            "fairlib/core/interfaces/memory.py",
            id="relative sibling",
        ),
        pytest.param(
            "from ..interfaces.tools import SideEffect\n",
            "fairlib/core/sub/events.py",
            id="relative through the package",
        ),
        pytest.param(
            "from fairlib.core.interfaces.gone import SideEffect\n",
            "sample.py",
            id="module that no longer exists",
        ),
        pytest.param(
            "from fairlib.core.interfaces import tools\ntools.SideEffect\n",
            "sample.py",
            id="attribute of a module from the package",
        ),
        pytest.param(
            "import fairlib.core.interfaces.tools as t\nt.SideEffect\n",
            "sample.py",
            id="attribute of an aliased module",
        ),
        pytest.param(
            "import fairlib.core.interfaces.tools\n"
            "fairlib.core.interfaces.tools.SideEffect\n",
            "sample.py",
            id="attribute of the dotted module",
        ),
        pytest.param(
            "def f():\n"
            "    from fairlib.core.interfaces import tools\n"
            "    tools.SideEffect\n",
            "sample.py",
            id="attribute of a module imported in a function",
        ),
        pytest.param(
            'patch("fairlib.core.interfaces.tools.SideEffect")\n',
            "sample.py",
            id="dotted string",
        ),
        pytest.param(
            'SOURCE = """\nfrom fairlib.core.interfaces.tools import SideEffect\n"""\n',
            "sample.py",
            id="import written in a string",
        ),
        pytest.param(
            'SOURCE = """\nfrom fairlib.core.interfaces.tools import (\n'
            '    AbstractTool,\n    SideEffect as Effect,  # a note\n)\n"""\n',
            "sample.py",
            id="parenthesized import written in a string",
        ),
        pytest.param(
            'SOURCE = f"""\nfrom fairlib.core.interfaces.tools import SideEffect\n{1}"""\n',
            "sample.py",
            id="import written in an f-string",
        ),
        pytest.param(
            '_LAZY = {"SideEffect": "fairlib.core.interfaces.tools"}\n',
            "sample.py",
            id="lazy export map entry",
        ),
    ],
)
def test_a_planted_read_through_an_interface_is_reported(
    source: str, file: str
) -> None:
    found = reads_through_interfaces({file: source}, THROUGH_INTERFACE)
    assert len(found) == 1, found
    assert found[0].startswith(f"{file}:")
    assert found[0].endswith(".SideEffect")


def test_a_star_import_through_an_interface_is_reported() -> None:
    source = "from fairlib.core.interfaces.tools import *\n"
    assert reads_through_interfaces({"sample.py": source}, THROUGH_INTERFACE) == [
        "sample.py:1: fairlib.core.interfaces.tools.*"
    ]


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "from fairlib.core.interfaces.tools import AbstractTool, LIMIT\n",
            id="names the module defines",
        ),
        pytest.param(
            "from fairlib.core.types import SideEffect\n", id="the value type's home"
        ),
        pytest.param(
            "from fairlib.core.interfaces.tools import Sibling, Renamed\n",
            id="contracts the module holds from a sibling interface",
        ),
        pytest.param(
            "from fairlib.core.interfaces import tools\ntools.AbstractTool\n",
            id="attribute the module defines",
        ),
        pytest.param(
            "import fairlib.core.interfaces.tools as t\nt.__name__\n",
            id="dunder attribute",
        ),
        pytest.param(
            "def f():\n"
            "    from fairlib.core.interfaces import tools\n"
            "    tools.AbstractTool\n"
            "def g(tools):\n"
            "    tools.SideEffect\n",
            id="a parameter named like a module another function imported",
        ),
        pytest.param(
            'patch("fairlib.core.interfaces.tools.AbstractTool")\n',
            id="dotted string to a defined name",
        ),
        pytest.param(
            '"""See fairlib.core.interfaces.tools.SideEffect in prose."""\n',
            id="prose in a docstring",
        ),
        pytest.param(
            'SOURCE = """\nfrom fairlib.core.interfaces.tools import (\n'
            '    AbstractTool,\n    LIMIT,\n)\n"""\n',
            id="import written in a string of names the module defines",
        ),
        pytest.param(
            '_LAZY = {"AbstractTool": "fairlib.core.interfaces.tools"}\n',
            id="lazy export map entry to a defined name",
        ),
        pytest.param(
            '_LAZY = {"SideEffect": "fairlib.core.types"}\n',
            id="lazy export map entry to the home",
        ),
    ],
)
def test_a_read_of_what_the_module_defines_is_not_reported(source: str) -> None:
    assert reads_through_interfaces({"sample.py": source}, THROUGH_INTERFACE) == []


def test_no_source_reads_a_name_through_an_interface_that_does_not_define_it() -> None:
    sources = read_source_trees()
    assert "fairlib/__init__.py" in sources
    assert "tests/test_public_api.py" in sources
    found = reads_through_interfaces(sources, read_interface_sources())
    assert not found, "\n".join(found)
