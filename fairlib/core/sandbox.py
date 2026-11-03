# <NOT_REVIEWED>
"""Public types of the bounded subprocess seam.

A security manager runs a registered entry point in a child process under
a ComputeBounds and answers with a BoundedResult. The types here are the
whole vocabulary of that contract: which bound tripped (Bound), which
guarantee held (IsolationLevel), the bounds themselves, the result, and
the registry that marks a function as one a bounded child may call.

This module imports core.errors and core.limits only, so every layer can
import it.
"""

import math
import os
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from types import FunctionType, MappingProxyType
from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    Optional,
    TypeAlias,
    TypeGuard,
    TypeVar,
    Union,
    cast,
)
from weakref import WeakSet

from fairlib.core.errors import (
    ConfigurationError,
    GrantKind,
    SandboxWorkerError,
    ToolInvocationError,
)
from fairlib.core.limits import (
    _COUNT_CEILING,
    _SECONDS_CEILING,
    bounded,
    exact_isinstance,
    limit,
    limit_float,
    named_limits,
    optional_float,
    optional_int,
    optional_str,
    type_name,
)

__all__ = [
    "Bound",
    "BoundedDispatch",
    "BoundedResult",
    "ComputeBounds",
    "DeniedGrant",
    "ExecConfinement",
    "ExecResult",
    "Isolation",
    "IsolationLevel",
    "JsonValue",
    "PathGrants",
    "RaisedInChild",
    "ToolRoute",
    "ToolRouteKind",
    "bounded_entry_point",
    "code_run_result",
    "is_bounded_entry_point",
    "isolation_satisfies",
    "task_bound_refusal",
]


JsonValue: TypeAlias = Union[
    None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]
]
"""What crosses the process boundary in either direction: plain JSON data."""


class Bound(Enum):
    """Which resource bound stopped a bounded run."""

    CPU = "cpu"
    MEMORY = "memory"
    WALL = "wall"
    OUTPUT = "output"
    FILE_SIZE = "file_size"


class IsolationLevel(Enum):
    """Which guarantee a bounded child runs under.

    BOUNDED is a resource bound and nothing more: the child runs as the
    same user and can read that user's files, open sockets and signal other
    processes. ISOLATED adds confinement on top of the resource bound: the
    child reads only the interpreter, its libraries, the code it runs and
    the host programs its tool declares in executables, writes only its own
    working directory, changes no file's mode, owner, times or extended
    attributes, opens no network or listening socket
    (only a connected Unix stream pair, which takes no name), reads no
    /proc, signals nothing outside its own process group, leaves no process
    alive once its run has returned, cannot raise its dumpable flag, and
    reaches a host path beyond those only through a capability bag grant. It
    may still read file metadata, such as whether a path exists and its mode
    and size. A manager that cannot give a run this guarantee refuses a
    run that requires it, never running it at a weaker level; which hosts
    it can confine on is the manager's to document.

    The members are deliberately unordered. Compare levels with
    isolation_satisfies, so a level added later is a new row in one table
    and never a break in an ordering.
    """

    BOUNDED = "bounded"
    ISOLATED = "isolated"


_SATISFIES: frozenset[tuple[IsolationLevel, IsolationLevel]] = frozenset(
    {
        (IsolationLevel.BOUNDED, IsolationLevel.BOUNDED),
        (IsolationLevel.ISOLATED, IsolationLevel.BOUNDED),
        (IsolationLevel.ISOLATED, IsolationLevel.ISOLATED),
    }
)


def isolation_satisfies(achieved: IsolationLevel, required: IsolationLevel) -> bool:
    """Whether a child running at achieved gives every guarantee required asks for.

    This is the one comparison between levels. A pair the table does not
    list does not satisfy, so an unknown pairing refuses rather than runs.
    """
    for name, level in (("achieved", achieved), ("required", required)):
        if type(level) is not IsolationLevel:
            raise ConfigurationError(
                f"{name} must be an IsolationLevel, not a {type_name(level)}."
            )
    return (achieved, required) in _SATISFIES


_N = TypeVar("_N", int, float)


def is_json_value(value: object) -> TypeGuard[JsonValue]:
    """Whether value is plain JSON data all the way down, checked without recursion.

    The one statement of what JsonValue means at runtime: None, bool, int,
    finite float, str, lists of these and dicts with str keys, by exact
    type; a NaN or an infinity has no JSON spelling, and neither has a
    container that contains itself. The wire reader, the bounded-tool
    request and the tool conformance suite all ask this function, so what
    an adopter checks before shipping is what the seam refuses at dispatch.
    """
    # A container that reaches itself has no JSON form and would never
    # finish walking, so the ids of the containers on the path being
    # expanded are kept; a container met again while it is still on the
    # path is a cycle. A leave marker follows each container's children:
    # a tuple headed by a sentinel made for this call, so no value under
    # test can pose as one (a tuple in the data is refused as not JSON).
    leave = object()
    pending: list[object] = [value]
    on_path: set[int] = set()
    while pending:
        item = pending.pop()
        if type(item) is tuple and len(item) == 2 and item[0] is leave:
            on_path.discard(item[1])
            continue
        if type(item) is float:
            if not math.isfinite(item):
                return False
            continue
        if item is None or type(item) in (bool, int, str):
            continue
        if type(item) is list:
            children: list[object] = list(item)
        elif type(item) is dict:
            if any(type(key) is not str for key in item):
                return False
            children = list(item.values())
        else:
            return False
        if id(item) in on_path:
            return False
        on_path.add(id(item))
        pending.append((leave, id(item)))
        pending.extend(children)
    return True


def names_missing_module(exc: BaseException, module: str) -> bool:
    """Whether exc says that module, or a package above it, does not exist.

    A package that exists and fails to import something of its own raises
    the same type, and is a different failure: the module may be there.
    The exception is a caught raw one, so its real type and its name field
    are read through fairlib's own readers.
    """
    if exact_isinstance(exc, ModuleNotFoundError):
        missing = optional_str(exc.name)
        if missing is None:
            return False
        return module == missing or module.startswith(missing + ".")
    return False


BOUNDED_TOOL_ENTRY_POINT = "fairlib.modules.security.bounded_tool:run_tool"
"""The entry point that runs any tool inside the bounded child.

A string, so the layer that names it never imports the module that
implements it; the child imports it by this name."""


CODE_RUN_VALUE = "value"
CODE_RUN_STDOUT = "stdout"
CODE_RUN_ENTRY_POINT = "fairlib.modules.security.code_run:run_code"
"""The entry point that runs model-written code inside an isolated child.

SecurityManager.asandbox_code_execution runs it, always at
IsolationLevel.ISOLATED. Model-written code runs only in a child at that level:
through this entry point, or through a code tool's driver, such as the run_tests
CodeExecutionTool runs or the run_script RunPythonTool runs. Each reads the level
from current_isolation and refuses below it."""


_SECONDS = "seconds"
_BYTES = "bytes"
_TASKS = "tasks"

_BOUND_FIELD_KINDS: Mapping[str, str] = MappingProxyType(
    {
        "cpu_seconds": _SECONDS,
        "memory_bytes": _BYTES,
        "wall_seconds": _SECONDS,
        "output_bytes": _BYTES,
        "file_bytes": _BYTES,
        "max_tasks": _TASKS,
    }
)
"""The kind of every ComputeBounds field, which says how it is read and checked.

Every helper of ComputeBounds walks the dataclass fields and asks this table
how to treat each one, so a field added to the class is a row here and is
never missed by one helper while another handles it. A field with no row is
refused when a ComputeBounds is built.
"""

_MIN_TASKS = 3
"""The smallest task bound a child can start under."""


def task_bound_refusal(max_tasks: int) -> Optional[str]:
    """Why no run can start under this task bound, or None when one can."""
    if 0 < max_tasks < _MIN_TASKS:
        return (
            f"max_tasks must be 0 (unlimited) or at least {_MIN_TASKS}: the child's "
            "leader, its watcher and the fork that starts the watcher are three "
            "tasks at once, so no run starts under fewer."
        )
    return None


_KIND_TEXT: Mapping[str, str] = MappingProxyType(
    {
        _SECONDS: "a finite number of seconds",
        _BYTES: "a whole number of bytes",
        _TASKS: "a whole number of tasks",
    }
)


def _kind_of(name: str) -> str:
    """The kind of the ComputeBounds field name; a field with no kind is a defect."""
    kind = _BOUND_FIELD_KINDS.get(name)
    if kind is None:
        raise ConfigurationError(
            f"ComputeBounds.{name} has no entry in the field-kind table, so it "
            "cannot be checked or read."
        )
    return kind


def _read_field(kind: str, value: object) -> "Optional[Union[int, float]]":
    """The value as its kind stores it, or None when it is not one of that kind.

    Seconds are stored as an exact float and a count as an exact int.
    """
    if kind == _SECONDS:
        return optional_float(value)
    count = optional_int(value)
    return None if count is None else int.__index__(count)


def _tighter(mine: _N, ceiling: _N) -> _N:
    """The smaller of two caps, where 0 stands for no cap at all."""
    if mine == 0:
        return ceiling
    if ceiling == 0:
        return mine
    return min(mine, ceiling)


@dataclass(frozen=True)
class ComputeBounds:
    """Resource bounds on one bounded run; 0 means unlimited on every field.

    Attributes:
        cpu_seconds: CPU time the child's leader process may use. The
            kernel counts it per process, not per process tree, and in
            whole seconds.
        memory_bytes: Address space the child may map. This bounds address
            space, not resident memory, and a numeric library maps far
            more than it touches; limits.compute in settings.yml quotes
            measured floors.
        wall_seconds: Wall-clock time from spawn until the whole process
            group is killed.
        output_bytes: Bytes kept from each of the child's output streams
            before the run is stopped.
        file_bytes: The size a file the child writes may reach. The kernel
            holds each file to it, not the total the child writes, so a
            child that writes many files can use the cap once per file
            until another bound ends it. A write past it kills the child
            and trips Bound.FILE_SIZE; an entry point that ignores the
            signal sees the write fail instead, and that failure is its
            own raise.
        max_tasks: The processes and threads the child's whole tree may
            hold at once, the watcher and any thread a library
            starts included. A user systemd scope holds the tree to it, so
            the run is refused with SandboxUnavailableError where no user
            systemd session with the pids controller is available. A fork
            or a thread past it fails inside the child, which is the entry
            point's own raise; no bound trips. The child's leader, its
            watcher and the fork that starts the watcher are three tasks at
            once before the entry point starts any, so a bound of 1 or 2 is
            refused.

    A seconds field takes an int or a float and is stored as an exact
    float; a byte or task count takes an int no wider than a machine word
    and is stored as an exact int. A negative value, NaN, an infinity (it would
    be a second spelling of 0), a bool, and any other type are refused
    with ConfigurationError, and so is a max_tasks of 1 or 2, below the three
    tasks every child starts with. A count is at most the largest signed 64-bit
    integer and a seconds field at most the largest signed 32-bit one, the
    ceilings the settings schema holds the same fields to, so no value
    reaches a kernel call it overflows.

    A value with memory_bytes set and no wall clock constructs, so that a
    per-call value can inherit the wall clock from settings; whether the
    combination can be enforced is require_enforceable's question, asked of
    the effective bounds.
    """

    cpu_seconds: float = 0.0
    memory_bytes: int = 0
    wall_seconds: float = 0.0
    output_bytes: int = 0
    file_bytes: int = 0
    max_tasks: int = 0

    def __post_init__(self) -> None:
        for item in fields(self):
            kind = _kind_of(item.name)
            value = _read_field(kind, getattr(self, item.name))
            if value is None or value < 0:
                raise ConfigurationError(
                    f"ComputeBounds.{item.name} must be {_KIND_TEXT[kind]} "
                    "that is 0 (unlimited) or greater."
                )
            ceiling = _SECONDS_CEILING if kind == _SECONDS else _COUNT_CEILING
            if value > ceiling:
                raise ConfigurationError(
                    f"ComputeBounds.{item.name} must be {_KIND_TEXT[kind]} "
                    f"that is at most {ceiling}."
                )
            object.__setattr__(self, item.name, value)
        refusal = task_bound_refusal(self.max_tasks)
        if refusal is not None:
            raise ConfigurationError(f"ComputeBounds.{refusal}")

    def is_unbounded(self) -> bool:
        """True when every field is 0, so nothing about the run is bounded."""
        return all(getattr(self, item.name) == 0 for item in fields(self))

    def clamped_to(self, ceiling: "ComputeBounds") -> "ComputeBounds":
        """Return these bounds tightened to ceiling; a clamp never widens.

        Each field is the minimum of the two values with 0 standing for
        plus infinity, so a field set on either side stays set and the
        smaller cap wins. That operation is commutative and associative:
        clamping in any order, or through any number of ceilings, gives
        the same bounds.
        """
        if type(ceiling) is not ComputeBounds:
            raise ConfigurationError(
                f"A ceiling must be a ComputeBounds, not a {type_name(ceiling)}."
            )
        return ComputeBounds(
            **{
                item.name: _tighter(
                    getattr(self, item.name), getattr(ceiling, item.name)
                )
                for item in fields(self)
            }
        )

    def require_enforceable(self) -> None:
        """Raise ConfigurationError when these bounds cannot be enforced as written.

        A memory bound needs a wall clock behind it: a child below its
        address-space floor often spins instead of failing, and only the
        wall clock ends that. A CPU bound alone is legal, because the
        kernel enforces it on its own, but it bounds CPU time only: a child
        blocked on a read, a connection or a lock uses none, so a guarantee
        against a hang needs wall_seconds as well.
        """
        if self.memory_bytes != 0 and self.wall_seconds == 0:
            raise ConfigurationError(
                "A memory bound requires a wall clock: memory_bytes is "
                f"{self.memory_bytes} and wall_seconds is 0. Set wall_seconds on "
                "the bounds or under limits.compute."
            )

    @classmethod
    def from_settings(cls) -> "ComputeBounds":
        """Return the bounds configured under limits.compute, checked for enforceability."""
        values: dict[str, Any] = {}
        for item in fields(cls):
            if _kind_of(item.name) == _SECONDS:
                values[item.name] = limit_float("limits", "compute", item.name)
            else:
                values[item.name] = limit("limits", "compute", item.name)
        configured = cls(**values)
        configured.require_enforceable()
        return configured

    @classmethod
    def named_in_settings(cls, tool_name: str) -> "Optional[ComputeBounds]":
        """Return the entry for tool_name under limits.compute.tools, or None.

        An entry carries the named tool's own bounds: a tool declaring
        exec_isolation and no isolation is held to them in each run it starts,
        and any other tool runs bounded under them; a field left
        at 0 inherits the global value when the entry is clamped to
        limits.compute by for_tool. The entry is the pydantic model the
        schema declares, or a plain mapping under a test that patched the
        setting; either shape is read.
        """
        if type(tool_name) is not str:
            raise ConfigurationError(
                f"A tool name must be a str, not a {type_name(tool_name)}."
            )
        entry = named_limits("limits", "compute", "tools").get(tool_name)
        if entry is None:
            return None
        names = [item.name for item in fields(cls)]
        if not isinstance(entry, Mapping) and not all(
            hasattr(entry, name) for name in names
        ):
            raise ConfigurationError(
                f"limits.compute.tools.{tool_name} must be a mapping of bound fields, "
                f"not a {type_name(entry)}."
            )

        def entry_value(name: str) -> object:
            if isinstance(entry, Mapping):
                return entry.get(name, 0)
            return getattr(entry, name, 0)

        values: dict[str, Any] = {}
        for name in names:
            value = _read_field(_kind_of(name), entry_value(name))
            if value is None:
                raise ConfigurationError(
                    f"limits.compute.tools.{tool_name} holds a value that is not a "
                    "finite number: seconds take a number, counts take a whole "
                    "number."
                )
            values[name] = value
        return cls(**values)

    @classmethod
    def for_tool(
        cls,
        tool_name: str,
        isolation: "Optional[IsolationLevel]",
        *,
        ceiling: "Optional[ComputeBounds]" = None,
        named: "Optional[Mapping[str, ComputeBounds]]" = None,
    ) -> "Optional[BoundedDispatch]":
        """Return how a dispatch of tool_name runs, or None for in-process.

        This is the one policy every security manager applies, so the
        executor gets the same answer whichever manager it holds. A tool
        runs in a child when it declares an isolation level or when its
        name has an entry under limits.compute.tools (or in named, the
        programmatic form of that map); otherwise the answer is None and
        the tool runs in-process. A tool declaring exec_isolation and no
        isolation never reaches here from dispatch_bounds, which runs it
        in-process whatever is named for it. The bounds are the tool's own entry
        clamped to the ceiling, where the ceiling is limits.compute
        tightened by the ceiling argument (the programmatic form of
        limits.compute); a per-tool value tightens and never widens.

        The required level is the tool's declaration, and BOUNDED for a
        tool that runs in a child only because it is named. A tool that
        declares IsolationLevel.ISOLATED always gets a dispatch, even when
        every bound is 0: isolation is a guarantee of the tool, not a cap,
        so nothing configured never means in-process for it. For any other
        tool an unbounded result is None: nothing is configured, so nothing
        runs in a child.

        Args:
            tool_name: The tool's name, the key of limits.compute.tools.
            isolation: The tool's declared isolation, None for in-process.
            ceiling: A ceiling to apply beneath limits.compute, or None.
            named: Per-tool bounds keyed by name, consulted before the
                settings map, or None.
        """
        if isolation is not None and type(isolation) is not IsolationLevel:
            raise ConfigurationError(
                f"isolation must be an IsolationLevel or None, not a "
                f"{type_name(isolation)}."
            )
        if ceiling is not None and type(ceiling) is not ComputeBounds:
            raise ConfigurationError(
                f"A ceiling must be a ComputeBounds or None, not a {type_name(ceiling)}."
            )
        own = named.get(tool_name) if named is not None else None
        if own is not None and type(own) is not ComputeBounds:
            raise ConfigurationError(
                f"The bounds named for tool {tool_name!r} must be a ComputeBounds, "
                f"not a {type_name(own)}."
            )
        if own is None:
            own = cls.named_in_settings(tool_name)
        if isolation is None and own is None:
            return None
        effective = cls.effective(ceiling)
        if own is not None:
            effective = own.clamped_to(effective)
            effective.require_enforceable()
        required = IsolationLevel.BOUNDED if isolation is None else isolation
        if required is not IsolationLevel.ISOLATED and effective.is_unbounded():
            return None
        return BoundedDispatch(bounds=effective, required=required)

    @classmethod
    def effective(cls, requested: "Optional[ComputeBounds]") -> "ComputeBounds":
        """Return the bounds a run is held to: requested, clamped to settings.

        The one helper a tool and a security manager both call. None means
        the caller has no opinion and the settings apply as they stand. Any
        ComputeBounds is an opinion, the all-zero value included: it is
        clamped to the settings ceiling like every other, so it cannot
        widen past a configured bound. The result is checked with
        require_enforceable.
        """
        ceiling = cls.from_settings()
        if requested is None:
            return ceiling
        if type(requested) is not ComputeBounds:
            raise ConfigurationError(
                "Requested bounds must be a ComputeBounds or None, not a "
                f"{type_name(requested)}."
            )
        clamped = requested.clamped_to(ceiling)
        clamped.require_enforceable()
        return clamped


def _granted_paths(field_name: str, value: object) -> tuple[str, ...]:
    """The paths of one PathGrants field: absolute, link-resolved, deduplicated, sorted."""
    # capability_bag imports this module, so its normalization is imported
    # here, where it is used, and the declaration meets the bag's prefixes.
    from fairlib.core.capability_bag import normalize_path_grant

    if type(value) is not tuple:
        raise ConfigurationError(
            f"PathGrants.{field_name} must be a tuple of str, not a {type_name(value)}."
        )
    paths: set[str] = set()
    for path in value:
        if type(path) is not str:
            raise ConfigurationError(
                f"PathGrants.{field_name} holds a {type_name(path)}; each path is a str."
            )
        if "\0" in path or not os.path.isabs(path):
            raise ConfigurationError(
                f"PathGrants.{field_name} holds {bounded(repr(path), 200)}; each path "
                "is absolute and holds no NUL byte."
            )
        paths.add(normalize_path_grant(path))
    return tuple(sorted(paths))


@dataclass(frozen=True, kw_only=True)
class PathGrants:
    """The host paths a tool's isolated child is granted beyond its own working directory.

    A tool declares them on AbstractTool.path_grants. Each path is absolute;
    it is resolved through its links when the declaration is built, so a
    path that later comes to pass a link refuses the dispatch. A write path
    is read as well. At IsolationLevel.ISOLATED the backend turns each path
    into a kernel rule: with no capability bag the declaration alone
    applies; under a bag the child gets the intersection of the declaration
    and the bag's path prefixes, a declared path wider than a prefix cut to
    that prefix and one no prefix meets dropped, never widened. Every path
    must exist, and a path that would give the child the filesystem root,
    the interpreter or the fairlib package is refused before any process
    starts. An in-process or bounded dispatch has no rule to make and
    ignores it. The default, empty, grants nothing.

    Attributes:
        read: Paths the child may read.
        write: Paths the child may read and write.
    """

    read: tuple[str, ...] = ()
    write: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "read", _granted_paths("read", self.read))
        object.__setattr__(self, "write", _granted_paths("write", self.write))


def _walked_grants(read: Iterable[str], write: Iterable[str]) -> PathGrants:
    """PathGrants of paths one walk has already reached, taken as given.

    PathGrants resolves its paths when it is built, and a second lookup here
    would follow a link swapped in after the walk that checked them.
    """
    grants = object.__new__(PathGrants)
    object.__setattr__(grants, "read", tuple(sorted(set(read))))
    object.__setattr__(grants, "write", tuple(sorted(set(write))))
    return grants


_EXEC_STREAMS: frozenset[str] = frozenset({"stdout", "stderr"})
"""The names ExecResult.truncated may hold."""


@dataclass(frozen=True, kw_only=True)
class Isolation:
    """What a workspace declares about the runs it can give.

    Attributes:
        levels: The isolation levels a run there can reach; empty for none.
        fairlib_inside: True when the workspace shares this host's filesystem,
            fairlib included, so a tool that reads the host or runs its body in
            the child can run there. A named run is refused where it is False.
        unavailable_reason: Why a level is missing here, for a refusal to quote;
            empty for none.
    """

    levels: frozenset[IsolationLevel]
    fairlib_inside: bool
    unavailable_reason: str = ""

    def __post_init__(self) -> None:
        if type(self.levels) is not frozenset or any(
            type(level) is not IsolationLevel for level in self.levels
        ):
            raise ConfigurationError(
                "Isolation.levels must be a frozenset of IsolationLevel, not a "
                f"{type_name(self.levels)} holding anything else."
            )
        if type(self.fairlib_inside) is not bool:
            raise ConfigurationError(
                "Isolation.fairlib_inside must be a bool, not a "
                f"{type_name(self.fairlib_inside)}."
            )
        if type(self.unavailable_reason) is not str:
            raise ConfigurationError(
                "Isolation.unavailable_reason must be a str, not a "
                f"{type_name(self.unavailable_reason)}."
            )


@dataclass(frozen=True, kw_only=True)
class ExecConfinement:
    """What one exec may reach at IsolationLevel.ISOLATED and how its stdout is capped.

    Attributes:
        programs: Bare names of the host programs the run may start. An
            allowlist at the isolated level, not enforced below it.
        code_modules: Dotted names of the Python modules a Python run imports,
            whose files it may then read. Empty on a plain exec.
        stdout_cap: Replaces limits.output_bytes for standard output alone,
            0 meaning no bound. None leaves limits.output_bytes to bound it.
        paths: Real paths the driver has walked, each one to grant at the
            isolated level.
    """

    programs: tuple[str, ...] = ()
    code_modules: tuple[str, ...] = ()
    stdout_cap: Optional[int] = None
    paths: PathGrants = field(default_factory=PathGrants)

    def __post_init__(self) -> None:
        for name, names in (
            ("programs", self.programs),
            ("code_modules", self.code_modules),
        ):
            if type(names) is not tuple or any(
                type(item) is not str or not item for item in names
            ):
                raise ConfigurationError(
                    f"ExecConfinement.{name} must be a tuple of names that are not "
                    f"empty, not a {type_name(names)} holding anything else."
                )
        cap = self.stdout_cap
        if cap is not None and (type(cap) is not int or not 0 <= cap <= _COUNT_CEILING):
            raise ConfigurationError(
                "ExecConfinement.stdout_cap must be None or a whole number of "
                f"bytes from 0 to {_COUNT_CEILING}."
            )
        if type(self.paths) is not PathGrants:
            raise ConfigurationError(
                "ExecConfinement.paths must be a PathGrants, not a "
                f"{type_name(self.paths)}."
            )


@dataclass(frozen=True, kw_only=True)
class ExecResult:
    """What one exec produced. A refusal and a tripped output bound raise instead.

    Attributes:
        exit_code: The command's exit status, negative when a signal ended its
            leader; None exactly when the wall clock ended the run.
        stdout: What the run kept of its standard output, byte for byte.
        stderr: What the run kept of its standard error, byte for byte.
        timed_out: True when the wall clock ended the run.
        level: The level the run reached.
        truncated: The names of the streams, stdout or stderr, whose kept bytes
            are not all the run wrote; empty when each is whole.
        duration_seconds: Wall-clock seconds from start to exit.
    """

    exit_code: Optional[int]
    stdout: bytes
    stderr: bytes
    timed_out: bool
    level: IsolationLevel
    truncated: frozenset[str]
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise ConfigurationError(
                "ExecResult.exit_code must be an int or None, not a "
                f"{type_name(self.exit_code)}."
            )
        for name, data in (("stdout", self.stdout), ("stderr", self.stderr)):
            if type(data) is not bytes:
                raise ConfigurationError(
                    f"ExecResult.{name} must be bytes, not a {type_name(data)}."
                )
        if type(self.timed_out) is not bool:
            raise ConfigurationError(
                f"ExecResult.timed_out must be a bool, not a {type_name(self.timed_out)}."
            )
        if self.timed_out != (self.exit_code is None):
            raise ConfigurationError(
                "ExecResult.exit_code is None exactly when timed_out is True; got "
                f"exit_code {self.exit_code} and timed_out {self.timed_out}."
            )
        if type(self.level) is not IsolationLevel:
            raise ConfigurationError(
                "ExecResult.level must be an IsolationLevel, not a "
                f"{type_name(self.level)}."
            )
        if type(self.truncated) is not frozenset or not self.truncated <= _EXEC_STREAMS:
            raise ConfigurationError(
                "ExecResult.truncated must be a frozenset of stdout and stderr, not "
                f"a {type_name(self.truncated)} holding anything else."
            )
        seconds = _read_field(_SECONDS, self.duration_seconds)
        if seconds is None or seconds < 0:
            raise ConfigurationError(
                "ExecResult.duration_seconds must be a finite number of seconds "
                "that is 0 or greater."
            )
        object.__setattr__(self, "duration_seconds", seconds)


@dataclass(frozen=True, kw_only=True)
class BoundedDispatch:
    """How one dispatch of a tool runs: under which bounds, at which level.

    A security manager's compute_bounds_for answers with one of these, or
    None for an in-process run, and arun_tool_bounded takes it. The bounds
    and the level are one decision, so a tool that must run isolated can
    never be answered in-process by bounds that happen to be all zero.

    Attributes:
        bounds: The effective bounds the run is held to, already clamped
            to the settings ceiling; the all-zero value bounds nothing.
        required: The isolation level the run must reach; the manager
            refuses rather than run at a weaker one.
    """

    bounds: ComputeBounds
    required: IsolationLevel

    def __post_init__(self) -> None:
        if type(self.bounds) is not ComputeBounds:
            raise ConfigurationError(
                "BoundedDispatch.bounds must be a ComputeBounds, not a "
                f"{type_name(self.bounds)}."
            )
        if type(self.required) is not IsolationLevel:
            raise ConfigurationError(
                "BoundedDispatch.required must be an IsolationLevel, not a "
                f"{type_name(self.required)}."
            )


class ToolRouteKind(Enum):
    """Where a dispatch of a tool runs.

    IN_PROCESS: acall runs in the agent's process. CHILD: the tool is rebuilt
    in a bounded child at a level and acall runs there. EXEC: acall runs in
    the agent's process, and every command it starts through its workspace
    runs at the level its class declares in exec_isolation. REFUSED: the
    wiring check, the class rule or the dispatch policy refuses the tool, so
    no dispatch of it runs. The checks a dispatch makes of its call (the
    capability, the egress declaration, the input scan and the budget) may
    still refuse a call of a route of another kind.
    """

    IN_PROCESS = "in_process"
    CHILD = "child"
    EXEC = "exec"
    REFUSED = "refused"


@dataclass(frozen=True)
class ToolRoute:
    """How an executor runs one tool, as ToolExecutor.route_for answers it.

    Attributes:
        kind: Where the dispatch runs.
        reason: Why nothing of the route can run here, empty when it can:
            for REFUSED the refusal, and for CHILD or EXEC why the executor's
            security manager does not reach the level the run is held to (none
            is bound, or it reaches other levels on this host).
    """

    kind: ToolRouteKind
    reason: str = ""


@dataclass(frozen=True, kw_only=True)
class DeniedGrant:
    """The capability-bag grant a tool running in the child was denied.

    A tool in the child is held to the bag its manager carried there, and a
    denial crosses back as this value on the RaisedInChild. It is the
    child's report, so the parent believes it only when its own bag denies
    the same resource: then the dispatch raises CapabilityDeniedError and
    emits CapabilityDeniedEvent as an in-process denial does.

    Attributes:
        grant_kind: The axis of the denied grant.
        resource: The path, host:port, tool or model that was denied.
    """

    grant_kind: GrantKind
    resource: str

    def __post_init__(self) -> None:
        if type(self.grant_kind) is not GrantKind:
            raise ConfigurationError(
                "DeniedGrant.grant_kind must be a GrantKind, not a "
                f"{type_name(self.grant_kind)}."
            )
        if type(self.resource) is not str:
            raise ConfigurationError(
                f"DeniedGrant.resource must be a str, not a {type_name(self.resource)}."
            )


_CAPABILITY_DENIED = ToolInvocationError.Kind.CAPABILITY_DENIED.value


@dataclass(frozen=True)
class RaisedInChild:
    """An exception the entry point raised inside the child, as bounded text.

    The exception object never crosses the process boundary; its type name
    and message do, and for a ToolInvocationError raised by a tool running
    in the child, the value of its kind, so the dispatch boundary keeps the
    classification (an input-validation failure stays one). A capability
    denial also carries the grant that was denied, passed by keyword, and
    only with the capability_denied kind.
    """

    type_name: str
    text: str
    kind: Optional[str] = None
    denied: Optional[DeniedGrant] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("type_name", "text"):
            if type(getattr(self, name)) is not str:
                raise ConfigurationError(
                    f"RaisedInChild.{name} must be a str, not a "
                    f"{type_name(getattr(self, name))}."
                )
        if self.kind is not None and type(self.kind) is not str:
            raise ConfigurationError(
                f"RaisedInChild.kind must be a str or None, not a {type_name(self.kind)}."
            )
        if self.denied is None:
            return
        if type(self.denied) is not DeniedGrant:
            raise ConfigurationError(
                "RaisedInChild.denied must be a DeniedGrant or None, not a "
                f"{type_name(self.denied)}."
            )
        if self.kind != _CAPABILITY_DENIED:
            raise ConfigurationError(
                f"RaisedInChild carries a denied grant only with the {_CAPABILITY_DENIED} "
                f"kind, not {self.kind!r}."
            )


@dataclass(frozen=True, kw_only=True)
class BoundedResult:
    """What a bounded run that ran to its end produced.

    A refusal and a tripped bound raise instead, so a BoundedResult always
    describes a child that finished on its own: either the entry point
    returned, or it raised.

    The raised field alone tells the two apart. When raised is None the
    entry point returned and value is what it returned, which may itself
    be None or any other empty JSON value. When raised is set the entry
    point returned nothing, and value is None; a result carrying both a
    value and a raise is refused with ConfigurationError. Read completed
    rather than testing value. Every field is passed by keyword, and both
    value and raised are always passed, so neither is ever set by omission.

    Attributes:
        value: The entry point's JSON return value; None when it raised.
        raised: The exception the entry point raised; None when it returned.
        stdout: The child's standard output, bounded.
        stderr: The child's standard error, bounded.
        truncated: The names of the streams that were cut at the bound.
        isolation: The level the child ran under.
        exit_status: The child's exit status; None when it has none.
        duration_seconds: Wall-clock seconds from spawn to exit.
        artifacts: The regular files the entry point left at the top level
            of its working directory, by file name, read by the child
            after the entry point returned or raised, without following a
            symbolic link. A read-only mapping; empty when it left none.
            The names are plain file names, never a path.
    """

    value: JsonValue
    raised: Optional[RaisedInChild]
    stdout: str
    stderr: str
    truncated: frozenset[str]
    isolation: IsolationLevel
    exit_status: Optional[int]
    duration_seconds: float
    artifacts: Mapping[str, bytes] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifacts", _artifact_map(self.artifacts))
        if self.raised is None:
            return
        if type(self.raised) is not RaisedInChild:
            raise ConfigurationError(
                "BoundedResult.raised must be a RaisedInChild or None, not a "
                f"{type_name(self.raised)}."
            )
        if self.value is not None:
            raise ConfigurationError(
                "A BoundedResult carries a value or a raise, never both."
            )

    @property
    def completed(self) -> bool:
        """True when the entry point returned, False when it raised."""
        return self.raised is None


def code_run_result(result: BoundedResult) -> BoundedResult:
    """The result of a code run with what the code printed moved to stdout.

    The code-run entry point returns the code's value and what it printed
    together, so this is the one place the two part: value holds the code's
    value, and stdout what it printed, then whatever reached the child's own
    standard output. A raise returned nothing and passes through. A reply of
    any other shape did not come from the entry point and is refused.

    Raises:
        SandboxWorkerError: The value is not the entry point's two fields.
    """
    if result.raised is not None:
        return result
    reply = result.value
    if type(reply) is not dict or set(reply) != {CODE_RUN_VALUE, CODE_RUN_STDOUT}:
        raise SandboxWorkerError(
            "The code run's reply does not hold the value and stdout its entry "
            "point returns.",
            kind=SandboxWorkerError.Kind.BAD_REPLY,
        )
    printed = reply[CODE_RUN_STDOUT]
    if type(printed) is not str:
        raise SandboxWorkerError(
            "The code run's reply holds a stdout that is not text.",
            kind=SandboxWorkerError.Kind.BAD_REPLY,
        )
    return replace(result, value=reply[CODE_RUN_VALUE], stdout=printed + result.stdout)


def is_plain_name(name: object) -> bool:
    """Whether name is one plain path component, never a path.

    A plain name is a non-empty str without a slash or a NUL, and neither
    of the two names that stand for a directory itself. An artifact's file
    name and a tool's declared program name are both plain names.
    """
    return (
        type(name) is str
        and name not in ("", ".", "..")
        and "/" not in name
        and "\x00" not in name
    )


def _artifact_map(value: object) -> "Mapping[str, bytes]":
    """A read-only copy of value, refused unless it maps plain file names to bytes."""
    if not isinstance(value, Mapping):
        raise ConfigurationError(
            "BoundedResult.artifacts must be a mapping of file names to bytes, not "
            f"a {type_name(value)}."
        )
    copied: dict[str, bytes] = {}
    for name, content in value.items():
        if not is_plain_name(name):
            shown = bounded(repr(name), 80) if type(name) is str else type_name(name)
            raise ConfigurationError(
                f"BoundedResult.artifacts holds {shown}, which is not a plain file "
                "name."
            )
        if type(content) is not bytes:
            raise ConfigurationError(
                f"BoundedResult.artifacts[{bounded(repr(name), 80)}] must be bytes, "
                f"not a {type_name(content)}."
            )
        copied[name] = content
    return MappingProxyType(copied)


_EntryPoint = TypeVar("_EntryPoint", bound=Callable[..., object])

_ENTRY_POINTS: "WeakSet[FunctionType]" = WeakSet()


def bounded_entry_point(func: _EntryPoint) -> _EntryPoint:
    """Mark a plain function as one a bounded child may call; returns it unchanged.

    Registration is by identity: the function object itself is recorded,
    and nothing is written onto it. An attribute would be copied onto a
    functools.wraps wrapper, and a mock answers any attribute lookup, so
    neither could be told from the registered function. Only a plain
    function is accepted; a callable object, a partial, a builtin, a bound
    method and a mock are refused with ConfigurationError.
    """
    if type(func) is not FunctionType:
        raise ConfigurationError(
            f"A bounded entry point must be a plain function, not a {type_name(func)}."
        )
    _ENTRY_POINTS.add(cast(FunctionType, func))
    return func


def is_bounded_entry_point(func: object) -> bool:
    """Whether this exact function object was registered with bounded_entry_point."""
    if type(func) is not FunctionType:
        return False
    return func in _ENTRY_POINTS
