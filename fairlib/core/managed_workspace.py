# <NOT_REVIEWED>
"""ManagedWorkspace: what a tool holds of a workspace, and what no backend repeats.

It drives AbstractWorkspace as ToolExecutor drives AbstractTool. It reads the tool's
declarations, so a tool passes none of them, cuts paths to the capability bag, walks
each path once, states the bounds, and leaves one BoundedRunEvent and one audit line
per call. A backend gets the result of all that and nothing else.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import stat
import sys
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

from fairlib.core.capability_bag import (
    CapabilityBag,
    _path_covered_by_prefix,
    cut_to_prefixes,
)
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    FairlibError,
    GrantKind,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BoundedRunEvent
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import (
    bounded,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.sandbox import (
    Bound,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    PathGrants,
    _walked_grants,
    isolation_satisfies,
)
from fairlib.core.sandbox_worker import LinkWalk, link_walk, rule_refusal
from fairlib.core.security_context import current_isolation
from fairlib.core.text_hygiene import log_safe
from fairlib.core.tool_declarations import validate_tool_declarations

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool

__all__ = ["ManagedWorkspace"]

logger = get_logger(__name__)

_EXEC_PREFIX = "exec:"
_NAME_CHARS = 200
"""The characters of a program name a record keeps; the model may have written it."""

_FAIRLIB_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

_Outcome = BoundedRunEvent.Outcome


def _entry_point_of(argv: Sequence[str]) -> str:
    """What the record of a call names it: exec: and its program, on one bounded line."""
    if type(argv) in (list, tuple) and argv and type(argv[0]) is str:
        return f"{_EXEC_PREFIX}{log_safe(argv[0], _NAME_CHARS)}"
    return _EXEC_PREFIX


def _kept(result: ExecResult, cap: int) -> ExecResult:
    """result with each stream cut to cap, which is 0 for no cap, and marked if it was cut."""
    if cap == 0 or (len(result.stdout) <= cap and len(result.stderr) <= cap):
        return result
    truncated = set(result.truncated)
    if len(result.stdout) > cap:
        truncated.add("stdout")
    if len(result.stderr) > cap:
        truncated.add("stderr")
    return replace(
        result,
        stdout=result.stdout[:cap],
        stderr=result.stderr[:cap],
        truncated=frozenset(truncated),
    )


@dataclass
class _Record:
    """What the one event and the one audit line of a call say, filled in as it learns them."""

    entry_point: str
    label: str
    started: float
    required: Optional[IsolationLevel] = None
    bounds: Optional[ComputeBounds] = None
    result: Optional[ExecResult] = None


class ManagedWorkspace:
    """The workspace a tool's call holds; one is built per call, beside the tool.

    A tool talks only to this class and never holds a backend. Built with no backend,
    as with no manager bound or inside a bounded child, each member refuses with
    SandboxUnavailableError, so a tool's author writes no check.

    Args:
        backend: The workspace a run goes to, or None for none.
        tool: The tool whose declarations each call reads.
        events: The bus a call's BoundedRunEvent goes to, or None for none.
        capability_bag: The bag each path is cut to, or None for none.
        compute_bounds: A ceiling beneath limits.compute, or None.
        bounded_tools: Per-tool bounds by tool name, read before
            limits.compute.tools, or None. An entry here bounds the tool it names.
    """

    def __init__(
        self,
        backend: Optional[AbstractWorkspace],
        tool: "AbstractTool",
        *,
        events: Optional[AgentEventBus] = None,
        capability_bag: Optional[CapabilityBag] = None,
        compute_bounds: Optional[ComputeBounds] = None,
        bounded_tools: Optional[Mapping[str, ComputeBounds]] = None,
    ) -> None:
        self._backend = backend
        self._tool = tool
        self._events = events
        self._bag = capability_bag
        self._ceiling = compute_bounds
        self._named = bounded_tools

    @property
    def isolation(self) -> Isolation:
        """What the backend declares about the runs it can give.

        Raises:
            SandboxUnavailableError: There is no backend.
            ConfigurationError: The backend answered with something else.
            SandboxWorkerError: The backend raised outside its contract.
        """
        if self._backend is None:
            raise _no_backend(IsolationLevel.BOUNDED)
        try:
            answer = self._backend.isolation
        except FairlibError:
            raise
        except Exception as exc:
            raise _outside_its_contract(type_name(self._backend), exc) from exc
        if type(answer) is not Isolation:
            raise ConfigurationError(
                f"{type_name(self._backend)} declares its isolation as a "
                f"{type_name(answer)}, not an Isolation."
            )
        return answer

    async def exec(
        self,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        stdin: Optional[bytes] = None,
        limits: Optional[ComputeBounds] = None,
    ) -> ExecResult:
        """Run one command at the tool's declared level and report it.

        The level is exec_isolation, read from the tool's type, and programs and
        paths are the instance's executables and path_grants. At
        IsolationLevel.ISOLATED each path is cut to the bag and walked once, and the
        backend is sent what the walk reached; a tool declaring no path_grants is
        granted none. A link the dispatch or its bag may write, and any link on a
        declared path, refuses the call before anything runs, and a link nothing
        under the bag can write resolves once. A swap after the walk is the backend's
        to refuse. Below that level none of this applies: the level lets a run read
        the user's files by definition.

        limits states this call's bounds and is clamped once to the effective bounds.
        An output cap in them is a cap on what is kept, not a failure: each stream is
        cut to it, truncated names what was cut, and the call succeeds. A timed out
        run returns, with timed_out set. One BoundedRunEvent and one audit line record
        the call on every outcome, a cancelled await included.

        Args:
            argv: The command, its first item the program.
            cwd: The directory it runs in, or None for a fresh one the backend owns.
            stdin: What it reads on standard input; None is an immediate end of file.
            limits: This call's bounds, or None for the effective bounds alone.

        Raises:
            SandboxUnavailableError: There is no backend, or the level is unreachable,
                or the backend answered with a weaker level or a wrong type.
            ConfigurationError: The tool declares no level, the bounds cannot be
                enforced, an argument is not of its kind, or a path is refused.
            CapabilityDeniedError: cwd lies outside what the bag's cut left.
            ResourceBoundExceededError: A bound other than the wall clock stopped it.
            SandboxWorkerError: The run failed, or the backend raised outside its
                contract.
        """
        entry_point = _entry_point_of(argv)
        record = _Record(entry_point, entry_point, time.monotonic())
        try:
            result = await self._exec(record, argv, cwd, stdin, limits)
        except ResourceBoundExceededError as exc:
            self._close(record, _Outcome.BOUND_TRIPPED, exc.bound)
            raise
        except (ConfigurationError, CapabilityDeniedError):
            self._close(record, _Outcome.REFUSED)
            raise
        except FairlibError:
            self._close(record, _Outcome.FAILED)
            raise
        except Exception as exc:
            self._close(record, _Outcome.FAILED)
            raise _outside_its_contract(f"The exec of {record.label}", exc) from exc
        except BaseException:
            # A cancelled await, which passes except Exception, is one record too:
            # by now the backend has stopped the run, as its contract states.
            self._close(record, _Outcome.FAILED)
            raise
        record.result = result
        if result.timed_out:
            self._close(record, _Outcome.BOUND_TRIPPED, Bound.WALL)
        else:
            self._close(record, _Outcome.COMPLETED)
        return result

    async def _exec(
        self,
        record: _Record,
        argv: Sequence[str],
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: Optional[ComputeBounds],
    ) -> ExecResult:
        validate_tool_declarations(self._tool)
        label = exact_str(self._tool.name)
        record.label = label
        required = self._declared_level()
        record.required = required
        effective = self._effective(label, required, limits)
        record.bounds = effective
        if self._backend is None:
            raise _no_backend(required)
        _check_arguments(label, argv, cwd, stdin)
        paths = PathGrants()
        where = cwd
        if required is IsolationLevel.ISOLATED:
            paths, where = await asyncio.to_thread(self._walked, label, cwd)
        result = await self._backend.exec(
            tuple(argv),
            cwd=where,
            stdin=stdin,
            limits=replace(effective, output_bytes=0),
            required=required,
            confinement=ExecConfinement(programs=self._tool.executables, paths=paths),
            label=label,
        )
        if type(result) is not ExecResult or not isolation_satisfies(
            result.level, required
        ):
            raise self._weaker(label, required, result)
        return _kept(result, effective.output_bytes)

    def _declared_level(self) -> IsolationLevel:
        """The level the tool's class declares, read statically, so no property runs."""
        level = inspect.getattr_static(type(self._tool), "exec_isolation", None)
        if level is None:
            raise ConfigurationError(
                f"Tool {type_name(self._tool)} calls exec and its class declares no "
                "exec_isolation; declare the IsolationLevel its commands run under."
            )
        if type(level) is not IsolationLevel:
            raise ConfigurationError(
                f"Tool {type_name(self._tool)} declares exec_isolation on its class as "
                f"a {type_name(level)}, not an IsolationLevel."
            )
        return level

    def _effective(
        self, label: str, required: IsolationLevel, limits: Optional[ComputeBounds]
    ) -> ComputeBounds:
        """The bounds this call is held to, limits clamped once to the policy's."""
        if limits is not None and type(limits) is not ComputeBounds:
            raise ConfigurationError(
                f"The limits of {label} must be a ComputeBounds or None, not a "
                f"{type_name(limits)}."
            )
        dispatch = ComputeBounds.for_tool(
            label, required, ceiling=self._ceiling, named=self._named
        )
        ceiling = (
            ComputeBounds.effective(self._ceiling)
            if dispatch is None
            else dispatch.bounds
        )
        if limits is None:
            return ceiling
        clamped = limits.clamped_to(ceiling)
        clamped.require_enforceable()
        return clamped

    def _walked(
        self, label: str, cwd: Optional[str]
    ) -> tuple[PathGrants, Optional[str]]:
        """The call's paths cut to the bag and walked once each, or the refusal of one."""
        declared = self._tool.path_grants
        if declared is not None and type(declared) is not PathGrants:
            raise ConfigurationError(
                f"The path_grants of {label} must be a PathGrants or None, not a "
                f"{type_name(declared)}."
            )
        read = () if declared is None else declared.read
        write = () if declared is None else declared.write
        bag_paths: tuple[str, ...] = ()
        if self._bag is not None:
            prefixes = tuple(sorted(self._bag.path_prefixes))
            read = cut_to_prefixes(read, prefixes)
            write = cut_to_prefixes(write, prefixes)
            # A mutating tool dispatched under the same bag writes every one of
            # them, so a link under any is movable even when this dispatch reads.
            bag_paths = tuple(path for path in prefixes if os.path.lexists(path))
        walks: dict[str, LinkWalk] = {}
        for path in (*read, *write, *bag_paths, *(() if cwd is None else (cwd,))):
            if path not in walks:
                walks[path] = link_walk(path, ())
        for path in (*read, *write):
            _refuse_a_moved_declaration(label, walks[path])
        for paths_of, writes in ((read, False), (write, True)):
            for path in paths_of:
                _refuse_a_path_no_rule_holds(label, str(walks[path].reached), writes)
        paths = _walked_grants(
            read=(str(walks[path].reached) for path in read),
            write=(str(walks[path].reached) for path in write),
        )
        if cwd is None:
            return paths, None
        return paths, self._walked_directory(label, walks[cwd], bag_paths, walks, paths)

    def _walked_directory(
        self,
        label: str,
        walk: LinkWalk,
        bag_paths: Sequence[str],
        walks: Mapping[str, LinkWalk],
        paths: PathGrants,
    ) -> str:
        """The real working directory the walk reached, or why this call may not run there."""
        writable = (
            *paths.write,
            *(
                reached
                for reached in (walks[path].reached for path in bag_paths)
                if reached is not None
            ),
        )
        checked = walk.against(writable)
        where = checked.rule_path
        if where is None:
            raise ConfigurationError(
                f"The working directory {walk.path} of {label} is refused: "
                f"{checked.reason}. Whoever may write that path could point the link "
                "elsewhere; name the real path, or keep links out of the bag's paths."
            )
        if any(
            _path_covered_by_prefix(where, root) for root in (*paths.read, *paths.write)
        ):
            return where
        if self._bag is not None:
            raise CapabilityDeniedError(
                f"The working directory {where} of {label} is not granted at the "
                f"{IsolationLevel.ISOLATED.value} level: its path_grants, cut to the "
                "capability bag's path prefixes, do not cover it. Grant it in the "
                "tool's path_grants and in a CapabilityBag path prefix.",
                grant_kind=GrantKind.PATH,
                resource=where,
            )
        raise ConfigurationError(
            f"The working directory {where} of {label} is not granted at the "
            f"{IsolationLevel.ISOLATED.value} level: the tool's path_grants do not "
            "cover it."
        )

    def _weaker(
        self, label: str, required: IsolationLevel, result: object
    ) -> SandboxUnavailableError:
        """The refusal of a backend's answer that does not hold the level it was asked for."""
        if type(result) is ExecResult:
            shown = f"at the {result.level.value} level"
            available = (result.level,)
        else:
            shown = f"with a {type_name(result)}, not an ExecResult"
            available = ()
        return SandboxUnavailableError(
            f"{type_name(self._backend)} was asked to run {label} at the "
            f"{required.value} level and answered {shown}; refused.",
            required=required,
            available=available,
        )

    def _close(
        self, record: _Record, outcome: _Outcome, bound: Optional[Bound] = None
    ) -> None:
        """Write the call's one audit line and emit its one event."""
        result = record.result
        seconds = (
            time.monotonic() - record.started
            if result is None
            else result.duration_seconds
        )
        ran = outcome is _Outcome.COMPLETED and result is not None
        achieved = result.level if ran and result is not None else None
        logger.info(
            "Bounded run: entry_point=%s label=%s bounds=%s required=%s achieved=%s "
            "outcome=%s exit_code=%s stdout_bytes=%d stderr_bytes=%d seconds=%.3f",
            record.entry_point,
            bounded(repr(record.label), _NAME_CHARS * 2),
            record.bounds,
            None if record.required is None else record.required.value,
            None if achieved is None else achieved.value,
            outcome.value if bound is None else f"{outcome.value}:{bound.value}",
            None if result is None else result.exit_code,
            0 if result is None else len(result.stdout),
            0 if result is None else len(result.stderr),
            seconds,
        )
        if self._events is None or record.required is None or record.bounds is None:
            return
        self._events.emit(
            BoundedRunEvent(
                entry_point=record.entry_point,
                tool_name=record.label,
                required=record.required,
                achieved=achieved,
                bounds=record.bounds,
                outcome=outcome,
                duration_seconds=0.0 if outcome is _Outcome.REFUSED else seconds,
                bound=bound,
            )
        )


def _check_arguments(
    label: str, argv: Sequence[str], cwd: Optional[str], stdin: Optional[bytes]
) -> None:
    """Refuse what no backend could start, before a path is walked."""
    if (
        type(argv) not in (list, tuple)
        or not argv
        or any(type(item) is not str or "\0" in item for item in argv)
        or not argv[0]
    ):
        raise ConfigurationError(
            f"The command of {label} must be a list of text with no NUL byte, and a "
            "program name first."
        )
    if cwd is not None and (type(cwd) is not str or "\0" in cwd):
        raise ConfigurationError(
            f"The working directory of {label} must be a path holding no NUL byte or "
            f"None, not {bounded(repr(cwd), _NAME_CHARS)}."
        )
    if stdin is not None and type(stdin) is not bytes:
        raise ConfigurationError(
            f"The stdin of {label} must be bytes or None, not a {type_name(stdin)}."
        )


def _refuse_a_moved_declaration(label: str, walk: LinkWalk) -> None:
    """Refuse a declared path whose walk could not finish or now follows a link.

    A declaration resolves its paths when it is built, so a link on the way to one
    since then was put there, and whoever wrote it could point it elsewhere.
    """
    if walk.unfinished is not None or walk.reached is None:
        raise ConfigurationError(
            f"{label} declares the path grant {walk.path}, and {walk.reason}."
        )
    if walk.links:
        raise ConfigurationError(
            f"{label} declares the path grant {walk.path}, which is now reached "
            f"through a link ({walk.links[0]}); a declared path is resolved when the "
            "declaration is built, so the link was put there since and could move the "
            "grant. Declare the real path again, or remove the link."
        )


def _refuse_a_path_no_rule_holds(label: str, path: str, writes: bool) -> None:
    """Refuse a walked path that names nothing, or that no isolated child is ever granted.

    The cut can put a bag prefix in a declared path's place, and a path can go after
    its declaration was built, so this looks at what the walk reached and at nothing
    a second lookup would send on. The answer is rule_refusal's, the one a child's
    rule build gives, on this process's interpreter and fairlib package.
    """
    try:
        directory = stat.S_ISDIR(os.stat(path).st_mode)
    except OSError as exc:
        raise ConfigurationError(
            f"{label} is granted {path}, which does not exist; at the "
            f"{IsolationLevel.ISOLATED.value} level each granted path is a real path "
            "to grant, so create it or remove the grant."
        ) from exc
    refusal = rule_refusal(
        path,
        directory=directory,
        writes=writes,
        base_prefix=os.path.realpath(sys.base_prefix),
        package=_FAIRLIB_ROOT,
    )
    if refusal is not None:
        raise ConfigurationError(
            f"{label} is granted {path}, which an isolated child is never granted: "
            f"{refusal} Grant a narrower path."
        )


def _no_backend(required: IsolationLevel) -> SandboxUnavailableError:
    """The refusal of a driver with no backend, which says where this call is running."""
    level = current_isolation()
    where = (
        "no workspace is bound to this call: a security manager supplies one"
        if level is None
        else f"this call is inside a bounded child (confined at the {level.value} "
        "level), and a bounded child does not start another"
    )
    return SandboxUnavailableError(
        f"No bounded run can start here: {where}.", required=required, available=()
    )


def _outside_its_contract(subject: str, exc: Exception) -> SandboxWorkerError:
    """The typed failure of a raw error a backend or a tool's declaration raised."""
    return SandboxWorkerError(
        f"{subject} failed outside its contract: "
        f"{exception_type_name(exc)}: {exception_text(exc)}",
        kind=SandboxWorkerError.Kind.INTERNAL,
    )
