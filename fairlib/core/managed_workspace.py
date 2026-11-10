# <NOT_REVIEWED>
# fairlib/core/managed_workspace.py
"""ManagedWorkspace: what a tool holds of a workspace, and what no backend repeats.

It drives AbstractWorkspace as ToolExecutor drives AbstractTool. It reads the tool's
declarations, so a tool passes none of them, cuts paths to the capability bag, walks
each path once, states the bounds, and leaves one BoundedRunEvent and one audit line
per call. A backend gets the result of all that and nothing else. A named Python run
goes to the backend's exec as well, with the worker's command and frame, which
core/stream_run holds.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import stat
import sys
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Coroutine, Iterable, Mapping, Optional, Sequence

from fairlib.core.bounded_dispatch import _mark_before_any_child, tool_name_of
from fairlib.core.capability_bag import (
    CapabilityBag,
    _path_covered_by_prefix,
    bag_from_wire,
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
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    Bound,
    BoundedResult,
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
    JsonValue,
    PathGrants,
    _walked_grants,
    isolation_satisfies,
)
from fairlib.core.sandbox_worker import (
    ENTRY_POINT_PATTERN,
    LinkWalk,
    link_walk,
    rule_refusal,
)
from fairlib.core.security_context import current_isolation
from fairlib.core.stream_run import (
    StreamRun,
    module_of,
    origin_rules,
    subject_of,
    worker_command,
)
from fairlib.core.text_hygiene import log_safe
from fairlib.core.tool_declarations import (
    exec_isolation_of,
    validate_tool_declarations,
)
from fairlib.core.types import SideEffect

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool

__all__ = ["ManagedWorkspace"]

logger = get_logger(__name__)

_EXEC_PREFIX = "exec:"
_NAME_CHARS = 200
_REASON_CHARS = 400
"""The characters of a program name a record keeps; the model may have written it."""

_FAIRLIB_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

_CARRIED_TOOL = "tool"
_CARRIED_BAG = "capability_bag"
_CARRIED_EXECUTABLES = "executables"
_CARRIED_PATH_GRANTS = "path_grants"
_PATH_GRANT_KEYS = ("read", "write")

_HOST_DECLARATIONS = ("reads_host", "isolation", "path_grants")

_MODULE_PATH = "the tool's module path"
_GRANTED_PATH = "the granted path"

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
    label: Optional[str]
    started: float
    required: Optional[IsolationLevel] = None
    bounds: Optional[ComputeBounds] = None
    result: Optional[ExecResult] = None


class ManagedWorkspace:
    """The workspace a tool's call holds; one is built per call, beside the tool.

    A tool talks only to this class and never holds a backend. Built with no backend,
    as with no manager bound or inside a bounded child, each member refuses with
    SandboxUnavailableError, so a tool's author writes no check.

    Compute that is no tool's has no declarations to read, so its owner builds a driver
    with tool None, the level it needs and the name of the tool it runs for, if any.
    Such a driver serves run_entry_point, and its exec refuses.

    Args:
        backend: The workspace a run goes to, or None for none.
        tool: The tool whose declarations each call reads, or None for none.
        events: The bus a call's BoundedRunEvent goes to, or None for none.
        capability_bag: The bag each path is cut to, or None for none.
        compute_bounds: A ceiling beneath limits.compute, or None.
        bounded_tools: Per-tool bounds by tool name, read before
            limits.compute.tools, or None. An entry here bounds the tool it names.
        required: The level a run with no tool needs; a tool declares its own.
        tool_name: What a run is named for. With a tool, the name the registry
            dispatches it under, which keys its bounds; None reads the tool's own.
            With no tool, its bounds are its owner's, and no entry under this name
            is read for it.

    Raises:
        ConfigurationError: A tool is given together with required.
    """

    def __init__(
        self,
        backend: Optional[AbstractWorkspace],
        tool: Optional["AbstractTool"],
        *,
        events: Optional[AgentEventBus] = None,
        capability_bag: Optional[CapabilityBag] = None,
        compute_bounds: Optional[ComputeBounds] = None,
        bounded_tools: Optional[Mapping[str, ComputeBounds]] = None,
        required: Optional[IsolationLevel] = None,
        tool_name: Optional[str] = None,
    ) -> None:
        if tool is not None and required is not None:
            raise ConfigurationError(
                "A driver with a tool reads the tool's own level, so it takes no "
                "required."
            )
        self._backend = backend
        self._tool = tool
        self._events = events
        self._bag = capability_bag
        self._ceiling = compute_bounds
        self._named = bounded_tools
        self._required = required
        self._tool_name = tool_name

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

    def check_wiring(self, level: Optional[IsolationLevel] = None) -> None:
        """Refuse a tool whose declarations can never work on this driver's backend.

        Its executor calls this when the tool first becomes visible in a run, before
        the tool starts, and on every dispatch of it, before the call is charged. A
        tool declaring both isolation and exec_isolation is refused
        with a backend or with none: its body runs in a child, where exec refuses. A
        backend declaring Isolation.fairlib_inside False shares no filesystem with
        this host, so a tool declaring reads_host, isolation or path_grants is refused
        on it. level is the one the tool's runs need, None for none, and a backend
        declaring no level that satisfies it refuses the tool. A driver with no tool
        has nothing to refuse. It reads the tool's declarations plainly, as
        registration has checked them (validate_tool_declarations).

        Raises:
            ConfigurationError: Naming the tool and the declaration.
            SandboxUnavailableError: Naming the tool and the level it needs.
            SandboxWorkerError: The backend raised outside its contract.
        """
        tool = self._tool
        if tool is None:
            return
        name = tool_name_of(tool, self._tool_name)
        if exec_isolation_of(tool) is not None and _declares(tool, "isolation"):
            raise ConfigurationError(
                f"Tool {name!r} declares both isolation and exec_isolation. isolation "
                "runs its body in a child, where exec refuses; declare the one it runs "
                "under."
            )
        if self._backend is None:
            return
        declared = self.isolation
        if level is not None:
            self._refuse_an_undeclared_level(declared, level, f"tool {name!r}")
        if declared.fairlib_inside:
            return
        for member in _HOST_DECLARATIONS:
            if _declares(tool, member):
                raise ConfigurationError(
                    f"Tool {name!r} declares {member}, and "
                    f"{type_name(self._backend)} declares "
                    "Isolation(fairlib_inside=False), so it shares no filesystem with "
                    "this host and the tool could never run as declared. Run it on a "
                    "workspace that shares this host's filesystem, or remove the "
                    "declaration."
                )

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
        run returns, with timed_out set. One audit line records the call on every
        outcome, a cancelled await included, and so does one BoundedRunEvent on the
        bus this driver holds, once the call's level and bounds are known: a call
        refused before either is, as with no level declared or bounds that cannot be
        computed, emits none.

        Args:
            argv: The command, its first item the program.
            cwd: The directory it runs in, or None for a fresh one the backend owns.
            stdin: What it reads on standard input; None is an immediate end of file.
            limits: This call's bounds, or None for the effective bounds alone.

        Raises:
            SandboxUnavailableError: There is no backend, or this runs inside a bounded
                child, for every backend; the backend declares no level that satisfies
                the tool's or refuses it; or it answered with a weaker level or a wrong
                type.
            ConfigurationError: The tool declares no level, the bounds cannot be
                enforced, an argument is not of its kind, or a path is refused.
            CapabilityDeniedError: cwd lies outside what the bag's cut left.
            ResourceBoundExceededError: A bound other than the wall clock stopped it.
            SandboxWorkerError: The run failed, or the backend raised outside its
                contract.
        """
        entry_point = _entry_point_of(argv)
        record = _Record(entry_point, entry_point, time.monotonic())
        result = await self._recorded(
            record, "exec", self._exec(record, argv, cwd, stdin, limits)
        )
        record.result = result
        if result.timed_out:
            self._close(record, _Outcome.BOUND_TRIPPED, Bound.WALL)
        else:
            self._close(record, _Outcome.COMPLETED)
        return result

    async def run_entry_point(
        self,
        entry: str,
        payload: Mapping[str, JsonValue],
        *,
        limits: Optional[ComputeBounds] = None,
    ) -> BoundedResult:
        """Run a registered entry point in fairlib's worker through the backend's exec.

        For fairlib's own code tools, a tool declaring isolation and compute that is no
        tool's. The level is exec_isolation or else isolation, read from the tool, or
        the level this driver was built with when it has no tool. The bounds are
        computed once, before the frame, as exec computes them, and a named run's
        output bound is a bound that trips rather than a cap on what is kept. A run
        that goes through here does not go through exec, so it has one audit line on
        every outcome, a cancelled await included, and one event as exec has.

        code_modules holds the entry's module, never the calling tool's, and with it
        the module of the tool whose body is the run. At IsolationLevel.ISOLATED the
        run's grants and those modules are walked as exec walks a path. A tool
        dispatch's payload carries the tool's programs and path grants for this driver,
        which takes both out, so the entry point never receives them.

        Args:
            entry: The package.module:function to run, a constant its caller wrote.
            payload: Its keyword arguments, as plain JSON data.
            limits: This run's bounds, or None for the effective bounds alone.

        Raises:
            SandboxUnavailableError: There is no backend, or this runs inside a bounded
                child, for every backend; the backend declares no fairlib inside, or no
                level that satisfies the run's; it refuses the level; it answered with a
                weaker level or a wrong type; or an isolated run does not attest a
                cleared dumpable flag.
            ConfigurationError: No level is declared, the bounds cannot be enforced,
                or a path is refused.
            ResourceBoundExceededError: A bound stopped the run; its partial output
                holds what the run printed and no frame.
            SandboxWorkerError: The entry or the payload cannot be sent, the reply was
                refused, the child died or reported a failure, or the backend raised
                outside its contract.
        """
        try:
            named = _named_entry(entry)
        except FairlibError as exc:
            _mark_before_any_child(exc)
            raise
        record = _Record(named, None, time.monotonic())
        result = await self._recorded(
            record, "run", self._run_entry_point(record, entry, payload, limits)
        )
        self._close(record, _Outcome.COMPLETED if result.completed else _Outcome.RAISED)
        return result

    async def _recorded(
        self, record: _Record, what: str, call: Coroutine[Any, Any, Any]
    ) -> Any:
        """Await call, closing the record on every way it can fail."""
        try:
            return await call
        except ResourceBoundExceededError as exc:
            self._close(record, _Outcome.BOUND_TRIPPED, exc.bound, exc)
            raise
        except (ConfigurationError, CapabilityDeniedError):
            self._close(record, _Outcome.REFUSED)
            raise
        except FairlibError:
            self._close(record, _Outcome.FAILED)
            raise
        except Exception as exc:
            self._close(record, _Outcome.FAILED)
            subject = record.entry_point if record.label is None else record.label
            raise _outside_its_contract(f"The {what} of {subject}", exc) from exc
        except BaseException:
            # A cancelled await, which passes except Exception, is one record too:
            # by now the backend has stopped the run, as its contract states.
            self._close(record, _Outcome.FAILED)
            raise

    async def _run_entry_point(
        self,
        record: _Record,
        entry: str,
        payload: Mapping[str, JsonValue],
        limits: Optional[ComputeBounds],
    ) -> BoundedResult:
        try:
            name = self._run_name()
            record.label = name
            required = self._run_level()
            record.required = required
            effective = self._effective(name, required, limits)
            record.bounds = effective
            backend = self._backend
            if backend is None or current_isolation() is not None:
                raise _no_backend(required)
            subject = subject_of(entry, name)
            declared = self.isolation
            if not declared.fairlib_inside:
                raise SandboxUnavailableError(
                    f"{type_name(backend)} declares Isolation(fairlib_inside=False), and "
                    f"a named run of {subject} starts fairlib's worker from this host's "
                    "interpreter and paths, which that backend does not share.",
                    required=required,
                    available=declared.levels,
                )
            self._refuse_an_undeclared_level(declared, required, subject)
            run, frame, confinement = await asyncio.to_thread(
                self._prepared, entry, payload, effective, required, subject
            )
        except FairlibError as exc:
            # No child has started yet, so the tool this run carries was not
            # reached, whatever refused it.
            _mark_before_any_child(exc)
            raise
        answer: object = None
        tripped: Optional[FairlibError] = None
        try:
            answer = await backend.exec(
                worker_command(),
                cwd=None,
                stdin=frame,
                limits=run.limits(),
                required=required,
                confinement=confinement,
                label=subject,
            )
        except ResourceBoundExceededError as exc:
            tripped = run.tripped(exc)
        except (ConfigurationError, CapabilityDeniedError) as exc:
            # A backend refuses typed with nothing run, as exec states.
            _mark_before_any_child(exc)
            raise
        # Raised out here, as the backend's error holds the raw stream and neither
        # a cause nor a context may lead back to it.
        if tripped is not None:
            raise tripped
        if type(answer) is not ExecResult or not isolation_satisfies(
            answer.level, required
        ):
            raise self._weaker(subject, required, answer)
        # The frames are not output, so the record counts only what the run wrote.
        record.result = replace(answer, stdout=b"")
        return run.result(answer)

    def _prepared(
        self,
        entry: str,
        payload: Mapping[str, JsonValue],
        effective: ComputeBounds,
        required: IsolationLevel,
        subject: str,
    ) -> tuple[StreamRun, bytes, ExecConfinement]:
        """Everything of a run that reads the disk or may be large, off the event loop."""
        module = module_of(entry)
        arguments = dict(payload) if isinstance(payload, Mapping) else payload
        dispatch = entry == BOUNDED_TOOL_ENTRY_POINT
        programs: Any = () if self._tool is None else self._tool.executables
        carried: object = None
        if dispatch and isinstance(arguments, dict):
            if _CARRIED_EXECUTABLES in arguments:
                programs = arguments.pop(_CARRIED_EXECUTABLES)
                programs = tuple(programs) if type(programs) is list else programs
            carried = arguments.pop(_CARRIED_PATH_GRANTS, None)
        modules = self._modules(module, dispatch, arguments)
        paths = PathGrants()
        if required is IsolationLevel.ISOLATED:
            declared = (
                _carried_path_grants(carried, subject)
                if carried is not None
                else _declared_paths(self._tool, subject)
            )
            paths = self._named_grants(subject, arguments, declared, modules, dispatch)
        run = StreamRun(entry, arguments, effective, required, subject)
        return (
            run,
            run.frame(),
            ExecConfinement(
                programs=programs,
                code_modules=modules,
                stdout_cap=run.stdout_cap,
                paths=paths,
            ),
        )

    def _run_name(self) -> Optional[str]:
        """What this run is named for, a tool's own name or the one it was built with."""
        if self._tool is None:
            name = self._tool_name
            if name is not None and type(name) is not str:
                raise ConfigurationError(
                    f"tool_name must be a str or None, not a {type_name(name)}."
                )
            return name
        validate_tool_declarations(self._tool)
        return tool_name_of(self._tool, self._tool_name)

    def _run_level(self) -> IsolationLevel:
        """The level this run needs: the tool's declaration, or the one it was built with."""
        tool = self._tool
        if tool is None:
            if type(self._required) is not IsolationLevel:
                raise ConfigurationError(
                    "required must be an IsolationLevel, not a "
                    f"{type_name(self._required)}."
                )
            return self._required
        if exec_isolation_of(tool) is not None:
            return self._declared_level()
        level = tool.isolation
        if type(level) is not IsolationLevel:
            raise ConfigurationError(
                f"Tool {type_name(tool)} runs an entry point and declares neither "
                "exec_isolation nor isolation; declare the IsolationLevel it runs under."
            )
        return level

    def _modules(
        self, module: str, dispatch: bool, arguments: object
    ) -> tuple[str, ...]:
        """The modules a run imports: the entry's, and the tool's whose body is the run."""
        named = [module]
        if dispatch:
            named.append(_module_of_carried_tool(arguments))
        elif self._body_is_the_run():
            named.append(type(self._tool).__module__)
        return tuple(dict.fromkeys(named))

    def _body_is_the_run(self) -> bool:
        """Whether a run of this driver is the tool's own body, which isolation declares."""
        tool = self._tool
        return tool is not None and exec_isolation_of(tool) is None

    def _named_grants(
        self,
        subject: str,
        arguments: object,
        declared: Optional[tuple[tuple[str, ...], tuple[str, ...]]],
        modules: Sequence[str],
        dispatch: bool,
    ) -> PathGrants:
        """A named run's paths cut to the bag and walked once each, or the refusal of one."""
        prefixes = self._prefixes(arguments, subject)
        read: tuple[str, ...] = ()
        write: tuple[str, ...] = ()
        if declared is not None:
            read, write = declared
            if prefixes is not None:
                read = cut_to_prefixes(read, prefixes)
                write = cut_to_prefixes(write, prefixes)
            source = granted = f"{subject} declares the path grant"
        else:
            source = "The capability bag grants"
            granted = f"The capability bag of {subject} grants"
            if prefixes is not None and (dispatch or self._body_is_the_run()):
                if self._mutates(arguments):
                    write = prefixes
                else:
                    read = prefixes
        for path in (*read, *write):
            if not os.path.exists(path):
                raise ConfigurationError(
                    f"{source} {path}, which does not exist; at the "
                    f"{IsolationLevel.ISOLATED.value} level each granted path is a "
                    f"kernel rule in the child of {subject}, and a rule needs an "
                    "existing path. Create it, or remove the grant."
                )
        origins = origin_rules(modules, subject)
        labelled = (
            *((_MODULE_PATH, path) for paths in origins.values() for path in paths),
            *((_GRANTED_PATH, path) for path in (*read, *write)),
        )
        bag_paths = tuple(path for path in prefixes or () if os.path.lexists(path))
        walks = _walk_each((*(path for _, path in labelled), *bag_paths))
        for what, path in labelled:
            reason = _walk_refusal(what, walks[path])
            if reason is not None:
                raise _grant_link_refusal(subject, reason)
        if declared is not None:
            for path in (*read, *write):
                _refuse_a_moved_declaration(subject, walks[path])
        for paths_of, writes in ((read, False), (write, True)):
            for path in paths_of:
                _refuse_a_path_no_rule_holds(
                    subject,
                    str(walks[path].reached),
                    writes,
                    f"{granted} {walks[path].reached}",
                )
        writable = (
            *(str(walks[path].reached) for path in write),
            *(
                reached
                for reached in (walks[path].reached for path in bag_paths)
                if reached is not None
            ),
        )
        if writable:
            for what, path in labelled:
                reason = _walk_refusal(what, walks[path].against(writable))
                if reason is not None:
                    raise _grant_link_refusal(subject, reason)
        return _walked_grants(
            read=(str(walks[path].reached) for path in read),
            write=(str(walks[path].reached) for path in write),
        )

    def _prefixes(self, arguments: object, subject: str) -> Optional[tuple[str, ...]]:
        """The bag's path prefixes, sorted: those the payload carries, else this driver's."""
        carried = arguments.get(_CARRIED_BAG) if isinstance(arguments, dict) else None
        if carried is not None:
            try:
                return tuple(sorted(bag_from_wire(carried).path_prefixes))
            except ConfigurationError as exc:
                raise SandboxWorkerError(
                    f"The capability bag carried by {subject} is not one a child can "
                    f"rebuild: {exception_text(exc)}",
                    kind=SandboxWorkerError.Kind.REQUEST,
                ) from exc
        if self._bag is None:
            return None
        return tuple(sorted(self._bag.path_prefixes))

    def _mutates(self, arguments: object) -> bool:
        """Whether the tool whose body is the run declares SideEffect.MUTATING.

        A dispatch names its class, the one this process imported to build the request,
        and one that cannot be found here is taken as not mutating, the narrower grant.
        """
        if self._tool is not None:
            return self._tool.side_effect is SideEffect.MUTATING
        named = arguments.get(_CARRIED_TOOL) if isinstance(arguments, dict) else None
        if type(named) is not str:
            return False
        module, _, qualname = named.partition(":")
        cls = getattr(sys.modules.get(module), qualname, None)
        return getattr(cls, "side_effect", None) is SideEffect.MUTATING

    async def _exec(
        self,
        record: _Record,
        argv: Sequence[str],
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: Optional[ComputeBounds],
    ) -> ExecResult:
        try:
            if self._tool is None:
                raise ConfigurationError(
                    "This driver has no tool, so exec has no declarations to read; a "
                    "run with no tool goes through run_entry_point."
                )
            tool = self._tool
            validate_tool_declarations(tool)
            label = tool_name_of(tool, self._tool_name)
            record.label = label
            required = self._declared_level()
            record.required = required
            effective = self._effective(label, required, limits)
            record.bounds = effective
            backend = self._backend
            if backend is None or current_isolation() is not None:
                raise _no_backend(required)
            self._refuse_an_undeclared_level(self.isolation, required, label)
            _check_arguments(label, argv, cwd, stdin)
            paths = PathGrants()
            where = cwd
            if required is IsolationLevel.ISOLATED:
                paths, where = await asyncio.to_thread(self._walked, label, cwd)
        except FairlibError as exc:
            # The backend has not been asked to run anything yet.
            _mark_before_any_child(exc)
            raise
        try:
            result = await backend.exec(
                tuple(argv),
                cwd=where,
                stdin=stdin,
                limits=replace(effective, output_bytes=0),
                required=required,
                confinement=ExecConfinement(programs=tool.executables, paths=paths),
                label=label,
            )
        except (ConfigurationError, CapabilityDeniedError) as exc:
            # A backend refuses typed with nothing run, as exec states.
            _mark_before_any_child(exc)
            raise
        if type(result) is not ExecResult or not isolation_satisfies(
            result.level, required
        ):
            raise self._weaker(label, required, result)
        return _kept(result, effective.output_bytes)

    def _refuse_an_undeclared_level(
        self, declared: Isolation, required: IsolationLevel, subject: str
    ) -> None:
        """Refuse a run no level the backend declares satisfies, before it reaches the backend.

        A backend's own refusal stays its duty, since what it declares can change
        between this read and its exec.
        """
        if any(isolation_satisfies(level, required) for level in declared.levels):
            return
        shown = ", ".join(sorted(level.value for level in declared.levels))
        reason = declared.unavailable_reason
        why = (
            f" The workspace's reason: {log_safe(reason, _REASON_CHARS)}"
            if reason
            else ""
        )
        raise SandboxUnavailableError(
            f"{type_name(self._backend)} declares {shown or 'no level'}, and {subject} needs the "
            f"{required.value} level; nothing ran. Run it on a workspace that reaches "
            f"that level.{why}",
            required=required,
            available=declared.levels,
        )

    def _declared_level(self) -> IsolationLevel:
        """The level the tool's class declares (exec_isolation_of)."""
        level = exec_isolation_of(self._tool)
        if level is None:
            raise ConfigurationError(
                f"Tool {type_name(self._tool)} calls exec and its class declares no "
                "exec_isolation; declare the IsolationLevel its commands run under."
            )
        return level

    def _effective(
        self,
        label: Optional[str],
        required: IsolationLevel,
        limits: Optional[ComputeBounds],
    ) -> ComputeBounds:
        """The bounds this call is held to, limits clamped once to the policy's.

        Only a tool's call reads an entry under its name: with no tool, the name is
        one the caller's own bounds were already computed for.
        """
        if limits is not None and type(limits) is not ComputeBounds:
            whose = (
                "Requested bounds" if self._tool is None else f"The limits of {label}"
            )
            raise ConfigurationError(
                f"{whose} must be a ComputeBounds or None, not a {type_name(limits)}."
            )
        dispatch = (
            None
            if self._tool is None or label is None
            else ComputeBounds.for_tool(
                label, required, ceiling=self._ceiling, named=self._named
            )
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
        tool = self._tool
        declared = None if tool is None else tool.path_grants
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
        self,
        record: _Record,
        outcome: _Outcome,
        bound: Optional[Bound] = None,
        tripped: Optional[ResourceBoundExceededError] = None,
    ) -> None:
        """Write the call's one audit line and emit its one event.

        Its byte counts are the result's, or the partial output a tripped bound kept.
        The level is the backend's answer for a run that completed, raised or tripped
        a bound with an answer; a refused or failed run names none.
        """
        result = record.result
        kept_out = None if tripped is None else tripped.stdout
        kept_err = None if tripped is None else tripped.stderr
        seconds = (
            time.monotonic() - record.started
            if result is None
            else result.duration_seconds
        )
        reached = outcome not in (_Outcome.REFUSED, _Outcome.FAILED)
        achieved = result.level if reached and result is not None else None
        logger.info(
            "Bounded run: entry_point=%s label=%s bounds=%s required=%s achieved=%s "
            "outcome=%s exit_code=%s stdout_bytes=%d stderr_bytes=%d seconds=%.3f",
            log_safe(record.entry_point, _NAME_CHARS * 2),
            bounded(repr(record.label), _NAME_CHARS * 2),
            record.bounds,
            None if record.required is None else record.required.value,
            None if achieved is None else achieved.value,
            outcome.value if bound is None else f"{outcome.value}:{bound.value}",
            None if result is None else result.exit_code,
            _byte_count(kept_out) if result is None else len(result.stdout),
            _byte_count(kept_err) if result is None else len(result.stderr),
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


def _is_declaration(value: object) -> bool:
    """Whether a read member says anything: None, False and empty grants say nothing."""
    if value is None or value is False:
        return False
    return type(value) is not PathGrants or bool(value.read or value.write)


def _declares(tool: "AbstractTool", member: str) -> bool:
    """Whether tool declares member on its type or on its instance, so neither hides the other.

    A declaration that is a property is the instance's read alone.
    """
    on_type = inspect.getattr_static(type(tool), member, None)
    return _is_declaration(getattr(tool, member)) or (
        inspect.getattr_static(type(on_type), "__get__", None) is None
        and _is_declaration(on_type)
    )


def _byte_count(kept: Optional[str]) -> int:
    """The bytes of a stream's partial output a tripped bound kept; 0 with none."""
    return 0 if kept is None else len(kept.encode("utf-8", errors="replace"))


def _named_entry(entry: object) -> str:
    """What the record of a named run calls it, whatever the caller passed as its entry."""
    return entry if type(entry) is str else bounded(repr(entry), _NAME_CHARS)


def _module_of_carried_tool(arguments: object) -> str:
    """The module of the tool class a dispatch's payload names, or the refusal of it."""
    tool = arguments.get(_CARRIED_TOOL) if isinstance(arguments, dict) else None
    if type(tool) is not str or ENTRY_POINT_PATTERN.fullmatch(tool) is None:
        raise SandboxWorkerError(
            "A bounded tool dispatch names its tool as package.module:ClassName; "
            f"got {bounded(repr(tool), _NAME_CHARS)}.",
            kind=SandboxWorkerError.Kind.REQUEST,
        )
    return tool.partition(":")[0]


def _declared_paths(
    tool: Optional["AbstractTool"], subject: str
) -> Optional[tuple[tuple[str, ...], tuple[str, ...]]]:
    """The read and write paths a tool declares; None when it declares none."""
    declared = None if tool is None else tool.path_grants
    if declared is None:
        return None
    if type(declared) is not PathGrants:
        raise ConfigurationError(
            f"The path_grants of {subject} must be a PathGrants or None, not a "
            f"{type_name(declared)}."
        )
    return (declared.read, declared.write) if declared.read or declared.write else None


def _carried_path_grants(
    carried: object, subject: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The read and write paths of a carried path_grants entry, as sent.

    The paths are taken as given and never resolved here: the declaration resolved them
    when it was built, and the walk of each is what the rule is taken from.
    """
    if type(carried) is not dict or sorted(carried) != list(_PATH_GRANT_KEYS):
        raise ConfigurationError(
            f"The path_grants of {subject} must be a mapping of read and write to "
            "lists of absolute paths."
        )
    found: list[tuple[str, ...]] = []
    for key in _PATH_GRANT_KEYS:
        entry = carried[key]
        paths = (
            [path for path in entry if type(path) is str] if type(entry) is list else []
        )
        if (
            type(entry) is not list
            or len(paths) != len(entry)
            or not all(os.path.isabs(path) and "\0" not in path for path in paths)
        ):
            raise ConfigurationError(
                f"The path_grants {key} entry of {subject} must be a list of absolute "
                "paths holding no NUL byte."
            )
        found.append(tuple(paths))
    return found[0], found[1]


def _walk_each(paths: Iterable[str]) -> dict[str, LinkWalk]:
    """One walk of each path, checked against no root yet; a path named twice is walked once."""
    walks: dict[str, LinkWalk] = {}
    for path in paths:
        if path not in walks:
            walks[path] = link_walk(path, ())
    return walks


def _walk_refusal(label: str, walk: LinkWalk) -> Optional[str]:
    """Why the checked walk of the path label names gives no rule; None when it gives one."""
    if walk.unfinished is not None:
        return f"{label} {walk.path} cannot be checked: {walk.unfinished}"
    if walk.link is None:
        return None
    if walk.link == walk.path:
        return (
            f"{label} {walk.link} is a link, which lies under "
            f"the writable path {walk.root}"
        )
    return (
        f"{label} {walk.path} is reached through "
        f"the link {walk.link}, which lies under the writable path {walk.root}"
    )


def _grant_link_refusal(subject: str, reason: str) -> ConfigurationError:
    """The refusal of a dispatch granted a path through a link it may write."""
    return ConfigurationError(
        f"{subject} is granted a path through a link it may write: {reason}. "
        "A call could point that link elsewhere and move the grant, so a "
        "grant is taken only through links no path of its bag and no write "
        "grant of the dispatch holds. Grant the real path, import the tool "
        "from its real path, or keep links out of the bag's paths."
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


def granted_path_refusal(path: str, *, directory: bool, writes: bool) -> Optional[str]:
    """Why no isolated child is ever granted path, or None when one may be.

    It is rule_refusal's answer, the one a child's rule build gives, on this
    process's interpreter and fairlib package: the filesystem root, the
    interpreter and the fairlib package are never granted. directory says
    whether path is a directory, and writes whether it is granted for writing.
    """
    return rule_refusal(
        path,
        directory=directory,
        writes=writes,
        base_prefix=os.path.realpath(sys.base_prefix),
        package=_FAIRLIB_ROOT,
    )


def _refuse_a_path_no_rule_holds(
    label: str, path: str, writes: bool, granted: Optional[str] = None
) -> None:
    """Refuse a walked path that names nothing, or that no isolated child is ever granted.

    The cut can put a bag prefix in a declared path's place, and a path can go after
    its declaration was built, so this looks at what the walk reached and at nothing
    a second lookup would send on. The answer is rule_refusal's, the one a child's
    rule build gives, on this process's interpreter and fairlib package. granted says
    how the path came to be granted; None names only the path.
    """
    try:
        directory = stat.S_ISDIR(os.stat(path).st_mode)
    except OSError as exc:
        raise ConfigurationError(
            f"{label} is granted {path}, which does not exist; at the "
            f"{IsolationLevel.ISOLATED.value} level each granted path is a real path "
            "to grant, so create it or remove the grant."
        ) from exc
    refusal = granted_path_refusal(path, directory=directory, writes=writes)
    if refusal is not None:
        raised = f"{label} is granted {path}" if granted is None else granted
        raise ConfigurationError(
            f"{raised}, which an isolated child is never granted: "
            f"{refusal} Grant a narrower path."
        )


def _no_backend(required: IsolationLevel) -> SandboxUnavailableError:
    """The refusal of a driver with no backend, which says where this call is running."""
    level = current_isolation()
    where = (
        "no workspace is bound to this call; a security manager supplies one, so bind "
        "SecurityManager(LocalWorkspace()) to the agent's executor"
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
