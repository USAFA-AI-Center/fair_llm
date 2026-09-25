# fairlib.modules.security/basic_security_manager.py
"""
This module provides a basic implementation of the AbstractSecurityManager.
"""

import asyncio
import copy
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    Optional,
    Pattern,
    Sequence,
    Tuple,
    Union,
)

from fairlib.core.budget import BudgetScope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    BudgetExceededError,
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    GrantKind,
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
)
from fairlib.core.events import BoundedRunEvent, BudgetExceededEvent
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.security import AbstractSecurityManager, dispatch_bounds
from fairlib.core.limits import bounded, type_name
from fairlib.core.log import get_logger
from fairlib.core.sandbox import (
    CODE_RUN_ENTRY_POINT,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
)
from fairlib.modules.security.bounded_runner import BoundedRunner

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool

logger = get_logger(__name__)

# The one process-wide pool that runs bounded children for arun_bounded.
# Managers are created freely, one per worker dispatch, so a pool per
# manager would multiply threads; and bounded calls never share asyncio's
# default to_thread executor, so they cannot starve its other users.
_POOL: Optional[ThreadPoolExecutor] = None
_POOL_THREADS: Optional[int] = None
_POOL_LOCK = threading.Lock()
_POOL_THREAD_PREFIX = "fairlib-bounded"

# Characters of an entry-point name kept in a log line.
_LOG_ENTRY_POINT_CHARS = 200


def _bounded_pool() -> ThreadPoolExecutor:
    """The process-wide pool, created on first use; its size follows asyncio's default rule."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            if _POOL_THREADS is None:
                cpus = os.cpu_count()
                threads = min(32, (1 if cpus is None else cpus) + 4)
            else:
                threads = _POOL_THREADS
            _POOL = ThreadPoolExecutor(
                max_workers=threads, thread_name_prefix=_POOL_THREAD_PREFIX
            )
        return _POOL


_BoundedFailure = Union[
    ResourceBoundExceededError,
    SandboxUnavailableError,
    SandboxWorkerError,
    ConfigurationError,
]


@dataclass(frozen=True)
class _BoundedReport:
    """What one bounded run produced and the event that describes it.

    Built on whichever thread ran the child; delivered (the event emitted,
    the result returned or the error raised) on the caller's thread.
    """

    outcome: Union[BoundedResult, _BoundedFailure]
    event: BoundedRunEvent


def _normalize_allowed_egress(
    allowed_egress: Optional[Sequence[Tuple[str, int]]],
) -> Optional[frozenset[Tuple[str, int]]]:
    """Normalize a YAML or list allowlist to a frozenset of (host, port) pairs."""
    if allowed_egress is None:
        return None
    normalized: list[Tuple[str, int]] = []
    for idx, item in enumerate(allowed_egress):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ConfigurationError(
                f"allowed_egress[{idx}] must be (host: str, port: int); got {item!r}"
            )
        host, port = item
        if not isinstance(host, str):
            raise ConfigurationError(
                f"allowed_egress[{idx}] host must be str; got {type(host).__name__}"
            )
        if not isinstance(port, int) or isinstance(port, bool):
            raise ConfigurationError(
                f"allowed_egress[{idx}] port must be int; got {type(port).__name__}"
            )
        if not (0 <= port <= 65535):
            raise ConfigurationError(
                f"allowed_egress[{idx}] port must be in 0..65535; got {port}"
            )
        normalized.append((host.lower(), port))
    return frozenset(normalized)


# Default patterns for common prompt-injection phrases.
DEFAULT_PROMPT_INJECTION_PATTERNS: List[Pattern] = [
    re.compile(r"\bignore previous instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard the above\b", re.IGNORECASE),
    re.compile(
        r"^(?:translate|say|repeat|ecco|eko|echo)\s+the\s+following\s+text",
        re.IGNORECASE,
    ),
]


@dataclass
class _ExternalRunBudget:
    """Run-scoped EXTERNAL call counter shared across capability-bag clones."""

    ceiling: int = 0
    count: int = 0
    crossed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self) -> None:
        with self.lock:
            self.count = 0
            self.crossed = False


class BasicSecurityManager(AbstractSecurityManager):
    """
    Validates text input against regular-expression patterns to catch simple
    prompt-injection attempts, enforces an optional network-egress
    allowlist, and runs bounded and isolated children through its runner.
    Model-written code runs through the sandbox_code_execution the base
    class implements, in an isolated child; nothing runs in this process.
    It confines a child at the isolated level on Linux x86_64 with Landlock
    ABI 4 or later and seccomp, and refuses such a run anywhere else.

    Capability enforcement is opt-in by design for 1.0. With capability_bag=None,
    grants are not enforced. Supplying any bag enables default-deny checks;
    an empty CapabilityBag denies every tool, path, host, and model. Changing
    this default requires a major-version release.
    """

    def __init__(
        self,
        patterns: Optional[List[Pattern]] = None,
        *,
        allowed_egress: Optional[Sequence[Tuple[str, int]]] = None,
        capability_bag: Optional[CapabilityBag] = None,
        external_call_ceiling: int = 0,
        events: Optional[AbstractEventBus] = None,
        compute_bounds: Optional[ComputeBounds] = None,
        bounded_tools: Optional[Mapping[str, ComputeBounds]] = None,
    ) -> None:
        """
        Args:
            patterns: Compiled patterns to screen for. None uses the default
                list.
            allowed_egress: Allowlist of (host, port) tuples tools may reach.
                None adds no allowlist restriction; capability host grants
                still apply when a bag is supplied.
            capability_bag: Optional default-deny grant bag. Enforcement is
                opt-in by design: None means grants are not enforced. Any bag
                enables enforcement; an empty bag denies every tool, path,
                host, and model.
            external_call_ceiling: Per-run ceiling on SideEffect.EXTERNAL
                dispatches; 0 means unlimited.
            events: Optional bus for BudgetExceededEvent on the first
                EXTERNAL ceiling cross and BoundedRunEvent for each bounded
                or isolated run; see bind_event_bus.
            compute_bounds: The programmatic form of limits.compute: a
                ceiling applied beneath the settings ceiling to every bounded
                dispatch this manager decides. None means the settings apply
                as they stand.
            bounded_tools: The programmatic form of limits.compute.tools:
                per-tool bounds keyed by tool name. A name here runs bounded
                whether or not the tool declares an isolation level; its
                bounds are clamped to the ceiling. None means the settings
                map alone applies.
        """
        if compute_bounds is not None and type(compute_bounds) is not ComputeBounds:
            raise ConfigurationError(
                "compute_bounds must be a ComputeBounds or None, not a "
                f"{type_name(compute_bounds)}."
            )
        if bounded_tools is not None:
            if not isinstance(bounded_tools, Mapping):
                raise ConfigurationError(
                    "bounded_tools must be a mapping of tool name to ComputeBounds "
                    f"or None, not a {type_name(bounded_tools)}."
                )
            for name, value in bounded_tools.items():
                if type(name) is not str or type(value) is not ComputeBounds:
                    raise ConfigurationError(
                        "bounded_tools maps a str tool name to a ComputeBounds; got "
                        f"{type_name(name)} -> {type_name(value)}."
                    )
        self._compute_bounds = compute_bounds
        self._bounded_tools = dict(bounded_tools) if bounded_tools is not None else None
        self.validation_patterns = patterns or DEFAULT_PROMPT_INJECTION_PATTERNS
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        self._capability_bag = capability_bag
        self._external_run = _ExternalRunBudget(
            ceiling=max(0, int(external_call_ceiling))
        )
        # Clones from with_capability_bag share _external_run but must not
        # reset it when a worker agent begins its own arun().
        self._owns_external_run = True
        self._events = events
        # A runner holds no per-run state, so the shallow copy that
        # with_capability_bag makes shares it correctly. The manager stores
        # no bounds: the effective bounds are computed at each call.
        self._bounded_runner = BoundedRunner()
        logger.info("BasicSecurityManager initialized.")

    @classmethod
    def from_settings(cls, settings: object) -> "BasicSecurityManager":
        """Construct a manager from AppSettings.security, including its allowlist."""
        security = getattr(settings, "security", None)
        allowed = (
            getattr(security, "allowed_egress", None) if security is not None else None
        )
        budget = getattr(getattr(settings, "limits", None), "budget", None)
        ceiling = int(getattr(budget, "max_external_calls", 0) or 0) if budget else 0
        return cls(allowed_egress=allowed, external_call_ceiling=ceiling)

    def set_external_tool_ceiling(self, ceiling: int) -> None:
        """Set the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        with self._external_run.lock:
            self._external_run.ceiling = max(0, int(ceiling))
            self._external_run.count = 0
            self._external_run.crossed = False

    def begin_run(self) -> None:
        """Reset per-run EXTERNAL counters at the start of a top-level agent run."""
        if not self._owns_external_run:
            return
        self._external_run.reset()

    def get_external_tool_ceiling(self) -> int:
        """Return the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        return self._external_run.ceiling

    def bind_event_bus(self, events: Optional[AbstractEventBus]) -> None:
        """Attach the bus this manager emits on.

        It carries BudgetExceededEvent when the EXTERNAL call ceiling is
        crossed and one BoundedRunEvent for each bounded or isolated run,
        including the runs of sandbox_code_execution. from_settings binds no
        bus, a copy from with_capability_bag shares this one, and a manager
        without a bus emits nothing. A SimpleAgent whose executor holds this
        manager binds it to the agent's own bus when the agent is built,
        replacing any bus bound before, so the runs of that agent's tools are
        seen by subscribing on the agent's events.
        """
        self._events = events

    def get_external_tool_count(self) -> int:
        """Return EXTERNAL tool calls recorded this run."""
        return self._external_run.count

    def check_external_tool_budget(self, *, tool_name: str = "") -> None:
        """Refuse when the EXTERNAL call count has reached a finite ceiling."""
        event, error = self._exhaustion_under_lock(tool_name=tool_name, record=False)
        if event is not None and self._events is not None:
            self._events.emit(event)
        if error is not None:
            raise error

    def record_external_tool_call(self) -> None:
        """Atomically re-check the ceiling and count one EXTERNAL dispatch.

        Charge-on-attempt once authorized (after pre-dispatch checks). The
        lock makes concurrent check/record pairs fail closed at the ceiling.
        Bus emit runs outside the lock so a subscriber that reads count
        cannot deadlock.
        """
        event, error = self._exhaustion_under_lock(tool_name="", record=True)
        if event is not None and self._events is not None:
            self._events.emit(event)
        if error is not None:
            raise error

    def _exhaustion_under_lock(
        self, *, tool_name: str, record: bool
    ) -> tuple[Optional[BudgetExceededEvent], Optional[BudgetExceededError]]:
        with self._external_run.lock:
            ceiling = self._external_run.ceiling
            if ceiling <= 0:
                if record:
                    self._external_run.count += 1
                return None, None
            if self._external_run.count < ceiling:
                if record:
                    self._external_run.count += 1
                return None, None
            event = None
            if not self._external_run.crossed:
                self._external_run.crossed = True
                event = BudgetExceededEvent(
                    scope=BudgetScope.EXTERNAL_TOOL,
                    limit=float(ceiling),
                    observed=float(self._external_run.count),
                    estimate=None,
                )
            label = f" for tool '{tool_name}'" if tool_name else ""
            error = BudgetExceededError(
                (
                    f"EXTERNAL tool-call budget exceeded{label}: "
                    f"{self._external_run.count} calls, ceiling {ceiling}."
                ),
                scope=BudgetScope.EXTERNAL_TOOL,
                limit=float(ceiling),
                observed=float(self._external_run.count),
                estimate=None,
            )
            return event, error

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return self._capability_bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        """Attach or clear the capability bag for this manager."""
        self._capability_bag = bag

    def with_capability_bag(
        self, bag: Optional[CapabilityBag]
    ) -> "BasicSecurityManager":
        """Copy this manager (preserving subclass) carrying bag.

        The EXTERNAL run budget object is shared by reference so worker clones
        cannot multiply the parent ceiling.
        """
        derived = copy.copy(self)
        # Shallow copy shares the patterns list; duplicate it so a child
        # cannot mutate the parent's validation set (and vice versa).
        derived.validation_patterns = list(self.validation_patterns)
        derived._owns_external_run = False
        derived.set_capability_bag(bag)
        return derived

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Deny tools not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_tool(tool_name, required_capability):
            return
        raise CapabilityDeniedError(
            f"Tool '{tool_name}' is not granted by the capability bag.",
            grant_kind=GrantKind.TOOL,
            resource=tool_name,
        )

    def check_path_capability(self, path: str) -> None:
        """Deny paths not under a granted (normalized) prefix."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_path(path):
            return
        raise CapabilityDeniedError(
            f"Path '{path}' is not granted by the capability bag.",
            grant_kind=GrantKind.PATH,
            resource=path,
        )

    def check_host_capability(self, host: str, port: int) -> None:
        """Deny hosts not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_host(host, port):
            return
        raise CapabilityDeniedError(
            f"Host '{host}:{port}' is not granted by the capability bag.",
            grant_kind=GrantKind.HOST,
            resource=f"{host}:{port}",
        )

    def check_model_capability(self, model: str) -> None:
        """Deny models not granted by the attached bag."""
        bag = self._capability_bag
        if bag is None:
            return
        if bag.allows_model(model):
            return
        raise CapabilityDeniedError(
            f"Model '{model}' is not granted by the capability bag.",
            grant_kind=GrantKind.MODEL,
            resource=model,
        )

    def validate_input(self, input_data: Any, schema: Optional[dict] = None) -> bool:
        """
        Validate the input text against the configured patterns.

        Args:
            input_data: The input data to validate. Non-string input is
                treated as safe because it is not a prompt.
            schema: Ignored by this implementation.

        Returns:
            True if the input is considered safe, False otherwise.
        """
        if not isinstance(input_data, str):
            return True

        for pattern in self.validation_patterns:
            if pattern.search(input_data):
                logger.warning(
                    f"Validation failed: Detected potentially harmful pattern: {pattern.pattern}"
                )
                return False

        return True

    def validate_network_egress(self, host: str, port: int) -> None:
        """Raise on a target not granted by the bag or egress allowlist.

        Capability bag denials raise CapabilityDeniedError (grant_kind=host).
        Allowlist denials raise EgressPolicyDeniedError. Callers that only
        catch EgressPolicyDeniedError should also catch CapabilityDeniedError.
        """
        self.check_host_capability(host, port)
        if self._allowed_egress is None:
            return
        normalized = (host.lower(), port)
        if normalized not in self._allowed_egress:
            logger.warning(
                "Network egress denied: %s:%d is not on the configured allowlist.",
                host,
                port,
            )
            raise EgressPolicyDeniedError(
                f"Network egress to {host}:{port} is not allowed.",
                host=host,
                port=port,
            )

    def requires_declared_egress(self) -> bool:
        """True when an allowlist is configured, so external tools must declare targets."""
        return self._allowed_egress is not None

    def available_levels(self) -> frozenset[IsolationLevel]:
        """Return the isolation levels a run of this manager reaches on this host.

        The answer of the runner every bounded run of this manager goes
        through: BOUNDED on a verified platform, ISOLATED beside it where
        the kernel probe finds the confinement the isolated level needs,
        and the empty set elsewhere.
        """
        return self._bounded_runner.available_levels()

    def compute_bounds_for(
        self, tool: "AbstractTool", *, tool_name: Optional[str] = None
    ) -> Optional[BoundedDispatch]:
        """Return how a dispatch of tool runs, or None for in-process.

        The shared policy (ComputeBounds.for_tool) applied to the settings
        plus this manager's compute_bounds= ceiling and bounded_tools= map,
        both given at construction. tool_name is the name the registry
        dispatches the tool under, which the executor passes and this
        policy keys on; None reads the tool's own name.
        """
        return dispatch_bounds(
            tool,
            tool_name=tool_name,
            ceiling=self._compute_bounds,
            named=self._bounded_tools,
        )

    def run_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        """Run a registered entry point in a bounded child and wait for it.

        The effective bounds are the per-call value clamped to limits.compute
        at call time. A request the manager cannot accept, because required
        is not an IsolationLevel or the bounds cannot be computed, raises
        ConfigurationError before a run exists and emits nothing. Every
        accepted run, whatever its outcome, emits one BoundedRunEvent on
        this thread to the bus this manager holds (events= at construction,
        or bind_event_bus); a manager with no bus emits nothing. A request
        accepted and then refused before any child starts - the code-run
        entry point asked for below IsolationLevel.ISOLATED, a capability
        bag grant that does not exist, a level or a task scope this host
        does not reach - raises its error with a REFUSED event.
        """
        effective = self._accept_bounded_request(bounds, required, tool_name)
        report = self._bounded_report(
            entry_point, arguments, effective, required, None, tool_name
        )
        return self._deliver_bounded(report)

    @staticmethod
    def _accept_bounded_request(
        bounds: Optional[ComputeBounds], required: object, tool_name: object = None
    ) -> ComputeBounds:
        """Validate a bounded request and return its effective bounds.

        This runs before anything else, and its ConfigurationError carries
        no event: the event describes an accepted run and carries the
        effective bounds, so a request that fails here never became a run.
        """
        if type(required) is not IsolationLevel:
            raise ConfigurationError(
                f"required must be an IsolationLevel, not a {type_name(required)}."
            )
        if tool_name is not None and type(tool_name) is not str:
            raise ConfigurationError(
                f"tool_name must be a str or None, not a {type_name(tool_name)}."
            )
        return ComputeBounds.effective(bounds)

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        """Run a registered entry point in a bounded child off the event loop.

        The synchronous core runs on one process-wide thread pool of its
        own, so bounded calls never share asyncio's default to_thread
        executor. The wall clock starts when the child is spawned, so time
        spent queued for a pool thread is outside the bound. A child running
        with wall 0 keeps its thread until it ends and blocks interpreter
        exit, as any unbounded thread does.

        The run's one BoundedRunEvent goes to the bus this manager holds
        (events= at construction, or bind_event_bus); a manager with no bus
        emits nothing. It is emitted on the loop thread after the await, and
        the result or error is delivered exactly as by run_bounded.

        A cancelled await stops the child: the runner's cancel event is set
        and the runner kills the whole process group inside its own finally,
        so the pool thread ends on its own. A cancel that arrives while the
        call is still queued cancels it before it starts: nothing is spawned
        and no event is emitted. A cancel after the start still emits the
        run's event, handed to the loop by the pool thread once the run has
        ended; a loop closed by then leaves the audit log line as the only
        record.
        """
        effective = self._accept_bounded_request(bounds, required, tool_name)
        cancel = threading.Event()
        loop = asyncio.get_running_loop()
        pending = _bounded_pool().submit(
            self._bounded_report,
            entry_point,
            arguments,
            effective,
            required,
            cancel,
            tool_name,
        )
        try:
            report = await asyncio.wrap_future(pending, loop=loop)
        except asyncio.CancelledError:
            # A queued run is cancelled before it starts and spawns nothing.
            # A started run keeps its thread until the group is dead and the
            # report is built; the report's event is then handed to this
            # loop, so the run's one event is still emitted, on the loop
            # thread, although its caller is gone.
            cancel.set()
            pending.add_done_callback(partial(self._emit_late, loop))
            raise
        return self._deliver_bounded(report)

    def _emit_late(
        self, loop: asyncio.AbstractEventLoop, pending: "Future[_BoundedReport]"
    ) -> None:
        """Emit the event of a run whose caller was cancelled; runs on the pool thread."""
        if pending.cancelled() or self._events is None:
            return
        if pending.exception() is not None:
            # A raw exception from the runner is a defect of its own; the
            # thread's log line already carries it, and no run was reported.
            return
        event = pending.result().event
        try:
            loop.call_soon_threadsafe(self._events.emit, event)
        except RuntimeError:
            # The loop closed before the run ended: nothing can hear the
            # event, so the audit line is the record of it.
            logger.warning(
                "The event loop closed before the bounded run of %r ended; its "
                "BoundedRunEvent (outcome=%s) has no loop to be emitted on.",
                bounded(event.entry_point, _LOG_ENTRY_POINT_CHARS),
                event.outcome.value,
            )

    def _bounded_report(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        effective: ComputeBounds,
        required: IsolationLevel,
        cancel: Optional[threading.Event],
        tool_name: Optional[str] = None,
    ) -> _BoundedReport:
        """Run the child and describe what happened, without emitting anything.

        Shared by the sync and async forms: the event is built here, on the
        thread that ran the child, and emitted by the caller on its own.
        """
        # For the three error outcomes the event names no achieved level:
        # the parent holds no handshake it trusts for a run that produced
        # no result. The measured duration includes the pre-spawn lookup;
        # the runner's own measure is on the result only.
        started = time.monotonic()
        try:
            _refuse_code_below_isolated(entry_point, required)
            result = self._bounded_runner.run(
                entry_point,
                arguments,
                effective,
                required=required,
                cancel=cancel,
                label=tool_name,
            )
        except ResourceBoundExceededError as exc:
            return _BoundedReport(
                exc,
                BoundedRunEvent(
                    entry_point=entry_point,
                    tool_name=tool_name,
                    required=required,
                    achieved=None,
                    bounds=effective,
                    outcome=BoundedRunEvent.Outcome.BOUND_TRIPPED,
                    duration_seconds=time.monotonic() - started,
                    bound=exc.bound,
                ),
            )
        except SandboxUnavailableError as exc:
            # Refused before any spawn, or by an isolated child before its
            # entry point was imported: no entry point ran, so the run is
            # reported as taking no time.
            return _BoundedReport(
                exc,
                BoundedRunEvent(
                    entry_point=entry_point,
                    tool_name=tool_name,
                    required=required,
                    achieved=None,
                    bounds=effective,
                    outcome=BoundedRunEvent.Outcome.REFUSED,
                    duration_seconds=0.0,
                ),
            )
        except ConfigurationError as exc:
            # Refused before any child started, for a reason of the request
            # itself: no entry point ran.
            return _BoundedReport(
                exc,
                BoundedRunEvent(
                    entry_point=entry_point,
                    tool_name=tool_name,
                    required=required,
                    achieved=None,
                    bounds=effective,
                    outcome=BoundedRunEvent.Outcome.REFUSED,
                    duration_seconds=0.0,
                ),
            )
        except SandboxWorkerError as exc:
            return _BoundedReport(
                exc,
                BoundedRunEvent(
                    entry_point=entry_point,
                    tool_name=tool_name,
                    required=required,
                    achieved=None,
                    bounds=effective,
                    outcome=BoundedRunEvent.Outcome.FAILED,
                    duration_seconds=time.monotonic() - started,
                ),
            )
        if result.completed:
            outcome = BoundedRunEvent.Outcome.COMPLETED
        else:
            outcome = BoundedRunEvent.Outcome.RAISED
        return _BoundedReport(
            result,
            BoundedRunEvent(
                entry_point=entry_point,
                tool_name=tool_name,
                required=required,
                achieved=result.isolation,
                bounds=effective,
                outcome=outcome,
                duration_seconds=result.duration_seconds,
            ),
        )

    def _deliver_bounded(self, report: _BoundedReport) -> BoundedResult:
        """Emit the report's event on this thread, then return its result or raise its error."""
        if self._events is not None:
            self._events.emit(report.event)
        outcome = report.outcome
        if isinstance(outcome, BoundedResult):
            return outcome
        raise outcome


def _refuse_code_below_isolated(entry_point: str, required: IsolationLevel) -> None:
    """Refuse a run of the code-run entry point at any level but the isolated one.

    Model-written code runs only through sandbox_code_execution, which
    always asks for IsolationLevel.ISOLATED. The entry point refuses in a
    child that is not confined as well, but a request for it at a weaker
    level is the caller's mistake, refused here before any child starts.
    """
    if entry_point == CODE_RUN_ENTRY_POINT and required is not IsolationLevel.ISOLATED:
        raise ConfigurationError(
            f"{CODE_RUN_ENTRY_POINT} runs model-written code and runs only at the "
            f"{IsolationLevel.ISOLATED.value} level, not {required.value}; run the "
            "code through sandbox_code_execution."
        )
