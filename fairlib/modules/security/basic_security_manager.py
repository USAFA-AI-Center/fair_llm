# <NOT_REVIEWED>
# fairlib.modules.security/basic_security_manager.py
"""
This module provides a basic implementation of the AbstractSecurityManager.
"""

import asyncio
import contextvars
import copy
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    List,
    Mapping,
    Optional,
    Pattern,
    Sequence,
    Tuple,
)

from fairlib.core.bounded_dispatch import dispatch_bounds
from fairlib.core.budget import BudgetScope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    BudgetExceededError,
    ConfigurationError,
    EgressPolicyDeniedError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import exact_int, type_name
from fairlib.core.log import get_logger
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
)
from fairlib.modules.security.local_workspace import LocalWorkspace

if TYPE_CHECKING:
    from fairlib.core.interfaces.tools import AbstractTool

logger = get_logger(__name__)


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
    allowlist, and runs bounded and isolated children on its workspace.
    Model-written code runs only in an isolated child, through the
    sandbox_code_execution the base class implements or a code tool's driver;
    nothing runs in this process. The workspace decides what the levels reach:
    the LocalWorkspace it holds when given none confines a child at the isolated
    level on Linux x86_64 with Landlock ABI 4 or later and seccomp, and refuses
    such a run anywhere else.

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
        events: Optional[AgentEventBus] = None,
        compute_bounds: Optional[ComputeBounds] = None,
        bounded_tools: Optional[Mapping[str, ComputeBounds]] = None,
        workspace: Optional[AbstractWorkspace] = None,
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
            workspace: Where every bounded and isolated run goes. None means a
                LocalWorkspace, on this host.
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
        if workspace is not None and not isinstance(workspace, AbstractWorkspace):
            raise ConfigurationError(
                "workspace must be an AbstractWorkspace or None, not a "
                f"{type_name(workspace)}."
            )
        self._compute_bounds = compute_bounds
        self._bounded_tools = dict(bounded_tools) if bounded_tools is not None else None
        self.validation_patterns = patterns or DEFAULT_PROMPT_INJECTION_PATTERNS
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        self._capability_bag = capability_bag
        self._external_run = _ExternalRunBudget(
            ceiling=exact_int(
                external_call_ceiling, "BasicSecurityManager external_call_ceiling"
            )
        )
        # Clones from with_capability_bag share _external_run but must not
        # reset it when a worker agent begins its own arun().
        self._owns_external_run = True
        self._events = events
        # A workspace holds no per-run state, so the shallow copy that
        # with_capability_bag makes shares it correctly. The manager stores
        # no bounds: the effective bounds are computed at each call.
        self._workspace = LocalWorkspace() if workspace is None else workspace
        logger.info("BasicSecurityManager initialized.")

    @classmethod
    def from_settings(cls, settings: object) -> "BasicSecurityManager":
        """Construct a manager from AppSettings: the egress allowlist, the grants and the EXTERNAL ceiling.

        security.grants, when set, becomes the manager's capability bag
        (CapabilityBag.from_grants); null attaches none, so no grants are
        enforced. limits.budget.max_external_calls is read as an exact int.
        """
        security = getattr(settings, "security", None)
        allowed = (
            getattr(security, "allowed_egress", None) if security is not None else None
        )
        grants = getattr(security, "grants", None) if security is not None else None
        bag = (
            None
            if grants is None
            else CapabilityBag.from_grants(
                tools=grants.tools,
                path_prefixes=grants.path_prefixes,
                hosts=grants.hosts,
                models=grants.models,
            )
        )
        budget = getattr(getattr(settings, "limits", None), "budget", None)
        ceiling = getattr(budget, "max_external_calls", 0) if budget else 0
        return cls(
            allowed_egress=allowed,
            external_call_ceiling=exact_int(
                0 if ceiling is None else ceiling, "limits.budget.max_external_calls"
            ),
            capability_bag=bag,
        )

    def set_external_tool_ceiling(self, ceiling: int) -> None:
        """Set the per-run EXTERNAL tool-call ceiling; 0 means unlimited.

        ceiling is an exact non-negative int, or ConfigurationError.
        """
        checked = exact_int(ceiling, "BasicSecurityManager external tool ceiling")
        with self._external_run.lock:
            self._external_run.ceiling = checked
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

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Attach the bus this manager emits on, replacing any bus bound before.

        It carries BudgetExceededEvent when the EXTERNAL call ceiling is
        crossed and one BoundedRunEvent for each bounded or isolated run,
        including the runs of sandbox_code_execution and of the code tools'
        drivers. from_settings binds no bus, and a manager without a bus
        emits nothing. A copy from
        with_capability_bag starts with the bus this manager holds when the
        copy is made; a later bind on either one does not reach the other.
        A SimpleAgent whose executor holds this manager binds it to the
        agent's own bus when the agent is built, so the runs of that agent's
        tools are seen by subscribing on the agent's events; a manager
        shared by two agents emits on the bus of the agent built last.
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
        A refused read of the bag raises its ConfigurationError, a security
        refusal that ends the agent run (ToolCallResult.security_refusal).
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

        What the workspace every bounded run of this manager goes to declares.
        On a LocalWorkspace: BOUNDED on a verified platform, ISOLATED beside it
        where the kernel probe finds the confinement the isolated level needs,
        and the empty set elsewhere.
        """
        return ManagedWorkspace(self._workspace, None).isolation.levels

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

        The synchronous form of arun_bounded, with the same parameters, event,
        result and errors. On a thread with a running loop it blocks that loop
        and the run takes a thread of its own, where its event is emitted.
        """
        call = self.arun_bounded(
            entry_point,
            arguments,
            bounds=bounds,
            required=required,
            tool_name=tool_name,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(call)
        with ThreadPoolExecutor(1) as thread:
            context = contextvars.copy_context()
            return thread.submit(context.run, asyncio.run, call).result()

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
    ) -> BoundedResult:
        """Run a registered entry point on this manager's workspace, off the event loop.

        The effective bounds are the per-call value clamped to limits.compute
        at call time. A request the manager cannot accept, because required
        is not an IsolationLevel, tool_name is not text or the bounds cannot be
        computed, raises ConfigurationError before a run exists and emits nothing.
        Every accepted run, whatever its outcome, emits one BoundedRunEvent on
        this loop to the bus this manager holds when the call starts (events= at
        construction, or bind_event_bus); a manager with no bus emits nothing. A
        request accepted and then refused before any child starts - the code-run
        entry point asked for below IsolationLevel.ISOLATED, a capability bag
        grant that does not exist, a level or a task scope the workspace does not
        reach - raises its error with a REFUSED event.

        A cancelled await stops the child and returns once the whole process group
        is dead, as AbstractWorkspace.exec states, and the run's one event, a
        FAILED one, is emitted before the cancel reaches the caller. The wall
        clock starts when the child is spawned. A child running with wall 0 keeps
        its thread until it ends and blocks interpreter exit, as any unbounded
        thread does.
        """
        driver = ManagedWorkspace(
            self._workspace,
            None,
            events=self._events,
            required=required,
            tool_name=tool_name,
        )
        return await driver.run_entry_point(entry_point, arguments, limits=bounds)
