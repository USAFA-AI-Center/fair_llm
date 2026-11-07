# <NOT_REVIEWED>
"""The security manager: input screening, capability grants, egress policy and bounded runs."""

import copy
import re
import threading
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    List,
    Mapping,
    Optional,
    Pattern,
    Sequence,
    Tuple,
)

from pydantic import BaseModel

from fairlib.core.bounded_dispatch import (
    _mark_before_any_child,
    bounded_tool_output,
    dispatch_bounds,
    require_reached_level,
    tool_name_of,
)
from fairlib.core.bounded_request import bounded_tool_request
from fairlib.core.budget import BudgetScope
from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import (
    BudgetExceededError,
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    FairlibError,
    GrantKind,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import BudgetExceededEvent, Verdict
from fairlib.core.interfaces.authorizer import Authorizer
from fairlib.core.interfaces.input_channel import InputChannel
from fairlib.core.interfaces.input_screen import InputScreen
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import (
    exact_int,
    exact_isinstance,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.managed_workspace import ManagedWorkspace
from fairlib.core.sandbox import (
    BOUNDED_TOOL_ENTRY_POINT,
    BoundedDispatch,
    BoundedResult,
    ComputeBounds,
    IsolationLevel,
    JsonValue,
)
from fairlib.core.security_context import _bag_of
from fairlib.core.tool_declarations import validate_tool_declarations
from fairlib.core.types import ToolCallContext, ToolOutput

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


async def default_input_screen(text: str) -> Verdict:
    """The InputScreen a manager with none of its own screens tool input with.

    It approves text that no pattern in DEFAULT_PROMPT_INJECTION_PATTERNS
    matches, and rejects a match with a reason naming the pattern that
    matched, never the text. A screen with patterns of its own is a short
    function of the same shape. Passed as input_screen it also judges user
    turns and tool results, where its patterns refuse some ordinary requests,
    such as one that starts "Translate the following text".
    """
    for pattern in DEFAULT_PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return Verdict.reject(
                f"It matches the prompt-injection pattern '{pattern.pattern}'."
            )
    return Verdict.approve()


async def _screen_verdict(screen: InputScreen, text: str) -> Verdict:
    """The verdict screen gives on text, refused typed when it is not one.

    A FairlibError the screen raises propagates as raised. Any other raise,
    or an answer that is not a Verdict with a bool approved and a str
    feedback, is a ConfigurationError naming what came back, so nothing but
    a real approval reads as one. The answer is read once and a plain Verdict
    built from what was read comes back, so no later read reaches the
    screen's own object.
    """
    try:
        answer = await screen(text)
    except Exception as exc:
        if exact_isinstance(exc, FairlibError):
            raise
        raise ConfigurationError(
            f"The input screen raised {exception_type_name(exc)}: {exception_text(exc)}"
        ) from exc
    if not exact_isinstance(answer, Verdict):
        raise ConfigurationError(
            f"The input screen answered a {type_name(answer)}, not a Verdict."
        )
    try:
        approved = answer.approved
        feedback = answer.feedback
    except Exception as exc:
        raise ConfigurationError(
            "The input screen answered a Verdict that cannot be read: "
            f"{exception_type_name(exc)}"
        ) from exc
    if type(approved) is not bool or not exact_isinstance(feedback, str):
        raise ConfigurationError(
            f"The input screen answered a Verdict whose approved is a "
            f"{type_name(approved)} and whose feedback is a {type_name(feedback)}; "
            "it takes a bool and a str."
        )
    return Verdict(approved=approved, feedback=feedback)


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


def checked_authorizers(value: object, owner: str) -> Tuple[Authorizer, ...]:
    """Return value as a tuple of authorizers, each an Authorizer with a non-empty str name.

    Raises:
        ConfigurationError: When value is not a list or a tuple, or holds
            anything else, naming owner.
    """
    if not isinstance(value, (list, tuple)):
        raise ConfigurationError(
            f"{owner} takes authorizers as a list or a tuple of Authorizer, "
            f"not a {type_name(value)}."
        )
    held = tuple(value)
    for authorizer in held:
        if not exact_isinstance(authorizer, Authorizer):
            raise ConfigurationError(
                f"{owner} takes Authorizer instances as authorizers, not a "
                f"{type_name(authorizer)}."
            )
        try:
            name = authorizer.name
        except Exception as exc:
            raise ConfigurationError(
                f"{owner} could not read the name of the authorizer "
                f"{type_name(authorizer)}: {exception_type_name(exc)}."
            ) from exc
        if type(name) is not str or not name.strip():
            raise ConfigurationError(
                f"The authorizer {type_name(authorizer)} declares a name that is "
                "not a non-empty str; each AuthorizationEvent names who decided by it."
            )
    return held


def checked_security_manager(value: object, owner: str) -> "SecurityManager":
    """Return value when it is a SecurityManager; a caller that takes a manager runs this first.

    Raises:
        ConfigurationError: When it is not, naming owner and the type got, and saying
            how to build one.
    """
    if exact_isinstance(value, SecurityManager):
        return value
    raise ConfigurationError(
        f"{owner} takes a SecurityManager; got {type_name(value)}. Build one over "
        "a workspace, as SecurityManager(LocalWorkspace()), and pass it a policy "
        "of your own: authorizers=, input_screen=, capability_bag=, "
        "allowed_egress= and the compute bounds."
    )


class SecurityManager:
    """Screens input, enforces grants and egress policy, and runs children on its workspace.

    Pass it the workspace its runs go to: SecurityManager(LocalWorkspace()), or
    your own AbstractWorkspace. The workspace decides what the levels reach. A
    LocalWorkspace confines a child at the isolated level on Linux x86_64 with
    Landlock ABI 4 or later and seccomp, and refuses such a run anywhere else.

    A manager gives two guarantees. The first is bounded compute for fairlib's
    own code: arun_bounded runs a registered entry point in a child process
    under a ComputeBounds. That is a resource bound, not isolation. A BOUNDED
    child runs as the same user with no isolation; it can read the user's files,
    SSH keys and .env; read the parent's environment through
    /proc/<ppid>/environ; open any socket, including a reachable docker.sock;
    signal or kill the agent; and escape the group kill by leaving the process
    group, with setpgid() or setsid(). RLIMIT_CPU is per process, not per tree;
    the number of processes and threads the child's tree holds is bounded only
    by the max_tasks bound, where a user systemd session can hold it; disk is
    bounded only per file, by the file_bytes bound when it is set, never as a
    total, and the removal of the child's work directory after the kill is not
    time-bounded either. BOUNDED is for fairlib's own compute, never for
    model-written code. The second is execution of model-written code only in a
    child at IsolationLevel.ISOLATED, never in this process, through a code
    tool's driver: the child reads only the interpreter, its libraries and the
    code it runs, writes only its own working directory, opens no network or
    listening socket (only a connected Unix stream pair) and signals nothing
    outside its own process group. A host that cannot give that level refuses
    the run. Code that needs the level reads it from current_isolation in the
    child and refuses below it, and fairlib's bounded worker alone binds it
    there, so a run goes through that worker.

    Alongside both, an input screen judges each tool call's input before the
    tool runs: the InputScreen passed as input_screen, or default_input_screen,
    which catches simple prompt-injection phrases. A screen passed in also
    judges each user turn before its run starts and each tool result's text
    before the model reads it; with none passed, neither is screened. An
    optional allowlist governs declared network egress.

    Capability enforcement is opt-in by design for 1.0. With capability_bag=None,
    grants are not enforced. Supplying any bag enables default-deny checks;
    an empty CapabilityBag denies every tool, path, host, and model, and
    check_egress asks the same check, so a bag governs declared egress
    too. Changing this default requires a major-version release.

    A policy of your own is passed in: the authorizers each tool call passes
    (authorizers=), the InputScreen (input_screen=), the capability bag, the
    egress allowlist (allowed_egress=) and the compute bounds (compute_bounds=,
    bounded_tools=); a person is reached through an InputChannel
    (input_channel=).
    """

    def __init__(
        self,
        workspace: AbstractWorkspace,
        *,
        input_screen: Optional[InputScreen] = None,
        allowed_egress: Optional[Sequence[Tuple[str, int]]] = None,
        capability_bag: Optional[CapabilityBag] = None,
        external_call_ceiling: int = 0,
        events: Optional[AgentEventBus] = None,
        compute_bounds: Optional[ComputeBounds] = None,
        bounded_tools: Optional[Mapping[str, ComputeBounds]] = None,
        authorizers: Sequence[Authorizer] = (),
        input_channel: Optional[InputChannel] = None,
    ) -> None:
        """
        Args:
            workspace: Where every bounded and isolated run goes. Anything but an
                AbstractWorkspace is refused with ConfigurationError.
            input_screen: The InputScreen that judges each tool call's input
                as its JSON text, each user turn and each tool result's text.
                None screens tool input with default_input_screen and leaves
                user turns and tool results unscreened. Anything but a
                callable or None is refused with ConfigurationError. A screen
                must return an awaitable; a plain value, such as a sync
                function's Verdict, is refused at its first use, so at tool
                input every call is refused and logged, and at a user turn or
                a tool result the run ends with ConfigurationError.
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
                run of this manager, each dispatch it decides and each direct
                arun_bounded alike. None means the settings apply as they
                stand.
            bounded_tools: The programmatic form of limits.compute.tools:
                per-tool bounds keyed by tool name. A name here runs the tool
                bounded, unless it declares exec_isolation and no isolation,
                when the bounds hold each run it starts through its
                workspace; the bounds are clamped to the ceiling. None means
                the settings map alone applies.
            authorizers: The authorizers every dispatch under this manager
                meets first, in order, before those of the run; a list or a
                tuple of Authorizer, each with a non-empty str name, or
                ConfigurationError is raised.
            input_channel: The InputChannel an authorizer's Ask reaches a
                person through, or None. With none, an Ask nobody denied
                pauses a top-level call and denies a delegated one. Anything
                else is refused with ConfigurationError.
        """
        if not exact_isinstance(workspace, AbstractWorkspace):
            raise ConfigurationError(
                f"{type_name(self)} takes an AbstractWorkspace; got "
                f"{type_name(workspace)}. Pass one, as "
                "SecurityManager(LocalWorkspace())."
            )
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
        if input_screen is not None and not callable(input_screen):
            raise ConfigurationError(
                "input_screen must be an InputScreen, an async callable taking "
                f"the text, or None; got a {type_name(input_screen)}."
            )
        self._input_screen = input_screen
        self._authorizers = checked_authorizers(authorizers, type_name(self))
        if input_channel is not None and not exact_isinstance(
            input_channel, InputChannel
        ):
            raise ConfigurationError(
                f"{type_name(self)} takes an InputChannel or None as input_channel, "
                f"not a {type_name(input_channel)}."
            )
        self._input_channel = input_channel
        self._compute_bounds = compute_bounds
        self._bounded_tools = dict(bounded_tools) if bounded_tools is not None else None
        self._allowed_egress = _normalize_allowed_egress(allowed_egress)
        self._capability_bag = capability_bag
        self._external_run = _ExternalRunBudget(
            ceiling=exact_int(
                external_call_ceiling, "SecurityManager external_call_ceiling"
            )
        )
        # Clones from with_capability_bag share _external_run but must not
        # reset it when a worker agent begins its own arun().
        self._owns_external_run = True
        self._events = events
        # A workspace holds no per-run state, so the shallow copy that
        # with_capability_bag makes shares it correctly. The manager stores
        # no bounds: the effective bounds are computed at each call.
        self._workspace = workspace
        logger.info("%s initialized.", type_name(self))

    @classmethod
    def from_settings(
        cls, settings: object, workspace: AbstractWorkspace
    ) -> "SecurityManager":
        """Construct a manager from AppSettings: the egress allowlist, the grants and the EXTERNAL ceiling.

        security.grants, when set, becomes the manager's capability bag
        (CapabilityBag.from_grants); null attaches none, so no grants are
        enforced. limits.budget.max_external_calls is read as an exact int.
        workspace is where its runs go, as the constructor says.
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
            workspace,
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
        checked = exact_int(ceiling, "SecurityManager external tool ceiling")
        with self._external_run.lock:
            self._external_run.ceiling = checked
            self._external_run.count = 0
            self._external_run.crossed = False

    def begin_run(self) -> None:
        """Reset per-run EXTERNAL counters at the start of a top-level agent run."""
        if not self._owns_external_run:
            return
        self._external_run.reset()

    def restore_external_tool_count(self, count: int) -> None:
        """Set the per-run EXTERNAL call count a resumed run saved at its pause.

        Only the manager that owns the run restores it, as only it resets it in
        begin_run: one derived with with_capability_bag does nothing.

        Raises:
            ConfigurationError: When count is not an exact non-negative int.
        """
        checked = exact_int(count, "The restored EXTERNAL tool call count")
        if not self._owns_external_run:
            return
        with self._external_run.lock:
            self._external_run.count = checked
            self._external_run.crossed = False

    def get_external_tool_ceiling(self) -> int:
        """Return the per-run EXTERNAL tool-call ceiling; 0 means unlimited."""
        return self._external_run.ceiling

    def bind_event_bus(self, events: Optional[AgentEventBus]) -> None:
        """Attach the bus this manager emits on, replacing any bus bound before; None detaches it.

        It carries BudgetExceededEvent when the EXTERNAL call ceiling is crossed
        and one BoundedRunEvent for each bounded or isolated run, including the
        runs of the code tools' drivers. from_settings binds no bus. A manager
        without a bus emits nothing of its own; the runs of a dispatch then go to
        the bus its executor passes to workspace_for and arun_tool_bounded, on
        every route. A copy from with_capability_bag
        starts with the bus this manager holds when the copy is made; a later
        bind on either one does not reach the other. A SimpleAgent whose
        executor holds this manager binds it to the agent's own bus when the
        agent is built, so the runs of that agent's tools are seen by
        subscribing on the agent's events; a manager shared by two agents emits
        on the bus of the agent built last. build_worker_manager binds the
        team's bus before it derives the workers' managers, so every derived
        manager publishes where the team's subscribers listen.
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

    @property
    def input_screen(self) -> Optional[InputScreen]:
        """The InputScreen this manager was given, or None.

        None means tool input is screened with default_input_screen and user
        turns and tool results are not screened. A manager derived with
        with_capability_bag holds the same screen.
        """
        return self._input_screen

    @property
    def authorizers(self) -> Tuple[Authorizer, ...]:
        """The authorizers every dispatch under this manager meets first, in order.

        A manager derived with with_capability_bag holds the same ones, so a
        worker under a derived manager meets them too.
        """
        return self._authorizers

    @property
    def input_channel(self) -> Optional[InputChannel]:
        """The InputChannel an Ask reaches a person through, or None.

        A manager derived with with_capability_bag holds the same channel, so
        a worker under a derived manager asks the same person.
        """
        return self._input_channel

    def get_capability_bag(self) -> Optional[CapabilityBag]:
        """Return the attached capability bag, or None when grants are not enforced."""
        return self._capability_bag

    def set_capability_bag(self, bag: Optional[CapabilityBag]) -> None:
        """Attach or clear the capability bag for this manager."""
        self._capability_bag = bag

    def with_capability_bag(self, bag: Optional[CapabilityBag]) -> "SecurityManager":
        """Copy this manager (preserving subclass) carrying bag.

        The EXTERNAL run budget object is shared by reference so worker clones
        cannot multiply the parent ceiling. The copy keeps this manager's
        workspace, its input screen, its authorizers and its input channel.
        """
        derived = copy.copy(self)
        derived._owns_external_run = False
        derived.set_capability_bag(bag)
        return derived

    def check_egress(self, host: str, port: int) -> None:
        """Raise on a target not granted by the bag or egress allowlist.

        This is not a network sandbox: it checks the (host, port) it is given.
        The executor calls it for each entry in a tool's static network_egress
        declaration before dispatch, and a tool that learns a host while
        running calls it as context.security.check_egress(host, port) before
        it connects. A manager with neither a bag nor an allowlist permits all
        targets.

        Capability bag denials raise CapabilityDeniedError (grant_kind=host).
        Allowlist denials raise EgressPolicyDeniedError. Callers that only
        catch EgressPolicyDeniedError should also catch CapabilityDeniedError.
        The executor wraps denials with the dispatching tool's name and
        preserves the cause. A refused read of the bag raises its
        ConfigurationError, a security refusal that ends the agent run
        (ToolCallResult.security_refusal).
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
        An application asks this before it offers a feature that needs a
        level (running model-written code needs IsolationLevel.ISOLATED)
        instead of learning it from a refusal. It is the host's standing
        answer; the available set a SandboxUnavailableError carries is what
        that one refusal found, and can be narrower: an isolated child that
        could not confine itself leaves out ISOLATED, a child that could not
        mark its inherited descriptors close-on-exec reaches no level, a run
        with a task bound and no user systemd session to hold it reaches no
        level, and a tool with no manager to run it reaches none. Levels are
        unordered, so the answer is a set and not a single highest level. On
        a LocalWorkspace: BOUNDED on a verified platform, ISOLATED beside it
        where the kernel probe finds the confinement the isolated level needs,
        and the empty set elsewhere.
        """
        return ManagedWorkspace(self._workspace, None).isolation.levels

    def compute_bounds_for(
        self, tool: "AbstractTool", *, tool_name: Optional[str] = None
    ) -> Optional[BoundedDispatch]:
        """Return how a dispatch of tool runs, or None for in-process.

        Asked before every dispatch. The shared policy (ComputeBounds.for_tool)
        applied to the settings plus this manager's compute_bounds= ceiling and
        bounded_tools= map, both given at construction. A tool's isolation
        declaration is never answered away: a tool declaring
        IsolationLevel.ISOLATED is never answered None, and no declared level
        is answered with a level short of it. A tool that reaches the network is refused with
        ConfigurationError, since a child holds no egress allowlist. tool_name is
        the name the registry dispatches the tool under, which the executor passes
        and this policy keys on; None reads the tool's own name. A tool that does
        not hold what registration asks of it is refused with ConfigurationError
        naming the member (validate_tool_declarations).
        """
        validate_tool_declarations(tool)
        return dispatch_bounds(
            tool,
            tool_name=tool_name,
            ceiling=self._compute_bounds,
            named=self._bounded_tools,
        )

    @property
    def workspace(self) -> AbstractWorkspace:
        """The workspace this manager was given, where its bounded and isolated runs go."""
        return self._workspace

    def workspace_for(
        self,
        tool: "AbstractTool",
        *,
        tool_name: Optional[str] = None,
        events: Optional[AgentEventBus] = None,
    ) -> ManagedWorkspace:
        """Return the driver a call of tool holds, over this manager's workspace.

        The executor calls this once per dispatch. The driver carries this manager's
        bus, bag, compute_bounds= and bounded_tools=, so a call of a tool is held to
        what this manager's own runs are. tool_name is the name the registry
        dispatches the tool under, which the executor passes and the bounds key on;
        None reads the tool's own name. events is the bus a call publishes on when
        this manager holds none, and this manager's own is used when it holds one.

        Raises:
            ConfigurationError: Reading this manager's bag is refused.
        """
        return ManagedWorkspace(
            self._workspace,
            tool,
            events=events if self._events is None else self._events,
            capability_bag=_bag_of(self),
            compute_bounds=self._compute_bounds,
            bounded_tools=self._bounded_tools,
            tool_name=tool_name,
        )

    async def arun_bounded(
        self,
        entry_point: str,
        arguments: Mapping[str, JsonValue],
        *,
        bounds: Optional[ComputeBounds] = None,
        required: IsolationLevel = IsolationLevel.BOUNDED,
        tool_name: Optional[str] = None,
        events: Optional[AgentEventBus] = None,
    ) -> BoundedResult:
        """Run a registered entry point on this manager's workspace, off the event loop.

        The direct path for compute that is not a tool, and the primitive
        arun_tool_bounded is built on. A tool is run bounded by the executor,
        from its isolation declaration or, when it does not declare
        exec_isolation, its limits.compute.tools entry;
        fairlib's own code-running tools run the code they are given through
        the run_entry_point of their call's workspace, which workspace_for
        builds over this manager's. The await ends when the child has
        ended and returns what its entry point produced: a BoundedResult
        carrying the returned JSON value, or the exception the entry point
        raised inside the child. A refusal and a tripped bound raise instead
        of returning.

        The effective bounds are the per-call value clamped to limits.compute
        at call time and to this manager's compute_bounds= ceiling, as a
        dispatch's are. A request the manager cannot accept, because required
        is not an IsolationLevel, tool_name is not text or the bounds cannot be
        computed, raises ConfigurationError before a run exists and emits nothing.
        Every accepted run, whatever its outcome, emits one BoundedRunEvent on
        this loop to the bus this manager holds when the call starts (events= at
        construction, or bind_event_bus), or to the events given here when it
        holds none; with neither, nothing is emitted. A
        request accepted and then refused before any child starts - a capability
        bag grant that does not exist, a level or a task scope the workspace does
        not reach - raises its error with a REFUSED event.

        A cancelled await stops the child and returns once the whole process group
        is dead, as AbstractWorkspace.exec states, and the run's one event, a
        FAILED one, is emitted before the cancel reaches the caller. The wall
        clock starts when the child is spawned. A child running with wall 0 keeps
        its thread until it ends and blocks interpreter exit, as any unbounded
        thread does.

        A bounded child does not start another: a run requested where
        current_isolation() is not None (inside a bounded child) is refused with
        SandboxUnavailableError. The level is a context variable: the entry
        point's own thread and the asyncio.to_thread and copy_context().run
        calls fairlib makes carry it, but a plain thread, a
        ThreadPoolExecutor.submit or a loop.run_in_executor that the entry
        point's own code starts does not, so a run requested from one of those
        is not refused.

        Args:
            entry_point: A caller constant of the form package.module:function
                naming a function registered with bounded_entry_point in an
                installed package. It is never derived from model or tool
                input.
            arguments: The keyword arguments the entry point receives, as
                plain JSON data.
            bounds: A per-call opinion on the bounds, which the manager
                clamps to limits.compute and its compute_bounds= ceiling; a
                per-call value tightens and never widens, the all-zero value
                included. None means that ceiling applies as it stands.
            required: The isolation level the run must reach; the manager
                refuses rather than run at a weaker one.
            tool_name: The name of the tool this run is a dispatch of, set
                by arun_tool_bounded; it names the run on its BoundedRunEvent
                and in the run's texts, so a consumer can attribute the run
                without inferring it from event order. None for compute
                that is not a tool: the run is then named by its entry point.
            events: The bus the run publishes on when this manager holds
                none, as workspace_for takes it; this manager's own bus comes
                first.

        The dispatch boundary still wraps an error with the dispatching
        tool's name and preserves the cause, as check_egress
        says; tool_name does not change which error is raised.

        Raises:
            SandboxUnavailableError: This platform cannot enforce bounded runs,
                or required is a level the workspace does not reach. It never
                degrades to an in-process call.
            ResourceBoundExceededError: A bound stopped the run.
            SandboxWorkerError: The child could not be spawned, died, or
                replied with something missing, malformed or over its cap.
            ConfigurationError: The bounds cannot be enforced as written.

        Two things a tool run in the child reads come from fairlib's own
        bounded worker. The level current_isolation() reads in the child is
        bound only by that worker, once the child's confinement at that level
        took, so a subclass whose arun_bounded runs its own child without it
        leaves the level None there, and code that requires a level refuses. A
        tool request's arguments hold executables and path_grants
        fields when the tool declares them. For an isolated run this method
        grants those programs and paths, under the intersection with its
        capability bag, and removes both fields before the entry point runs,
        or refuses the run with ConfigurationError before any child starts.
        """
        try:
            driver = ManagedWorkspace(
                self._workspace,
                None,
                events=events if self._events is None else self._events,
                compute_bounds=self._compute_bounds,
                required=required,
                tool_name=tool_name,
            )
        except FairlibError as exc:
            _mark_before_any_child(exc)
            raise
        return await driver.run_entry_point(entry_point, arguments, limits=bounds)

    async def arun_tool_bounded(
        self,
        tool: "AbstractTool",
        tool_input: BaseModel,
        dispatch: BoundedDispatch,
        context: ToolCallContext,
        *,
        tool_name: Optional[str] = None,
        events: Optional[AgentEventBus] = None,
    ) -> ToolOutput:
        """Run one dispatch of tool in a child at the dispatch's level and return its output.

        Rebuild tool in the child from its class and bounded_construction(), with the
        validated input, context's ids and this manager's capability bag. Return the
        tool's output_schema ToolOutput. A result short of the required level is
        SandboxUnavailableError. What the tool raised, or an output the schema refuses,
        is ToolInvocationError; a reported denial is CapabilityDeniedError only if this
        bag denies it too. A dispatch that is not what compute_bounds_for answered, or
        what cannot cross to a child, is ConfigurationError before any child starts.
        tool_name is the name the registry dispatches tool under, which names the run;
        None reads the tool's own name. A tool that does not hold what registration
        asks of it is ConfigurationError naming the member. events is the bus the run
        publishes on when this manager holds none, as workspace_for takes it, so a
        run in a child is heard where a call's exec is; the executor passes its own.
        """
        try:
            validate_tool_declarations(tool)
            if type(dispatch) is not BoundedDispatch:
                raise ConfigurationError(
                    "arun_tool_bounded takes the BoundedDispatch compute_bounds_for "
                    f"answered, not a {type_name(dispatch)}."
                )
            name = tool_name_of(tool, tool_name)
            bag = _bag_of(self)
            request = bounded_tool_request(
                tool, tool_input, context, tool_name=name, capability_bag=bag
            )
        except FairlibError as exc:
            _mark_before_any_child(exc)
            raise
        result = await self.arun_bounded(
            BOUNDED_TOOL_ENTRY_POINT,
            request,
            bounds=dispatch.bounds,
            required=dispatch.required,
            tool_name=name,
            events=events,
        )
        result = require_reached_level(self, result, dispatch.required)
        return bounded_tool_output(tool, result, tool_name=name, capability_bag=bag)

    def check_tool_capability(
        self, tool_name: str, required_capability: Optional[str] = None
    ) -> None:
        """Raise CapabilityDeniedError when the bag grants neither the tool's name nor its tag.

        With no bag (get_capability_bag returns None) every tool is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the tool.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_tool(tool_name, required_capability):
            return
        raise CapabilityDeniedError(
            f"Tool '{tool_name}' is not granted by the capability bag.",
            grant_kind=GrantKind.TOOL,
            resource=tool_name,
        )

    def check_path_capability(self, path: str) -> None:
        """Raise CapabilityDeniedError when the path is not under a granted, normalized prefix.

        With no bag every path is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the path.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_path(path):
            return
        raise CapabilityDeniedError(
            f"Path '{path}' is not granted by the capability bag.",
            grant_kind=GrantKind.PATH,
            resource=path,
        )

    def check_host_capability(self, host: str, port: int) -> None:
        """Raise CapabilityDeniedError when neither host nor host:port is granted.

        With no bag every host is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the host.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_host(host, port):
            return
        raise CapabilityDeniedError(
            f"Host '{host}:{port}' is not granted by the capability bag.",
            grant_kind=GrantKind.HOST,
            resource=f"{host}:{port}",
        )

    def check_model_capability(self, model: str) -> None:
        """Raise CapabilityDeniedError when the model identifier is not granted.

        With no bag every model is permitted.

        Raises:
            CapabilityDeniedError: When the bag does not grant the model.
            ConfigurationError: When this manager's bag answer is refused:
                its get_capability_bag raises, or answers something other
                than a CapabilityBag or None.
        """
        bag = _bag_of(self)
        if bag is None or bag.allows_model(model):
            return
        raise CapabilityDeniedError(
            f"Model '{model}' is not granted by the capability bag.",
            grant_kind=GrantKind.MODEL,
            resource=model,
        )


__all__ = [
    "DEFAULT_PROMPT_INJECTION_PATTERNS",
    "SecurityManager",
    "checked_security_manager",
    "default_input_screen",
]
