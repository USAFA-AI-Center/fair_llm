# <NOT_REVIEWED>
# fairlib/modules/agent/worker_tool.py
"""
Workers as tools: the adapter that makes a worker agent a typed tool.

WorkerAgentTool wraps any AbstractAgent as an AbstractTool, so delegating a
subtask to a worker is an ordinary typed tool call. Register worker tools
with a manager built by fairlib.modules.agent.worker_manager.
build_worker_manager and a turn delegating to several independent workers
is an ordinary ToolCallBatch, with the batch loop's scheduling,
observations, events, and guards applying to delegation unchanged.

The adapter handles three hazards of agents as tools. A worker agent is not
reentrant (its session log is shared state), so delegations to one worker
serialize on a lock shared by every adapter wrapping it, and one from another
event loop while the worker runs is refused. A delegation chain
that reaches the same worker tool again (a manager wired as its own worker,
directly or through another manager) would recurse without bound, so the
adapter tracks the active chain in a context variable and fails a cycle
with a typed error. Isolation runs the worker on a fresh session log for
each delegation and returns only a provenance-tagged WorkerSummaryResult, so
the worker's internal transcript cannot pollute the parent's context.
"""

import asyncio
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import (
    Callable,
    FrozenSet,
    Generator,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)
from weakref import WeakKeyDictionary

from pydantic import BaseModel, Field

from fairlib.core.capability_bag import CapabilityBag, attenuate
from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import (
    CapabilityAttenuationError,
    ConfigurationError,
    InputRequired,
    ToolInvocationError,
)
from fairlib.core.event_bus import run_bus_scope
from fairlib.core.events import (
    AgentRunStartEvent,
    FairlibEvent,
    SubscriptionHandle,
    ToolCallPostEvent,
)
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.limits import (
    bounded,
    checked,
    exact_isinstance,
    exact_str,
    exception_text,
    limit,
    object_text,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.loop_lock import LoopLock
from fairlib.core.message import Message
from fairlib.core.security_context import (
    current_security_manager,
    reset_security_manager,
    set_security_manager,
)
from fairlib.core.security_manager import SecurityManager
from fairlib.core.session_log import SessionLog
from fairlib.core.tool_executor import ToolExecutor, checked_tool_executor
from fairlib.core.types import (
    FailedCall,
    SideEffect,
    ToolCallContext,
    ToolOutput,
    WorkerSummaryResult,
)

logger = get_logger(__name__)

# WorkerAgentTool ids on the running task's delegation chain. A context
# variable, so the chain follows nested managers into their dispatch tasks
# while sibling delegations in one batch do not see each other.
_DELEGATION_CHAIN: ContextVar[FrozenSet[int]] = ContextVar(
    "worker_delegation_chain", default=frozenset()
)

# The delegation the running task is in, a fresh object per delegation. The bus
# calls a subscriber in the context of the code that emits, and a task copies
# the context it starts in, so only the worker's run, and the runs it starts,
# publish while this holds a delegation's object.
_DELEGATION: ContextVar[Optional[object]] = ContextVar(
    "worker_delegation", default=None
)


def _failed_calls(heard: Sequence[FairlibEvent]) -> Tuple[FailedCall, ...]:
    """The failed calls of the first run heard starting, if it made calls and none succeeded.

    A paused call is not a failed one, and with no run heard starting there are none.
    """
    run_id = next((e.run_id for e in heard if isinstance(e, AgentRunStartEvent)), None)
    posts = [
        e
        for e in heard
        if isinstance(e, ToolCallPostEvent) and e.run_id == run_id and not e.paused
    ]
    if any(post.succeeded for post in posts):
        return ()
    return tuple(
        FailedCall(post.tool_name, post.error.kind, post.error.retryable)
        if post.error is not None
        else FailedCall(post.tool_name, ToolInvocationError.Kind.UNKNOWN, False)
        for post in posts
    )


# One delegation hold per WORKER AGENT, shared by every adapter that wraps it, so
# wrapping one agent under two tool names cannot run it concurrently. A weak key
# lets the worker go, and the thread lock keeps the map whole for teams run on
# loops in several threads.
_WORKER_HOLDS: "WeakKeyDictionary[AbstractAgent, _WorkerHold]" = WeakKeyDictionary()
_WORKER_HOLDS_GUARD = threading.Lock()


class _WorkerHold:
    """The delegations of one worker agent: their lock, and the loop they run on.

    A worker can outlive an event loop, as two asyncio.run calls over one team
    do, so the lock is a LoopLock, and its entries on two loops do not meet.
    The loop and the count of entries on it, waiting ones included, keep the
    worker on one loop at a time: an entry from another loop while one is
    live is refused. The loop is dropped when its count reaches zero, and the
    count of a loop that closed with entries left is spent.
    """

    def __init__(self) -> None:
        self.lock = LoopLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._entries = 0

    def claim(self, tool_name: str) -> asyncio.AbstractEventLoop:
        """Count one entry on the running loop and return it, or refuse one from another live loop.

        Raises:
            ToolInvocationError: When the worker holds entries on another
                event loop that is not closed.
        """
        loop = asyncio.get_running_loop()
        with _WORKER_HOLDS_GUARD:
            held = self._loop
            if held is None or held.is_closed():
                self._loop, self._entries = loop, 0
            elif held is not loop:
                raise ToolInvocationError(
                    f"Worker tool '{tool_name}' delegates to a worker agent "
                    "that is running a delegation on another event loop; a "
                    "worker agent runs on one loop at a time, so each "
                    "thread's team holds workers of its own.",
                    tool_name=tool_name,
                )
            self._entries += 1
        return loop

    def release(self, loop: asyncio.AbstractEventLoop) -> None:
        """Uncount one entry that claim counted on loop."""
        with _WORKER_HOLDS_GUARD:
            if self._loop is loop:
                self._entries -= 1
                if not self._entries:
                    self._loop = None


class _NoBagRestore:
    """Sentinel: parent_bag was unset, so acall must not restore security_manager."""


_NO_BAG_RESTORE = _NoBagRestore()


_HOST_WORKSPACE: Optional[AbstractWorkspace] = None
_HOST_WORKSPACE_LOCK = threading.Lock()


def _host_workspace() -> AbstractWorkspace:
    """The one workspace over this host that a team with no manager anywhere runs on.

    Nobody chose it, so a manager of a team around such a team replaces a manager
    holding it. An adopter's own LocalWorkspace is another instance and stays theirs.
    It is built at the first call, and the lock holds threads at that call to one
    instance, since a team holding another would not be recognized.
    """
    global _HOST_WORKSPACE
    with _HOST_WORKSPACE_LOCK:
        if _HOST_WORKSPACE is None:
            from fairlib.modules.security.local_workspace import LocalWorkspace

            _HOST_WORKSPACE = LocalWorkspace()
        return _HOST_WORKSPACE


_BagRestoreToken = Union[SecurityManager, _NoBagRestore, None]


def _worker_hold(worker: AbstractAgent) -> _WorkerHold:
    """The delegation hold for a worker agent, made on first use."""
    with _WORKER_HOLDS_GUARD:
        hold = _WORKER_HOLDS.get(worker)
        if hold is None:
            hold = _WORKER_HOLDS[worker] = _WorkerHold()
        return hold


def _agent_id(agent: AbstractAgent, fallback: str) -> str:
    """Stable string id for provenance: the declared agent_id, else fallback.

    Raises:
        ConfigurationError: When the declared agent_id is neither None nor a str.
    """
    declared = agent.agent_id
    if declared is None:
        return fallback
    if not exact_isinstance(declared, str):
        raise ConfigurationError(
            f"{type_name(agent)}.agent_id must be a str, or None to let the "
            f"tool name stand in; got {type_name(declared)}."
        )
    return exact_str(declared) or fallback


class WorkerSubtaskInput(BaseModel):
    """The default input schema for a worker delegation.

    One required field: the subtask the manager delegates; the manager's
    model writes {"subtask": "..."}. Authors who need extra context fields
    subclass this model, keep subtask a str, and pass WorkerAgentTool a
    compose_task that folds the extras into the task text.
    """

    subtask: str = Field(
        description="The complete, self-contained subtask for this worker."
    )


class WorkerAgentTool(AbstractTool):
    """Adapts any AbstractAgent into a typed tool a manager can call.

    The adapter is the whole workers-as-tools trick: once a worker is a
    tool, the SimpleAgent batch loop is the fan-out engine and no second
    dispatch implementation exists to drift. The tool's output is a
    provenance-tagged WorkerSummaryResult, not the worker's transcript.

    Each worker declares its own SideEffect. The default is EXTERNAL, the
    conservative classification for an agent that reaches outward (its own
    LLM calls, possibly its own tools): an EXTERNAL delegation runs as a
    sequential barrier. Declaring a worker READ_ONLY is the author's
    assertion that the worker neither mutates shared state nor needs
    barrier ordering, and is what lets several delegations in one turn run
    concurrently. Concurrency is across workers, not within one: a worker
    agent instance is not reentrant (one session log, one loop), so delegations
    to the same worker serialize on a per-worker lock - shared by every
    adapter wrapping that agent - even when the turn's other delegations
    overlap. A worker runs on one event loop at a time: a delegation from
    another loop while the worker holds one is refused.

    Isolation: each acall reads the worker's declared session_log and, when
    it holds a SessionLog, sets a fresh SessionLog() on the worker for the
    delegation, before the subtask is composed, and gives the worker its own
    log back when the delegation ends, however it ends; a worker whose
    session_log is None runs with none, and one holding anything else is
    refused with ConfigurationError before it runs. The delegation's records
    reach the worker's event bus and no store: a log the worker holds, a
    store-bound one included, hears nothing from a delegation, so a manager
    that wants a worker's delegations kept subscribes on the worker's bus. A
    delegation's model calls publish on the worker's declared events, and
    nowhere when it declares none, never on the manager's bus. The result's
    failed_calls are the failed ToolCallPostEvents (paused ones excepted) of
    the run the first AgentRunStartEvent published from inside the delegation
    names, when that run made calls and none succeeded; its rendering then
    says why. acall
    also applies capability attenuation when a parent bag is set, and
    optionally posts the summary on an AbstractCommunicator, registering the
    delegator and the worker on it at the start of the delegation. The
    worker's id there is its declared agent_id, else the tool name, and the
    summary's sender_id carries the same id, so a reader can reply to it.

    acall deliberately does not catch worker failures: the executor
    boundary converts any raise, typed or not, into a failed
    ToolCallResult, so a failing worker becomes a failure observation for
    the manager and never aborts sibling delegations. A security refusal
    is the exception (ToolCallResult.security_refusal): any refusal the
    worker's run ends with that fairlib marked as one (a nested worker's
    CapabilityAttenuationError, a refused bag read, a refused dispatch of a
    tool whose declarations can never work on its workspace, an authorizer's
    run-ending Deny or raise), and the refusal of the delegation's own
    binding when its child bag grants outside the bag of the run delegating
    to it, cross acall unchanged, settle the call and end the manager's run
    instead of reaching its model. The raises acall adds are a delegation
    cycle, a delegation while the worker runs on another event loop, a
    worker whose arun violates the str return contract, a
    worker_bag with no parent_bag, a parent_bag with no worker_bag over a
    worker a tool source feeds, and the delegation-bag refusals: a
    worker_bag that widens parent_bag, and a child bag outside the
    delegating run's bag.
    """

    output_schema = WorkerSummaryResult
    # Sub-agent delegation is in-process; the worker's own executor handles
    # its LLM egress when the worker runs tools.
    reaches_network = False

    def __init__(
        self,
        worker: AbstractAgent,
        *,
        name: str,
        description: str,
        side_effect: SideEffect = SideEffect.EXTERNAL,
        input_schema: Type[BaseModel] = WorkerSubtaskInput,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
        parent_bag: Optional[CapabilityBag] = None,
        worker_bag: Optional[CapabilityBag] = None,
        compose_task: Optional[Callable[[BaseModel], str]] = None,
    ) -> None:
        """Wrap a worker agent as a tool.

        build_worker_manager wires the communicator the condensed summary is
        posted on and the delegator's id it is posted to; an unwired tool
        posts no summary.

        Args:
            worker: The agent to delegate to. Any AbstractAgent works; a
                SimpleAgent is the usual worker, and a manager
                built by build_worker_manager works too (recursion is
                composition; wire it with isolation). Its tool_executor and
                llm are None or a ToolExecutor and a ChatModel, and its
                agent_id None or a str; anything else is refused with
                ConfigurationError here and where the tool reads it.
            name: The tool name the manager's planner dispatches on. Must
                be unique within the manager's registry.
            description: What this worker is for, presented to the manager
                model in the rendered tool catalog.
            side_effect: The delegation's dispatch classification. Defaults
                to the conservative EXTERNAL (sequential barrier); declare
                READ_ONLY to allow concurrent fan-out.
            input_schema: The Pydantic input model. Defaults to
                WorkerSubtaskInput. A replacement must keep subtask as a
                str field; construction rejects anything else. Extra fields
                reach the worker only through compose_task.
            network_egress: Optional static egress declaration override.
                Delegation is in-process by default (reaches_network=False);
                pass this only when the wrapped worker's network targets must
                be declared at the manager boundary.
            parent_bag: Parent capability bag. When set, each spawn
                attenuates worker_bag (or the worker registry names) under
                this bag and installs the child bag on the worker executor.
            worker_bag: Requested child grants. Must be a subset of
                parent_bag when both are set; defaults to intersecting the
                parent with the worker's registered tool names. A worker fed
                by a tool source has no default and must name its grants here.
            compose_task: Called with each validated input to give the task
                text the worker runs, a str; None forwards subtask. Anything
                but a callable or None is refused with ConfigurationError.
        """
        checked(worker, AbstractAgent, "WorkerAgentTool")
        if compose_task is not None and not callable(compose_task):
            raise ConfigurationError(
                f"WorkerAgentTool compose_task must be callable or None; got "
                f"{type_name(compose_task)}."
            )
        self._composer = compose_task
        checked(side_effect, SideEffect, "WorkerAgentTool.side_effect")
        self._validate_input_schema(input_schema)
        self.worker = worker
        # Refused here, at wiring, as well as at each read: the members are
        # plain attributes an adopter may set again.
        self._worker_executor()
        self._worker_model()
        _agent_id(worker, name)
        self.name = name
        self.description = description
        self.side_effect = side_effect
        self.input_schema = input_schema
        self.parent_bag = parent_bag
        self.worker_bag = worker_bag
        self.communicator: Optional[AbstractCommunicator] = None
        self.parent_agent_id = "manager"
        # Set by build_worker_manager when it stamps the two attributes above,
        # so a later build can refuse to rewire the tool for another team.
        self._wired_by_build = False
        if network_egress is not None:
            self.network_egress = network_egress
            self.reaches_network = True

    def _validate_input_schema(self, input_schema: Type[BaseModel]) -> None:
        """Reject a schema that breaks the delegation contract, at wrap time.

        acall forwards subtask as the worker's task text, so the schema must
        define subtask as a str. Checking that here keeps the failure at
        construction rather than on every call.
        """
        if not (isinstance(input_schema, type) and issubclass(input_schema, BaseModel)):
            raise ConfigurationError(
                f"WorkerAgentTool input_schema must be a pydantic BaseModel "
                f"subclass; got {input_schema!r}."
            )
        field = input_schema.model_fields.get("subtask")
        if field is None:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"define a 'subtask' field; it is what the delegation "
                f"forwards to the worker."
            )
        if field.annotation is not str:
            raise ConfigurationError(
                f"WorkerAgentTool input_schema {input_schema.__name__} must "
                f"annotate 'subtask' as str; got {field.annotation!r}."
            )
        extra_fields = [f for f in input_schema.model_fields if f != "subtask"]
        if extra_fields and self._composer is None:
            # The rendered tool catalog advertises every schema field to
            # the manager model; without a compose_task the model fills
            # fields the delegation then silently drops.
            logger.warning(
                "Worker tool input schema %s declares extra field(s) %s but "
                "no compose_task is passed: the model will be shown and may "
                "fill those fields, and the delegation will discard them. "
                "Pass compose_task= to fold them into the task.",
                input_schema.__name__,
                ", ".join(extra_fields),
            )

    def _worker_executor(self) -> Optional[ToolExecutor]:
        """The worker's declared tool_executor, or None for a worker with none.

        Raises:
            ConfigurationError: When it holds anything but a ToolExecutor.
        """
        executor = self.worker.tool_executor
        if executor is None:
            return None
        return checked_tool_executor(
            executor, f"{type_name(self.worker)}.tool_executor"
        )

    def _worker_model(self) -> Optional[ChatModel]:
        """The worker's declared llm, or None for a worker with none.

        Raises:
            ConfigurationError: When it holds anything but a ChatModel.
        """
        llm = self.worker.llm
        if llm is None:
            return None
        return checked_chat_model(llm, f"{type_name(self.worker)}.llm")

    def _worker_model_id(self) -> Optional[str]:
        """Resolve the worker LLM model id for default spawn grants."""
        llm = self._worker_model()
        if llm is None:
            return None
        try:
            name = llm.describe_config().model_name
        except Exception as exc:
            logger.warning(
                "Worker tool '%s': describe_config failed while resolving "
                "model id for spawn grants: %s",
                self.name,
                exception_text(exc),
            )
            return None
        if isinstance(name, str) and name:
            return name
        return None

    def _requested_bag_under(
        self, parent_bag: Optional[CapabilityBag]
    ) -> Optional[CapabilityBag]:
        """Child grants a spawn requests when parent_bag is the tool's parent bag.

        Raises:
            ConfigurationError: Under a parent bag with no worker_bag, when a tool
                source feeds the worker's registry. The default is computed from
                the worker's tools before its run, and a source's tools are read
                only inside one.
        """
        if self.worker_bag is not None:
            return self.worker_bag
        if parent_bag is None:
            return None
        # Default request: parent tools intersect the worker's registered
        # tools, each granted by name and by its required_capability tag
        # (CapabilityBag.for_tools), plus the worker's own LLM model id.
        # Paths and hosts stay empty (least privilege) unless worker_bag is set.
        executor = self._worker_executor()
        registry = executor.tool_registry if executor is not None else None
        if registry is not None and registry.sources:
            raise ConfigurationError(
                f"Worker tool '{self.name}' runs under a parent bag with no "
                "worker_bag, and a tool source feeds its worker's registry. The "
                "default child bag cannot be computed from tools nobody has read: "
                "a source's tools are read only inside the worker's run. Pass "
                "worker_bag= naming the grants the worker needs."
            )
        tools: Iterable[AbstractTool] = (
            registry.get_all_tools().values() if registry is not None else ()
        )
        model_id = self._worker_model_id()
        requested = CapabilityBag.for_tools(
            tools, models=[model_id] if model_id else None
        )
        return CapabilityBag(
            tools=requested.tools & parent_bag.tools,
            path_prefixes=frozenset(),
            hosts=frozenset(),
            models=requested.models,
        )

    def effective_child_bag(self) -> Optional[CapabilityBag]:
        """The bag this tool would install on spawn (after attenuation).

        Used when wiring nested WorkerAgentTools so grandchildren attenuate
        under this tool's actual ceiling, not the raw parent grants.
        """
        return self._child_bag_under(self.parent_bag)

    def _child_bag_under(
        self, parent_bag: Optional[CapabilityBag]
    ) -> Optional[CapabilityBag]:
        """The bag a spawn installs when parent_bag is the tool's parent bag.

        Pure: reads the tool and its worker, changes neither. Raises
        CapabilityAttenuationError when the request widens parent_bag.
        """
        if parent_bag is None:
            return self.worker_bag
        return self._attenuated_under(parent_bag)

    def _attenuated_under(self, parent_bag: CapabilityBag) -> CapabilityBag:
        """The requested grants attenuated under parent_bag, refusing a widening."""
        requested = self._requested_bag_under(parent_bag)
        if requested is None:
            requested = CapabilityBag()
        return attenuate(parent_bag, requested)

    def _derive_child_manager(
        self, child: CapabilityBag
    ) -> Tuple[_BagRestoreToken, SecurityManager]:
        """Build the child manager and optionally install it on the executor.

        Always returns a child_manager for ambient scoping so bare AbstractAgent
        workers (no tool_executor) still run under the attenuated bag.
        When an executor exists, its prior manager is returned for restore.
        """
        executor = self._worker_executor()
        if executor is None:
            ambient = current_security_manager()
            if ambient is not None:
                return _NO_BAG_RESTORE, ambient.with_capability_bag(child)
            return _NO_BAG_RESTORE, SecurityManager(
                _host_workspace(), capability_bag=child
            )
        previous: Optional[SecurityManager] = executor.security_manager
        if previous is None:
            ambient = current_security_manager()
            if ambient is not None:
                child_manager = ambient.with_capability_bag(child)
            else:
                # No manager to copy a bus from: the fresh one publishes on
                # the worker's executor bus, the bus the worker agent binds
                # on a manager its executor holds when it is built.
                child_manager = SecurityManager(
                    _host_workspace(),
                    capability_bag=child,
                    events=executor.event_bus,
                )
            executor.security_manager = child_manager
            return previous, child_manager
        child_manager = previous.with_capability_bag(child)
        executor.security_manager = child_manager
        return previous, child_manager

    def _install_child_bag(
        self,
    ) -> Tuple[_BagRestoreToken, Optional[SecurityManager]]:
        """Attenuate and derive a worker-local security manager with the child bag.

        Returns (previous_for_executor_restore, child_manager). child_manager
        is None when parent_bag is unset. Replaces the whole manager on the
        executor when present rather than mutating a shared parent bag, so
        concurrent fan-out cannot race on grants. Ambient scope in acall
        binds the child for every worker shape, including bare AbstractAgent,
        and that binding holds the child bag inside the bag of the run
        delegating to it (_child_scope).

        Raises:
            CapabilityAttenuationError: When the requested grants widen
                parent_bag.
            ConfigurationError: When the tool carries a worker_bag and no
                parent_bag.
        """
        parent = self.parent_bag
        if parent is None:
            if self.worker_bag is not None:
                raise ConfigurationError(
                    f"Worker tool '{self.name}' carries a worker_bag but no "
                    "parent_bag to attenuate it under, so its worker would run "
                    "with no bag at all. Build the team with build_worker_manager "
                    "and a capability_bag, or set parent_bag on the tool."
                )
            return _NO_BAG_RESTORE, None
        child = self._attenuated_under(parent)
        return self._derive_child_manager(child)

    @contextmanager
    def _child_scope(
        self, child_manager: Optional[SecurityManager]
    ) -> Generator[None, None, None]:
        """Bind child_manager around the delegation, naming this tool when the seam refuses it.

        The binding is the seam's (set_security_manager), which holds the
        child bag inside the bag of the run delegating to it, so a tool
        wired or changed after build_worker_manager with a wider parent_bag
        never runs its worker wider than its delegator. Nothing is bound
        when child_manager is None.

        Raises:
            CapabilityAttenuationError: When the child bag grants outside
                the delegating run's bag, naming the tool and carrying the
                seam's refusal, with its excess, as the cause.
            ConfigurationError: When a bag read the binding makes is
                refused, unchanged.
        """
        if child_manager is None:
            yield
            return
        try:
            token = set_security_manager(child_manager)
        except CapabilityAttenuationError as exc:
            if type(exc) is not CapabilityAttenuationError:
                raise
            raise CapabilityAttenuationError(
                f"Worker tool '{self.name}' would run its worker under a bag "
                "wider than the bag of the run delegating to it. "
                f"{exception_text(exc)} A worker tool's parent_bag lies inside "
                "the bag its delegator runs under; build the team with "
                "build_worker_manager under that bag.",
                parent=exc.parent,
                requested=exc.requested,
            ) from exc
        try:
            yield
        finally:
            reset_security_manager(token)

    def _restore_bag(self, previous: _BagRestoreToken) -> None:
        """Restore the worker executor's prior security manager after a run."""
        if isinstance(previous, _NoBagRestore):
            return
        executor = self._worker_executor()
        if executor is None:
            return
        executor.security_manager = previous

    def _worker_log(self) -> Optional[SessionLog]:
        """The worker's declared session_log, or None for a worker that runs with none.

        Raises:
            ConfigurationError: When it holds anything but a SessionLog.
        """
        log = self.worker.session_log
        if log is None:
            return None
        return checked(
            log,
            SessionLog,
            f"{type_name(self.worker)}.session_log",
            " A worker holds its session's log there, or None to run with no session.",
        )

    @contextmanager
    def _fresh_worker_log(self) -> Generator[None, None, None]:
        """Run the worker on a fresh SessionLog, then give it its own back.

        Nothing is set for a worker whose session_log is None.

        Raises:
            ConfigurationError: When the worker's session_log holds anything
                but a SessionLog; nothing is set.
        """
        own = self._worker_log()
        if own is None:
            yield
            return
        self.worker.session_log = SessionLog()
        try:
            yield
        finally:
            self.worker.session_log = own

    async def _register_ids(self, worker_agent_id: str) -> None:
        """Make the delegator and this worker recipients on the communicator, if wired."""
        if self.communicator is None:
            return
        await self.communicator.aregister_agent(self.parent_agent_id)
        await self.communicator.aregister_agent(worker_agent_id)

    async def _post_summary(self, result: WorkerSummaryResult) -> None:
        """Deliver the condensed summary on the communicator, if wired."""
        if self.communicator is None:
            return
        message = Message.tool_result(
            None,
            result.summary,
            name=result.worker_name,
            metadata={
                "sender_id": result.worker_agent_id,
                "worker_name": result.worker_name,
                "delegation_id": result.delegation_id,
                "parent_agent_id": result.parent_agent_id,
                "ok": result.ok,
            },
        )
        await self.communicator.asend_message(self.parent_agent_id, message)

    async def _run_worker(
        self,
        tool_input: BaseModel,
        child_manager: Optional[SecurityManager],
        worker_agent_id: str,
    ) -> WorkerSummaryResult:
        """Run the held worker on the subtask under child_manager; condense its answer.

        Raises:
            ToolInvocationError: When the answer is not a non-empty str, or
                the worker lets an InputRequired out of arun.
        """
        # Ambient contextvar is the single source of truth for the delegation:
        # model/path/host guards read it even when the worker has no
        # tool_executor to install onto. It is bound before the subtask is
        # composed, so on a refused binding the worker never runs (no model
        # call, no tool, no subtask composed or logged, no log set); the
        # worker's own log is given back before the binding is undone, and
        # acall's finally restores the worker executor's manager.
        with self._child_scope(child_manager), self._fresh_worker_log():
            subtask = (
                getattr(tool_input, "subtask", None)
                if self._composer is None
                else self._composer(tool_input)
            )
            if not exact_isinstance(subtask, str):
                raise ToolInvocationError(
                    f"Worker tool '{self.name}' needs a str task; it got "
                    f"{type_name(subtask)}.",
                    tool_name=self.name,
                )
            # The full subtask travels on the audited event channel
            # (ToolCallPreEvent); the log line is a trace.
            logger.info(
                "Delegating to worker tool '%s': %s",
                self.name,
                subtask,
            )
            # The worker's run start and tool calls, kept only from inside this
            # delegation, give its outcome; another agent on the bus is not it.
            bus = self.worker.events
            mark = object()
            heard: List[FairlibEvent] = []

            def keep(event: FairlibEvent) -> None:
                if _DELEGATION.get() is mark:
                    heard.append(event)

            handles: List[SubscriptionHandle] = []
            token = _DELEGATION.set(mark)
            try:
                if bus is not None:
                    for kind in (AgentRunStartEvent, ToolCallPostEvent):
                        handles.append(bus.subscribe(kind, keep))
                with run_bus_scope(bus):
                    answer = await self.worker.arun(subtask)
            except InputRequired as asked:
                # Caught here, or the manager's executor would read it as
                # this tool's own pause: nobody can be asked through a
                # delegation, so it is a failed call of the worker tool.
                raise ToolInvocationError(
                    f"Worker '{self.name}' asked for a person's input, and "
                    f"nobody can be asked inside a delegation.",
                    tool_name=self.name,
                    retryable=False,
                ) from asked
            finally:
                _DELEGATION.reset(token)
                if bus is not None:
                    for handle in handles:
                        bus.unsubscribe(handle)
        if not exact_isinstance(answer, str):
            raise ToolInvocationError(
                f"Worker '{self.name}' returned "
                f"{type_name(answer)} from arun; a delegation is one "
                f"call, so a worker's arun returns a str final answer, "
                f"and a NeedsInput cannot cross it.",
                tool_name=self.name,
                raw_output=bounded(
                    object_text(answer, repr),
                    limit("limits", "agent", "max_worker_raw_output_chars"),
                ),
            )
        # A str subclass can lie in strip; its plain text is the answer.
        answer = exact_str(answer)
        if not answer.strip():
            raise ToolInvocationError(
                f"Worker '{self.name}' returned an empty final answer; "
                f"a delegation must yield a non-empty result for the "
                f"manager to observe.",
                tool_name=self.name,
                raw_output=bounded(
                    repr(answer),
                    limit("limits", "agent", "max_worker_raw_output_chars"),
                ),
            )
        delegation_id = uuid.uuid4().hex
        result = WorkerSummaryResult(
            summary=answer,
            worker_name=self.name,
            failed_calls=_failed_calls(heard),
            parent_agent_id=self.parent_agent_id,
            worker_agent_id=worker_agent_id,
            delegation_id=delegation_id,
        )
        # Summary post is observability only: never discard a completed
        # delegation or mark the failure retryable.
        try:
            await self._post_summary(result)
        except Exception:
            logger.exception(
                "Worker tool '%s': communicator summary post failed; "
                "returning completed delegation result anyway.",
                self.name,
            )
        return result

    async def acall(
        self, tool_input: BaseModel, context: ToolCallContext
    ) -> ToolOutput:
        """Run the wrapped worker on the delegated subtask.

        Runs the worker on a fresh session log, applies capability
        attenuation when a parent bag is set, and returns a condensed
        WorkerSummaryResult. The answer must be a non-empty str, since a
        delegation is one call: NeedsInput cannot cross it, and anything else
        or an empty/whitespace-only answer breaks the AbstractAgent contract.
        An InputRequired the worker lets out of arun is a failed call too,
        since nobody can be asked inside a delegation.
        Each raises ToolInvocationError so the delegation surfaces as a named
        failure rather than a blank observation the manager would reason
        against. A child bag outside the bag of the run delegating to it raises
        CapabilityAttenuationError before the worker runs, and a worker's
        own security refusal propagates unchanged; either ends the
        manager's run (ToolCallResult.security_refusal).

        context is not read. A delegation is a whole run of the worker: its
        executor opens a run of its own, so each tool of that worker holds that
        run's id and a context its own executor built.
        """
        chain = _DELEGATION_CHAIN.get()
        if id(self) in chain:
            raise ToolInvocationError(
                f"Delegation cycle: worker tool '{self.name}' was reached "
                f"again by its own delegation chain. A manager must not be "
                f"wired as its own worker, directly or through another "
                f"manager.",
                tool_name=self.name,
            )
        # Read before any side effect: an agent_id that fails to read ends the
        # call here, never after the worker has answered.
        worker_agent_id = _agent_id(self.worker, self.name)
        # Registration is observability like the summary post: never discard a
        # delegation or mark the failure retryable.
        try:
            await self._register_ids(worker_agent_id)
        except Exception:
            logger.exception(
                "Worker tool '%s': communicator registration failed; "
                "running the delegation anyway.",
                self.name,
            )
        # Delegations to one worker agent serialize on a hold keyed by the
        # agent, not the adapter, so two adapters over the same agent share it.
        # It is claimed before anything touches the worker, so a refusal from
        # another loop leaves the delegation running there alone.
        hold = _worker_hold(self.worker)
        loop = hold.claim(self.name)
        token = _DELEGATION_CHAIN.set(chain | {id(self)})
        try:
            async with hold.lock:
                previous_sm: _BagRestoreToken = _NO_BAG_RESTORE
                try:
                    previous_sm, child_manager = self._install_child_bag()
                    return await self._run_worker(
                        tool_input, child_manager, worker_agent_id
                    )
                finally:
                    # Only a delegation that held the worker cleans it up: one
                    # cancelled while it waits must not touch the run holding
                    # the worker. Its log was given back in _run_worker.
                    self._restore_bag(previous_sm)
        finally:
            try:
                _DELEGATION_CHAIN.reset(token)
            finally:
                hold.release(loop)
