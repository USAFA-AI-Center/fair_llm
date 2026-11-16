# <REVIEWED_APPROVED>
# fairlib/modules/agent/worker_manager.py
"""
The composition helper for parallel worker fan-out: build a manager as a
plain SimpleAgent over worker tools.

This module is a composition root, like the agent factory: it exists to
pick and wire the concrete pieces (ReActPlanner, ToolExecutor,
ToolRegistry) that make a fan-out manager, so it imports those concretes
by design. Everything the manager does at runtime is the
ordinary SimpleAgent batch loop; no dispatch code lives here. The adapter
that turns a worker agent into a tool lives in
fairlib.modules.agent.worker_tool.

build_worker_manager is a module function rather than a class: it is a
stateless construction transform with no state or polymorphism to earn a
class.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from fairlib.core.capability_bag import CapabilityBag, attenuate
from fairlib.core.chat_model import ChatModel, checked_chat_model
from fairlib.core.errors import CapabilityAttenuationError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.interfaces.compactor import Compactor
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.limits import checked, type_name
from fairlib.core.log import get_logger
from fairlib.core.prompts import PromptBuilder
from fairlib.core.security_context import bag_of
from fairlib.core.security_manager import SecurityManager, checked_security_manager
from fairlib.core.session_log import checked_planner
from fairlib.core.tool_executor import ToolExecutor, checked_tool_executor
from fairlib.core.tool_registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool, _host_workspace
from fairlib.modules.planning.react_planner import ReActPlanner

# Components the helper constructs itself; forwarding one via agent_kwargs
# would otherwise surface as a raw TypeError from an internal frame.
_HELPER_OWNED_KWARGS = ("llm", "tool_executor")

logger = get_logger(__name__)


def _idle_worker_bag(
    tool: WorkerAgentTool, security_manager: SecurityManager
) -> Optional[CapabilityBag]:
    """The bag a worker's executor carries outside a delegation.

    When a bag governs the worker - the manager carries one, or the tool
    attenuates under its own parent bag on every delegation - the worker is
    fail-closed between delegations: an empty bag, replaced by the
    attenuated child only for the duration of a delegation. Installing the
    manager's own bag instead would let a direct worker run skip the
    attenuation. When no bag governs the worker, no grants are enforced
    anywhere in the team, and an empty bag would deny the worker's own
    model call on every delegation, so the clone carries no bag either.
    """
    if bag_of(security_manager) is not None:
        return CapabilityBag()
    if tool.parent_bag is not None:
        return CapabilityBag()
    return None


def _propagate_security_manager(
    worker_tools: Sequence[AbstractTool],
    security_manager: Optional[SecurityManager],
    *,
    visited: Optional[set[int]] = None,
) -> None:
    """Forward egress policy to nested worker agents' executors (recursive).

    Each worker receives a cloned security manager so capability-bag
    attenuation on one worker cannot mutate the parent's bag mid fan-out.
    A worker whose executor already carries its own security manager keeps
    it: that is the adopter's policy for the worker, so the manager's is not
    forwarded. Under a parent bag, each delegation still runs under the
    attenuated child bag, installed on a copy of the worker's own manager. A
    manager over the enclosing workspace is left as it is, since it is usually the
    copy an earlier build forwarded. An inner team built with a bag and no manager
    holds only the bag as policy, so its workers take a copy of this manager
    carrying the bag each holds.
    """
    if security_manager is None:
        return
    if visited is None:
        visited = set()
    for tool in worker_tools:
        if not isinstance(tool, WorkerAgentTool):
            continue
        worker_id = id(tool.worker)
        if worker_id in visited:
            continue
        visited.add(worker_id)
        executor, nested = _executor_and_nested(tool)
        if executor is None:
            # Bare AbstractAgent workers have no executor to pre-install onto;
            # WorkerAgentTool.acall binds the attenuated child via
            # security_manager_scope (ambient contextvar) for that path.
            logger.debug(
                "No tool_executor on worker for tool '%s'; "
                "attenuation relies on ambient scope at acall.",
                tool.name,
            )
        else:
            existing = executor.security_manager
            if existing is None or existing is security_manager:
                executor.security_manager = security_manager.with_capability_bag(
                    _idle_worker_bag(tool, security_manager)
                )
            elif existing.workspace is _host_workspace():
                executor.security_manager = security_manager.with_capability_bag(
                    bag_of(existing)
                )
            elif existing.workspace is not security_manager.workspace:
                # The worker's own manager is kept on purpose, so this is
                # reported, not warned about; the line says what governs it.
                if tool.parent_bag is not None:
                    logger.info(
                        "Worker tool '%s' keeps its executor's own security "
                        "manager; each delegation runs under the attenuated "
                        "child bag on a copy of it.",
                        tool.name,
                    )
                else:
                    logger.info(
                        "Worker tool '%s' keeps its executor's own security "
                        "manager; the manager's security manager is not "
                        "forwarded to it.",
                        tool.name,
                    )
        if nested:
            _propagate_security_manager(nested, security_manager, visited=visited)


def _executor_and_nested(
    tool: WorkerAgentTool,
) -> Tuple[Optional[ToolExecutor], List[AbstractTool]]:
    """The declared tool_executor of tool's worker, and the WorkerAgentTools registered with it.

    A worker with no executor has none, and no nested workers.

    Raises:
        ConfigurationError: When tool_executor holds anything but a ToolExecutor.
    """
    executor = tool.worker.tool_executor
    if executor is None:
        return None, []
    executor = checked_tool_executor(
        executor, f"{type_name(tool.worker)}.tool_executor"
    )
    nested: List[AbstractTool] = [
        nested_tool
        for nested_tool in executor.tool_registry.get_all_tools().values()
        if isinstance(nested_tool, WorkerAgentTool)
    ]
    return executor, nested


def _worker_ceilings(
    worker_tools: Sequence[AbstractTool],
    capability_bag: Optional[CapabilityBag],
    parent_agent_id: str,
    *,
    visited: Optional[Dict[int, Tuple[Optional[CapabilityBag], str]]] = None,
    nested: bool = False,
) -> List[Tuple[WorkerAgentTool, Optional[CapabilityBag], str]]:
    """Each WorkerAgentTool reachable from worker_tools, the bag wiring stamps on it, and its delegator's id.

    Pure: reads the tools and their workers, changes nothing. A top-level
    tool's ceiling is capability_bag. A nested tool's ceiling is the bag its
    delegating tool installs on each delegation: that tool's child bag under
    its own parent bag, or under its ceiling when it has none, so a
    grandchild never recovers a grant the intermediate worker never held.
    Each tool belongs to exactly one ceiling: one tool instance reached on
    two paths (on the roster and under another worker, or under two
    workers) must be reached under equal ceilings, since wiring stamps one
    parent bag on it, and a tool that already carries a parent bag (set by
    hand, or stamped by an earlier build) must carry the ceiling this build
    gives it. With no capability_bag a roster tool has no ceiling and its own
    parent bag stands; a tool nested under a delegating worker that carries
    a bag (a parent bag or a worker_bag) has one, its delegator's child bag,
    so a hand-set parent bag other than that is refused. nested is True for the tools below the roster.

    Raises:
        CapabilityAttenuationError: When a delegating tool's worker_bag
            widens the bag it attenuates under, naming the tool.
        ConfigurationError: When one tool is reached under two different
            ceilings, naming the tool and both delegators, or carries a
            parent bag other than its ceiling, naming the tool and its
            delegator.
    """
    if visited is None:
        visited = {}
    walked: List[Tuple[WorkerAgentTool, Optional[CapabilityBag], str]] = []
    for tool in worker_tools:
        if not isinstance(tool, WorkerAgentTool):
            continue
        seen = visited.get(id(tool))
        if seen is not None:
            earlier_ceiling, earlier_delegator = seen
            if earlier_ceiling != capability_bag:
                raise ConfigurationError(
                    f"Worker tool '{tool.name}' is reached under two different "
                    f"capability ceilings, from '{earlier_delegator}' and from "
                    f"'{parent_agent_id}', and wiring stamps one parent bag on "
                    "it. Give each delegation path its own WorkerAgentTool "
                    "instance."
                )
            continue
        if (
            capability_bag is not None
            and tool.parent_bag is not None
            and tool.parent_bag != capability_bag
        ):
            ceiling_text = (
                f"its delegator's child bag ('{parent_agent_id}' delegates to it)"
                if nested
                else f"the capability ceiling '{parent_agent_id}' gives it"
            )
            raise ConfigurationError(
                f"Worker tool '{tool.name}' already carries a parent_bag other "
                f"than {ceiling_text} in this build (a parent_bag set by hand, "
                "or stamped by an earlier build_worker_manager under another "
                "bag), and a worker tool belongs to exactly one ceiling. Give "
                "each team its own WorkerAgentTool instance, or leave parent_bag "
                "unset."
            )
        visited[id(tool)] = (capability_bag, parent_agent_id)
        walked.append((tool, capability_bag, parent_agent_id))
        _, below = _executor_and_nested(tool)
        if not below:
            continue
        held = tool.parent_bag if tool.parent_bag is not None else capability_bag
        try:
            nested_ceiling = tool._child_bag_under(held)
        except CapabilityAttenuationError as exc:
            raise CapabilityAttenuationError(
                f"Worker tool '{tool.name}' widens parent grants during "
                f"build-time isolation wiring: {exc}",
                parent=exc.parent,
                requested=exc.requested,
            ) from exc
        walked.extend(
            _worker_ceilings(
                below, nested_ceiling, tool.name, visited=visited, nested=True
            )
        )
    return walked


def _refuse_unsettled_child_bags(
    ceilings: Sequence[Tuple[WorkerAgentTool, Optional[CapabilityBag], str]],
) -> None:
    """Refuse a tool whose child bag this wiring cannot settle.

    A worker_bag with no parent bag would run its worker with no bag at all, its
    worker_bag ignored. A parent bag with no worker_bag, over a worker a tool
    source feeds, leaves no tools to compute the default child bag from. Each is
    refused naming the tool, before anything is wired, so the model never reads
    it at a first delegation.
    """
    for tool, ceiling, _ in ceilings:
        held = tool.parent_bag if tool.parent_bag is not None else ceiling
        if held is not None:
            tool._requested_bag_under(held)
        elif tool.worker_bag is not None:
            raise ConfigurationError(
                f"Worker tool '{tool.name}' carries a worker_bag but wiring gives "
                "it no parent_bag to attenuate it under, so its worker would run "
                "with no bag at all. Pass capability_bag= to build_worker_manager "
                "(or set parent_bag on the tool, or on the tool that delegates "
                "to it)."
            )


def _refuse_rewired_worker_tools(
    ceilings: Sequence[Tuple[WorkerAgentTool, Optional[CapabilityBag], str]],
    *,
    communicator: Optional[AbstractCommunicator],
) -> None:
    """Refuse a tool an earlier build wired to a different communicator.

    A worker tool posts its summary on one communicator, so a second build
    that gives it another one (None counts as one) is refused naming the
    tool, before anything is wired. A build on the same communicator re-stamps
    the delegator id, so the latest build wins, and the outer build of a
    nested team names the tool that delegates to each nested tool.
    """
    for tool, _, _ in ceilings:
        if tool._wired_by_build and tool.communicator is not communicator:
            raise ConfigurationError(
                f"Worker tool '{tool.name}' was wired by an earlier "
                "build_worker_manager to a different communicator, and a worker "
                "tool posts its summary to exactly one team. Give each team its "
                "own WorkerAgentTool instance."
            )


def _wire_isolation(
    ceilings: Sequence[Tuple[WorkerAgentTool, Optional[CapabilityBag], str]],
    *,
    communicator: Optional[AbstractCommunicator],
) -> None:
    """Stamp each tool's ceiling as its parent bag, the communicator, and its delegator's id.

    The ceilings come from _worker_ceilings, so attenuation applies at every
    delegation level, not only the top-level roster.
    """
    for tool, ceiling, parent_agent_id in ceilings:
        if ceiling is not None and tool.parent_bag is None:
            tool.parent_bag = ceiling
        tool.communicator = communicator
        tool.parent_agent_id = parent_agent_id
        tool._wired_by_build = True


def build_worker_manager(
    llm: ChatModel,
    worker_tools: Sequence[AbstractTool],
    *,
    planner: Optional[AbstractPlanner] = None,
    prompt_builder: Optional[PromptBuilder] = None,
    events: Optional[AgentEventBus] = None,
    security_manager: Optional[SecurityManager] = None,
    capability_bag: Optional[CapabilityBag] = None,
    communicator: Optional[AbstractCommunicator] = None,
    parent_agent_id: str = "manager",
    max_steps: int = 10,
    max_actions_per_turn: Optional[int] = None,
    compactor: Optional[Compactor] = None,
    context_providers: Sequence[ContextProvider] = (),
    **agent_kwargs: Any,
) -> SimpleAgent:
    """Build a fan-out manager as a plain SimpleAgent over worker tools.

    Pure wiring, by design: the returned agent is an ordinary SimpleAgent
    whose planner is a ReActPlanner reading JSON replies (one "action"
    object at a count of 1, an "actions" array of up to
    max_actions_per_turn calls above it), and whose ToolExecutor dispatches
    over a fresh registry holding worker_tools.
    Multi-worker delegation in one turn is therefore an ordinary
    ToolCallBatch with the loop's usual scheduling, observation, event, and
    guard behavior. The returned manager is itself an AbstractAgent, so it can
    be wrapped in a WorkerAgentTool and delegated to by an outer manager.

    One event bus is shared between the executor and the agent: the
    executor then owns per-call tool event emission and also emits
    ToolBatchScheduledEvent, and the agent's constructor consistency check
    holds. Pass events to plug in an existing bus; otherwise a fresh
    AgentEventBus is created.

    The executor is the helper's own. A planner passed as planner= brings
    the registry the worker tools are registered into, and its
    max_actions_per_turn is the manager's per-turn ceiling; a planner that
    states no count never fans out.

    Args:
        llm: The manager's model. Anything but a ChatModel is refused with
            ConfigurationError.
        worker_tools: The tools the manager delegates through, typically
            WorkerAgentTool instances. Ordinary tools may be mixed in; the
            registry rejects duplicate names.
        planner: The manager's planner, in place of the ReActPlanner the
            helper builds. Its tool_registry must be a ToolRegistry, and
            anything but an AbstractPlanner is refused with
            ConfigurationError, as is prompt_builder or max_actions_per_turn
            passed with it.
        prompt_builder: Application prompt content for the manager planner
            (role, examples, workflow). fairlib ships no prompt content;
            the planner merges its mandatory format instructions either way.
        events: An event bus shared by the manager and its executor.
        security_manager: Optional SecurityManager forwarded to the
            executor (any other object is refused with ConfigurationError),
            which then screens every delegation's validated
            input before dispatch. The same manager is also applied to each
            nested worker agent's ToolExecutor so egress policy is enforced at
            every delegation level (set security_manager on each agent if you
            build workers outside this helper). A worker whose executor
            already carries a security manager keeps its own; under a
            capability bag its delegations still run under the attenuated
            child bag.
        capability_bag: Optional default-deny grant bag the workers run
            under, stamped as the parent bag of every worker tool that does
            not already set parent_bag; a worker tool whose parent_bag is
            already set to anything other than the ceiling this build gives
            it (by hand, or by an earlier build under another bag) is
            refused with ConfigurationError naming it. When set and
            security_manager is None, a SecurityManager over this host carrying the
            bag is constructed;
            when security_manager carries no bag, a copy of it carrying this
            one is. A security_manager that carries a bag requires this
            argument (ConfigurationError without it; CapabilityBag() denies
            the workers everything, so a delegation under it ends the run
            with CapabilityAttenuationError), and it must lie inside that bag
            (CapabilityAttenuationError naming the excess). A worker tool
            that carries a worker_bag and would get no parent_bag from
            wiring is refused with ConfigurationError naming it, as is a
            worker tool under a bag with no worker_bag whose worker a tool
            source feeds (its default bag has no tools to read), and
            intermediate nested workers whose worker_bag widens the bag they
            attenuate under raise CapabilityAttenuationError named by tool.
            Every refusal is decided before any tool or security manager
            is changed; leaf tools still raise on first acall.
        communicator: Optional AbstractCommunicator for worker summary
            handoff, stamped on every worker tool the build reaches. Opt-in:
            when None, summaries are not posted (no default in-memory
            queue). A tool an earlier build wired to a different
            communicator is refused with ConfigurationError naming it.
        parent_agent_id: Communicator id for the manager (summary
            recipient), stamped on each top-level worker tool; a nested
            tool gets the name of the tool that delegates to it.
        max_steps: The manager's step ceiling.
        max_actions_per_turn: The planner's per-turn delegation count,
            which the manager takes as its per-turn ceiling. None reads
            tool_dispatch.max_actions_per_turn from central config when the
            manager is built.
        compactor: The manager's compactor, asked for one change to its
            view once per step; None compacts nothing, so the manager reads
            its whole session. A worker built
            outside this helper takes its own.
        context_providers: The manager's context providers, asked for each
            model request the manager sends; a worker built outside this
            helper takes its own.
        agent_kwargs: Forwarded to SimpleAgent (for example session_log or
            the loop-guard threshold).

    Returns:
        A SimpleAgent wired for concurrent worker fan-out.
    """
    llm = checked_chat_model(llm, "build_worker_manager")
    owned = [key for key in _HELPER_OWNED_KWARGS if key in agent_kwargs]
    if owned:
        raise ConfigurationError(
            f"build_worker_manager constructs {', '.join(owned)} itself and "
            f"cannot accept {'it' if len(owned) == 1 else 'them'} via "
            f"agent_kwargs; to supply custom components, construct "
            f"SimpleAgent directly."
        )
    registry = ToolRegistry()
    if planner is not None:
        checked_planner(planner, "build_worker_manager")
        if prompt_builder is not None or max_actions_per_turn is not None:
            raise ConfigurationError(
                "build_worker_manager takes prompt_builder and "
                "max_actions_per_turn for the planner it builds; a planner "
                "passed as planner= brings its own."
            )
        registry = checked(
            planner.tool_registry, ToolRegistry, "build_worker_manager's planner"
        )
    tools = list(worker_tools)
    if not tools:
        raise ConfigurationError(
            "build_worker_manager requires at least one worker tool; a "
            "manager with no workers cannot delegate."
        )

    # Every refusal below is decided before any caller object changes: the
    # walk reads the tools and changes nothing.
    if security_manager is not None:
        checked_security_manager(security_manager, "build_worker_manager")
    manager_bag = bag_of(security_manager) if security_manager is not None else None
    if manager_bag is not None:
        if capability_bag is None:
            raise ConfigurationError(
                "build_worker_manager was given a security manager that carries a "
                "capability bag but no bag for the workers; pass capability_bag= "
                "(capability_bag=CapabilityBag() denies the workers everything: a "
                "delegation under it ends the run with CapabilityAttenuationError)."
            )
        try:
            attenuate(manager_bag, capability_bag)
        except CapabilityAttenuationError as exc:
            raise CapabilityAttenuationError(
                "build_worker_manager's capability_bag grants what the security "
                f"manager's own bag does not: {exc}",
                parent=manager_bag,
                requested=capability_bag,
            ) from exc
    ceilings = _worker_ceilings(tools, capability_bag, parent_agent_id)
    _refuse_unsettled_child_bags(ceilings)
    _refuse_rewired_worker_tools(ceilings, communicator=communicator)

    if capability_bag is not None and security_manager is None:
        security_manager = SecurityManager(
            _host_workspace(), capability_bag=capability_bag
        )
    elif capability_bag is not None and security_manager is not None:
        # Derive a manager-local copy; never mutate the caller's shared manager.
        if manager_bag is None:
            security_manager = security_manager.with_capability_bag(capability_bag)

    # A build is sync and only wires: each worker tool registers its ids at
    # the start of a delegation.
    _wire_isolation(ceilings, communicator=communicator)

    # An omitted count is the setting's, read when the manager is built.
    from fairlib.core.config import resolve_setting

    for tool in tools:
        registry.register_tool(tool)
    bus = events if events is not None else AgentEventBus()
    if planner is None:
        count = resolve_setting(
            max_actions_per_turn, "tool_dispatch", "max_actions_per_turn", required=True
        )
        planner = ReActPlanner(
            llm, registry, prompt_builder, max_actions_per_turn=count
        )
    executor = ToolExecutor(registry, security_manager, events=bus)
    # The bus is bound before the workers' managers are derived, so every
    # derived manager starts with it and publishes where the team listens.
    if security_manager is not None:
        security_manager.bind_event_bus(bus)
    _propagate_security_manager(tools, security_manager)
    manager = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        max_steps=max_steps,
        events=bus,
        compactor=compactor,
        context_providers=context_providers,
        **agent_kwargs,
    )
    return manager
