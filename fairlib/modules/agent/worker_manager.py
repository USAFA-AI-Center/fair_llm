# fairlib.modules.agent/worker_manager.py
"""
The composition helper for parallel worker fan-out: build a manager as a
plain SimpleAgent over worker tools.

This module is a composition root, like the agent factory: it exists to
pick and wire the concrete pieces (MultiActionReActPlanner, ToolExecutor,
ToolRegistry, WorkingMemory) that make a fan-out manager, so it imports
those concretes by design. Everything the manager does at runtime is the
ordinary SimpleAgent batch loop; no dispatch code lives here. The adapter
that turns a worker agent into a tool lives in
fairlib.modules.agent.worker_tool.

build_worker_manager is a module function rather than a class: it is a
stateless construction transform with no state or polymorphism to earn a
class.
"""

from typing import Any, Optional, Sequence

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.errors import CapabilityAttenuationError, ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.communicator import AbstractCommunicator
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.log import get_logger
from fairlib.core.prompts import PromptBuilder
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.agent.worker_tool import WorkerAgentTool
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner
from fairlib.modules.security.basic_security_manager import BasicSecurityManager

# Components the helper constructs itself; forwarding one via agent_kwargs
# would otherwise surface as a raw TypeError from an internal frame.
_HELPER_OWNED_KWARGS = ("llm", "planner", "tool_executor", "memory")

logger = get_logger(__name__)


def _idle_worker_bag(
    tool: WorkerAgentTool, security_manager: AbstractSecurityManager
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
    if security_manager.get_capability_bag() is not None:
        return CapabilityBag()
    if tool.parent_bag is not None:
        return CapabilityBag()
    return None


def _propagate_security_manager(
    worker_tools: Sequence[AbstractTool],
    security_manager: Optional[AbstractSecurityManager],
    *,
    visited: Optional[set[int]] = None,
) -> None:
    """Forward egress policy to nested worker agents' executors (recursive).

    Each worker receives a cloned security manager so capability-bag
    attenuation on one worker cannot mutate the parent's bag mid fan-out.
    A worker whose executor already carries its own security manager keeps
    it: that is the adopter's policy for the worker, so the manager's is not
    forwarded. Under a parent bag, each delegation still runs under the
    attenuated child bag, installed on a copy of the worker's own manager.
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
        executor = getattr(tool.worker, "tool_executor", None)
        if executor is None:
            # Bare BaseAgent workers have no executor to pre-install onto;
            # WorkerAgentTool.acall binds the attenuated child via
            # security_manager_scope (ambient contextvar) for that path.
            logger.debug(
                "No tool_executor on worker for tool '%s'; "
                "attenuation relies on ambient scope at acall.",
                tool.name,
            )
        else:
            existing = executor.security_manager
            if existing is not None and existing is not security_manager:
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
            else:
                executor.security_manager = security_manager.with_capability_bag(
                    _idle_worker_bag(tool, security_manager)
                )
        nested: list[AbstractTool] = []
        worker_planner = getattr(tool.worker, "planner", None)
        tool_registry = (
            worker_planner.tool_registry if worker_planner is not None else None
        )
        if tool_registry is not None:
            for nested_tool in tool_registry.get_all_tools().values():
                if isinstance(nested_tool, WorkerAgentTool):
                    nested.append(nested_tool)
        if nested:
            _propagate_security_manager(nested, security_manager, visited=visited)


def _nested_worker_tools(tool: WorkerAgentTool) -> list[AbstractTool]:
    """WorkerAgentTools registered under a worker's planner registry."""
    nested: list[AbstractTool] = []
    worker_planner = getattr(tool.worker, "planner", None)
    tool_registry = worker_planner.tool_registry if worker_planner is not None else None
    if tool_registry is None:
        return nested
    for nested_tool in tool_registry.get_all_tools().values():
        if isinstance(nested_tool, WorkerAgentTool):
            nested.append(nested_tool)
    return nested


def _wire_isolation(
    worker_tools: Sequence[AbstractTool],
    *,
    capability_bag: Optional[CapabilityBag],
    communicator: Optional[AbstractCommunicator],
    parent_agent_id: str,
) -> None:
    """Stamp parent bag, communicator, and parent id onto WorkerAgentTools.

    Recurses into nested worker tools so attenuation applies at every
    delegation level, not only the top-level roster.
    """
    for tool in worker_tools:
        if not isinstance(tool, WorkerAgentTool):
            continue
        if capability_bag is not None and tool.parent_bag is None:
            tool.parent_bag = capability_bag
        if communicator is not None and tool.communicator is None:
            tool.communicator = communicator
        if tool.parent_agent_id == "manager":
            tool.parent_agent_id = parent_agent_id
        # Nested workers attenuate under this tool's effective child bag,
        # not the raw parent grants (otherwise a grandchild can recover a
        # tool name the intermediate worker never held).
        nested = _nested_worker_tools(tool)
        if not nested:
            continue
        try:
            nested_ceiling = tool.effective_child_bag()
        except CapabilityAttenuationError as exc:
            raise CapabilityAttenuationError(
                f"Worker tool '{tool.name}' widens parent grants during "
                f"build-time isolation wiring: {exc}",
                parent=exc.parent,
                requested=exc.requested,
            ) from exc
        _wire_isolation(
            nested,
            capability_bag=nested_ceiling,
            communicator=communicator,
            parent_agent_id=tool.name,
        )


def build_worker_manager(
    llm: AbstractChatModel,
    worker_tools: Sequence[AbstractTool],
    *,
    memory: Optional[AbstractMemory] = None,
    prompt_builder: Optional[PromptBuilder] = None,
    events: Optional[AbstractEventBus] = None,
    security_manager: Optional[AbstractSecurityManager] = None,
    capability_bag: Optional[CapabilityBag] = None,
    communicator: Optional[AbstractCommunicator] = None,
    parent_agent_id: str = "manager",
    max_steps: int = 10,
    max_actions_per_turn: Optional[int] = None,
    **agent_kwargs: Any,
) -> SimpleAgent:
    """Build a fan-out manager as a plain SimpleAgent over worker tools.

    Pure wiring, by design: the returned agent is an ordinary SimpleAgent
    whose planner is the batch-capable MultiActionReActPlanner and whose
    ToolExecutor dispatches over a fresh registry holding worker_tools.
    Multi-worker delegation in one turn is therefore an ordinary
    ToolCallBatch with the loop's usual scheduling, observation, event, and
    guard behavior. The returned manager is itself a BaseAgent, so it can
    be wrapped in a WorkerAgentTool and delegated to by an outer manager.

    One event bus is shared between the executor and the agent: the
    executor then owns per-call tool event emission and also emits
    ToolBatchScheduledEvent, and the agent's constructor consistency check
    holds. Pass events to plug in an existing bus; otherwise a fresh
    AgentEventBus is created.

    The planner and executor are deliberately not injectable: a fan-out
    manager requires a batch-capable planner, and an override parameter
    would invite wiring one that silently never fans out. For a different
    planner, construct SimpleAgent directly - the constructor's bus
    consistency check protects the executor wiring either way.

    Args:
        llm: The manager's model.
        worker_tools: The tools the manager delegates through, typically
            WorkerAgentTool instances. Ordinary tools may be mixed in; the
            registry rejects duplicate names.
        memory: The manager's memory. Defaults to a fresh WorkingMemory.
        prompt_builder: Application prompt content for the manager planner
            (role, examples, workflow). fairlib ships no prompt content;
            the planner merges its mandatory format instructions either way.
        events: An event bus shared by the manager and its executor.
        security_manager: Optional security component forwarded to the
            executor, which then screens every delegation's validated
            input before dispatch. The same manager is also applied to each
            nested worker agent's ToolExecutor so egress policy is enforced at
            every delegation level (set security_manager on each agent if you
            build workers outside this helper). A worker whose executor
            already carries a security manager keeps its own; under a
            capability bag its delegations still run under the attenuated
            child bag.
        capability_bag: Optional default-deny grant bag for the manager and
            attenuated onto worker tools that do not already set parent_bag.
            When set and security_manager is None, a BasicSecurityManager
            carrying the bag is constructed. Intermediate nested workers
            whose worker_bag widens the parent raise CapabilityAttenuationError
            at build time (named by tool); leaf tools still raise on first
            acall.
        communicator: Optional AbstractCommunicator for worker summary
            handoff. Opt-in: when None, summaries are not posted (no
            default in-memory queue).
        parent_agent_id: Communicator id for the manager (summary recipient).
        max_steps: The manager's step ceiling.
        max_actions_per_turn: Per-turn delegation ceiling, applied to both
            the planner's parser and the agent's dispatch boundary. None
            reads tool_dispatch.max_actions_per_turn from central config.
        agent_kwargs: Forwarded to SimpleAgent (for example stateless or
            the loop-guard thresholds).

    Returns:
        A SimpleAgent wired for concurrent worker fan-out.
    """
    owned = [key for key in _HELPER_OWNED_KWARGS if key in agent_kwargs]
    if owned:
        raise ConfigurationError(
            f"build_worker_manager constructs {', '.join(owned)} itself and "
            f"cannot accept {'it' if len(owned) == 1 else 'them'} via "
            f"agent_kwargs; to supply custom components, construct "
            f"SimpleAgent directly."
        )
    tools = list(worker_tools)
    if not tools:
        raise ConfigurationError(
            "build_worker_manager requires at least one worker tool; a "
            "manager with no workers cannot delegate."
        )

    if capability_bag is not None and security_manager is None:
        security_manager = BasicSecurityManager(capability_bag=capability_bag)
    elif capability_bag is not None and security_manager is not None:
        # Derive a manager-local copy; never mutate the caller's shared manager.
        if security_manager.get_capability_bag() is None:
            security_manager = security_manager.with_capability_bag(capability_bag)

    # Communicator is opt-in: only wire when the caller passes one.
    if communicator is not None:
        register = getattr(communicator, "register_agent", None)
        if callable(register):
            register(parent_agent_id)
            for tool in tools:
                if isinstance(tool, WorkerAgentTool):
                    register(tool.name)

    _wire_isolation(
        tools,
        capability_bag=capability_bag,
        communicator=communicator,
        parent_agent_id=parent_agent_id,
    )

    registry = ToolRegistry()
    for tool in tools:
        registry.register_tool(tool)
    bus = events if events is not None else AgentEventBus()
    planner = MultiActionReActPlanner(
        llm,
        registry,
        prompt_builder,
        max_actions_per_turn=max_actions_per_turn,
    )
    executor = ToolExecutor(registry, security_manager, events=bus)
    # The bus is bound before the workers' managers are derived, so every
    # derived manager starts with it and publishes where the team listens.
    if security_manager is not None:
        security_manager.bind_event_bus(bus)
    _propagate_security_manager(tools, security_manager)
    manager_memory = memory if memory is not None else WorkingMemory()
    manager = SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=manager_memory,
        max_steps=max_steps,
        events=bus,
        max_actions_per_turn=max_actions_per_turn,
        **agent_kwargs,
    )
    return manager
