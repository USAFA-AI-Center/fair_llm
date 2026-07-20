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
fairlib.modules.agent.worker_tool, and the design is recorded in ADR-0006.

build_worker_manager is a module function rather than a class: it is a
stateless construction transform with no state or polymorphism to earn a
class.
"""

import logging
from typing import Optional, Sequence

from fairlib.core.errors import ConfigurationError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.tools import AbstractTool
from fairlib.core.prompts import PromptBuilder
from fairlib.modules.action.executor import ToolExecutor
from fairlib.modules.action.tools.registry import ToolRegistry
from fairlib.modules.agent.simple_agent import SimpleAgent
from fairlib.modules.memory.base import WorkingMemory
from fairlib.modules.planning.multi_action_planner import MultiActionReActPlanner

logger = logging.getLogger(__name__)


def build_worker_manager(
    llm: AbstractChatModel,
    worker_tools: Sequence[AbstractTool],
    *,
    memory: Optional[AbstractMemory] = None,
    prompt_builder: Optional[PromptBuilder] = None,
    events: Optional[AbstractEventBus] = None,
    max_steps: int = 10,
    max_actions_per_turn: Optional[int] = None,
    **agent_kwargs,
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
        max_steps: The manager's step ceiling.
        max_actions_per_turn: Per-turn delegation ceiling, applied to both
            the planner's parser and the agent's dispatch boundary. None
            reads tool_dispatch.max_actions_per_turn from central config.
        agent_kwargs: Forwarded to SimpleAgent (for example stateless or
            the loop-guard thresholds).

    Returns:
        A SimpleAgent wired for concurrent worker fan-out.
    """
    tools = list(worker_tools)
    if not tools:
        raise ConfigurationError(
            "build_worker_manager requires at least one worker tool; a "
            "manager with no workers cannot delegate."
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
    executor = ToolExecutor(registry, events=bus)
    manager_memory = memory if memory is not None else WorkingMemory()
    return SimpleAgent(
        llm=llm,
        planner=planner,
        tool_executor=executor,
        memory=manager_memory,
        max_steps=max_steps,
        events=bus,
        max_actions_per_turn=max_actions_per_turn,
        **agent_kwargs,
    )
