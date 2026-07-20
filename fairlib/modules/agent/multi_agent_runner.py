# fairlib.modules.agent/multi_agent_runner.py
"""
Hierarchical multi-agent orchestrator.

This module implements a hierarchical multi-agent collaboration pattern, often
called the manager-worker or dispatcher model. It is designed for solving
complex problems that require multiple distinct steps or areas of expertise
that would be difficult for a single agent to handle alone.

The system is composed of a central manager agent that acts as a project lead
or dispatcher. The manager analyzes a complex task, breaks it down into
smaller logical sub-tasks, and delegates each sub-task to a specialized worker
agent. The workers execute their tasks and report the results back to the
manager, which then synthesizes the information into a final, comprehensive
answer.

This module holds HierarchicalAgentRunner, the central orchestrator that
manages the workflow: it sits above the manager and the workers, passing
tasks down and routing results back up. The manager's brain, ManagerPlanner,
is a text planner and lives with the other planners, in
fairlib.modules.planning.manager_planner (import it from there or from the
fairlib package root).

HierarchicalAgentRunner is the sequential single-delegation runner: each
manager turn delegates to exactly one worker, and workers never run
concurrently. For concurrent multi-worker fan-out, build the manager with
fairlib.modules.agent.worker_manager.build_worker_manager instead, which wires
workers as tools under the SimpleAgent batch loop (see ADR-0006). Whether
this runner is later deprecated in favor of that path is an open ADR
question, not decided here.
"""

import logging
from typing import Dict

# --- Core Framework Imports ---
from fairlib.core.errors import ConfigurationError, MaxStepsExceeded, PlannerParseError
from fairlib.core.base_agent import BaseAgent
from fairlib.core.message import Message, FinalAnswer, ToolCallBatch

logger = logging.getLogger(__name__)


class HierarchicalAgentRunner:
    """Orchestrates a team of agents with a central manager and multiple workers."""
    def __init__(self, manager_agent: BaseAgent, workers: Dict[str, BaseAgent], max_steps: int = 15):
        # The manager loop is single-action by design: each turn delegates to
        # exactly one worker. A batch-capable planner declares itself via the
        # AbstractPlanner.emits_tool_call_batches capability, so the wiring
        # mistake fails here at construction instead of surfacing mid-run on
        # the first turn the model happens to batch. The strict is-True
        # comparison keeps spec'd mocks in tests from tripping the check (a
        # MagicMock attribute is truthy but is not True). Workers are
        # unaffected - each runs its own SimpleAgent loop, which handles
        # batches. The run loop keeps its isinstance rejection as the hard
        # backstop for planners that emit a batch without declaring the
        # capability.
        manager_planner = getattr(manager_agent, "planner", None)
        if getattr(manager_planner, "emits_tool_call_batches", False) is True:
            raise ConfigurationError(
                "HierarchicalAgentRunner's manager loop is single-action, but "
                "the manager agent's planner declares "
                "emits_tool_call_batches=True. Wire the manager with a "
                "single-action planner (e.g. ManagerPlanner); workers may use "
                "multi-action planners."
            )
        self.manager = manager_agent
        self.workers = workers
        self.max_steps = max_steps
        
    async def arun(self, user_input: str) -> str:
        """Runs the hierarchical multi-agent workflow from start to finish."""
        logger.info(f"\n--- Running Hierarchical Team for Request: '{user_input}' ---")
        self.manager.memory.add_message(Message(role="user", content=user_input))

        current_request = user_input

        _consecutive_parse_failures = 0

        for i in range(self.max_steps):
            logger.info(f"\n--- Manager Turn {i+1}/{self.max_steps} ---")

            try:
                plan_result = await self.manager.planner.aplan(
                    self.manager.memory.get_history(), current_request
                )
                _consecutive_parse_failures = 0
            except PlannerParseError:
                _consecutive_parse_failures += 1
                if _consecutive_parse_failures < 2:
                    logger.warning(
                        "ManagerPlanner returned unparseable response "
                        "(attempt %d). Retrying.",
                        _consecutive_parse_failures,
                    )
                    retry_msg = Message(
                        role="system",
                        content=(
                            "Your previous response was not valid JSON or was "
                            "missing the required 'tool_name' and 'tool_input' "
                            "fields. Restate your delegation decision in the "
                            "required JSON format."
                        ),
                    )
                    self.manager.memory.add_message(retry_msg)
                    continue
                logger.error(
                    "ManagerPlanner failed %d consecutive times. "
                    "Propagating PlannerParseError to caller.",
                    _consecutive_parse_failures,
                )
                raise

            if isinstance(plan_result, FinalAnswer):
                logger.info("Manager has concluded the task with a final answer.")
                return plan_result.text

            if isinstance(plan_result, ToolCallBatch):
                # A structural misconfiguration, not a transient parse
                # failure: re-prompting cannot change what planner class the
                # manager was wired with, so fail loudly at the misuse point
                # instead of burning the parse-retry budget on it. Workers
                # are unaffected - each runs its own SimpleAgent loop, which
                # handles batches.
                raise ConfigurationError(
                    "HierarchicalAgentRunner's manager loop does not support "
                    "multi-action planners; the manager planner must return "
                    "a single (Thought, Action) or a FinalAnswer per turn."
                )

            try:
                thought, action = plan_result
            except (ValueError, TypeError) as exc:
                logger.error(
                    "ManagerPlanner returned a value that is neither a "
                    "FinalAnswer nor a (Thought, Action) tuple: %r",
                    plan_result,
                )
                raise PlannerParseError(
                    "ManagerPlanner returned a malformed plan_result. The "
                    "planner contract requires either a FinalAnswer or a "
                    "(Thought, Action) tuple.",
                    raw_output=repr(plan_result),
                ) from exc
            # Dispatch memory formatting through the planner so the runner
            # does not hard-code the manager's memory shape. Preserves the
            # legacy "thought-text-only" representation via
            # ManagerPlanner.format_turn_for_memory.
            self.manager.memory.add_message(
                self.manager.planner.format_turn_for_memory(plan_result)
            )
            logger.info(f"Manager Thought: {thought.text}")

            if action.tool_name == "delegate":
                if not isinstance(action.tool_input, dict):
                    error_msg = "Error: Manager's delegate input was not a valid dictionary."
                    self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
                    continue
                worker_name = action.tool_input.get("worker_name")
                task = action.tool_input.get("task")
                
                # Case-insensitive worker lookup: LLMs may output
                # "safetyguard" instead of "SafetyGuard".
                resolved_name = None
                if worker_name:
                    for registered_name in self.workers:
                        if registered_name.lower() == worker_name.lower():
                            resolved_name = registered_name
                            break

                if resolved_name and task:
                    logger.info(f"Manager Action: Delegating task to '{resolved_name}': '{task}'")
                    worker = self.workers[resolved_name]
                    try:
                        worker_result = await worker.arun(task)
                    except Exception as e:
                        worker_result = f"Error: Worker '{resolved_name}' failed with exception: {e}"
                        logger.error(worker_result)
                    observation = f"Result from {resolved_name}: {worker_result}"
                    logger.info(f"Observation for Manager: {observation}")
                    # Use the 'system' role to provide observations from workers
                    self.manager.memory.add_message(Message(role="system", content=observation))

                else:
                    available = ", ".join(self.workers.keys())
                    error_msg = (
                        f"Error: Manager delegation failed. Worker '{worker_name}' not found or task not specified. "
                        f"Available workers: {available}"
                    )
                    logger.error(error_msg)
                    self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
            else:
                error_msg = f"Error: Manager attempted an invalid action '{action.tool_name}'."
                logger.error(error_msg)
                self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
            
            current_request = ""

        logger.warning("Agent team stopped after reaching max steps.")
        raise MaxStepsExceeded(
            self.max_steps,
            partial_history=self.manager.memory.get_history(),
        )
