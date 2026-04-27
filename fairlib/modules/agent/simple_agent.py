# fairlib.modules.agent/simple_agent.py

"""
The Simple Agent module.

This module contains SimpleAgent, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the core workhorse that
powers most single-agent and worker-agent systems.

SimpleAgent orchestrates the fundamental cognitive cycle of an AI agent. It
connects the brain (the Planner), the hands (the Tool Executor), and the
memory into a cohesive loop, allowing the agent to perform multi-step
reasoning to solve problems. This loop is commonly known as the ReAct
(Reason + Act) pattern.

Design invariant: this module depends only on the abstract planner /
executor / memory / LLM interfaces. It never imports a concrete planner
class, because each planner owns its own memory format via
AbstractPlanner.format_turn_for_memory. Adding a new planner subclass
must not require touching this file.
"""

import logging
from typing import List, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.errors import (
    AdapterError,
    FairlibError,
    MaxStepsExceeded,
    PlannerParseError,
    ToolInvocationError,
)
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.core.prompts import AgentCapability

logger = logging.getLogger(__name__)


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner to reason and act in a loop. It can be
    configured to be stateful (for conversations) or stateless (for
    single-task execution as a worker).
    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False,
        capability: Optional['AgentCapability'] = None,
        role_description: Optional[str] = None
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner.
            planner: The planning component that decides the next action.
            tool_executor: The component that executes tool actions.
            memory: The memory system for storing conversation history.
            max_steps: The maximum number of reasoning steps to prevent loops.
            stateless: If True, the agent clears its memory before each run,
                       making it suitable as a worker agent. Defaults to False.
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless
        self.capability = capability
        self.role_description: str = "A helpful AI assistant."

        # Typed signal for the most recent abnormal termination of arun().
        # Callers that want to route on cause (parse failure vs. adapter
        # outage vs. step exhaustion) read self._last_error rather than
        # string-matching the returned fallback. None on a clean run.
        self._degraded: bool = False
        self._last_error: Optional[FairlibError] = None

    async def arun(self, user_input: str) -> str:
            """
            Runs the agent's main reasoning loop (the ReAct cycle).

            This method orchestrates the agent's entire process by repeatedly
            calling the planner and the tool executor. It is designed to be robust
            and handle both conversational (stateful) and worker (stateless) roles.

            The ReAct (Reason-Act-Observe) Cycle implemented here is as follows:
            1.  PLAN: The planner is called to generate a `Thought` and an `Action`
                based on the current history.
            2.  ACT: The `Action` (a tool call) is executed by the `ToolExecutor`.
            3.  OBSERVE: The result from the tool is formatted as an "Observation"
                and added back to memory to inform the next planning step.

            This cycle continues until the planner returns a `FinalAnswer` or the
            maximum number of steps is reached.

            Args:
                user_input: The input or query from the user that kicks off the task.

            Returns:
                The agent's final response as a string.
            """
            # For stateless worker agents, clear memory at the start of each task.
            if self.stateless:
                self.memory.clear()

            # Reset typed-error state so a previous run's _last_error does
            # not bleed into this one.
            self._degraded = False
            self._last_error = None

            turn_messages: List[Message] = [Message(role="user", content=user_input)]
            current_request = user_input

            _consecutive_parse_failures = 0

            for step in range(self.max_steps):
                logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

                history = await self.memory.aget_history()

                # The planner generates a plan based on the history. We
                # discriminate failure modes here: parse errors are
                # recoverable by re-prompting; adapter errors are not.
                try:
                    plan_result = await self.planner.aplan(history, current_request)
                    _consecutive_parse_failures = 0
                except PlannerParseError as exc:
                    _consecutive_parse_failures += 1
                    if _consecutive_parse_failures < 2:
                        logger.warning(
                            "Planner returned empty/unparseable response "
                            "(attempt %d). Retrying.",
                            _consecutive_parse_failures,
                        )
                        retry_msg = Message(
                            role="system",
                            content=(
                                "Your previous response was empty or could not "
                                "be parsed. Restate your thought process and "
                                "try again. You MUST adhere to formatting instructions!"
                            ),
                        )
                        self.memory.add_message(retry_msg)
                        continue
                    else:
                        logger.error(
                            "Planner failed %d consecutive times. "
                            "Returning degraded fallback.",
                            _consecutive_parse_failures,
                        )
                        self._degraded = True
                        self._last_error = exc
                        fallback = (
                            "I'm having difficulty processing this right now. "
                            "Could you try rephrasing your question or "
                            "breaking it into smaller parts?"
                        )
                        self.memory.add_message(
                            Message(role="assistant", content=fallback)
                        )
                        return fallback
                except AdapterError as exc:
                    # The LLM provider itself failed (timeout, quota,
                    # malformed response). Re-prompting will not help;
                    # surface a degraded answer and exit.
                    logger.error(
                        "AdapterError from %s during planning: %s",
                        exc.provider or "<unknown>",
                        exc,
                    )
                    self._degraded = True
                    self._last_error = exc
                    fallback = (
                        "I'm temporarily unable to reach the language model. "
                        "Please try again in a moment."
                    )
                    self.memory.add_message(
                        Message(role="assistant", content=fallback)
                    )
                    return fallback

                if isinstance(plan_result, FinalAnswer):
                    final_answer_text = plan_result.text
                    logger.info(f"Thought: {final_answer_text}")
                    logger.info("Action: Final Answer")
                    # Dispatch memory serialization through the abstract
                    # planner contract. The planner decides how its own
                    # output must look in history so that the next turn's
                    # prompt is consistent with its parser.
                    turn_messages.append(
                        self.planner.format_turn_for_memory(plan_result)
                    )
                    for msg in turn_messages:
                        self.memory.add_message(msg)
                    return final_answer_text

                try:
                    thought, action = plan_result
                    logger.info(f"Thought: {thought.text}")
                    logger.info(f"Action: Using tool '{action.tool_name}' with input '{action.tool_input}'")
                except (ValueError, TypeError):
                    error_message = "Error: The planner returned a malformed response. Ending task."
                    logger.error(error_message)
                    return error_message

                # Memory format is owned by the planner — the agent only hands
                # the plan_result back to be serialized. This keeps SimpleAgent
                # free of any knowledge about concrete planner subclasses.
                turn_messages.append(
                    self.planner.format_turn_for_memory(plan_result)
                )

                try:
                    # Use async execution if available (for MCP tools, etc.)
                    if hasattr(self.tool_executor, 'aexecute'):
                        observation_output = await self.tool_executor.aexecute(action.tool_name, action.tool_input)
                    else:
                        observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
                    logger.info(f"Observation: {observation_output}")
                except ToolInvocationError as exc:
                    # Executor already typed the failure. Use the carried
                    # tool_name verbatim so downstream consumers can route
                    # on it without parsing the observation string.
                    observation_output = (
                        f"Error in tool '{exc.tool_name}': {exc}"
                    )
                    logger.error(observation_output)
                except Exception as exc:
                    # Executor raised an untyped error. Wrap it so the
                    # tool-failure channel is uniform regardless of which
                    # executor implementation is plugged in.
                    wrapped = ToolInvocationError(
                        f"Tool '{action.tool_name}' raised: {exc}",
                        tool_name=action.tool_name,
                        raw_output=str(exc),
                    )
                    observation_output = (
                        f"Error in tool '{wrapped.tool_name}': {wrapped}"
                    )
                    logger.error(observation_output)

                # This creates the 'Observation' message for the LLM to react to in the next step.
                observation_message = Message(
                    role="system",
                    content=f"Observation: {str(observation_output)}"
                )
                turn_messages.append(observation_message)
                
                # Add all messages from this turn to the main memory.
                for msg in turn_messages:
                    self.memory.add_message(msg)

                turn_messages = []
                
                # Clear the user request after the first turn.
                current_request = ""

            # Loop ended without a FinalAnswer. Stash a typed signal so
            # callers that want to route on cause can read self._last_error
            # rather than string-matching the fallback. Behavior of the
            # public return contract is preserved.
            self._degraded = True
            self._last_error = MaxStepsExceeded(
                self.max_steps,
                partial_history=await self.memory.aget_history(),
            )
            logger.warning(str(self._last_error))
            final_response = "Agent stopped after reaching max steps."
            self.memory.add_message(Message(role="assistant", content=final_response))
            return final_response

