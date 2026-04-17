# fairlib.modules.agent/simple_agent.py

"""
================================================================================
                        The Simple Agent Module
================================================================================

**Purpose:**
This module contains the `SimpleAgent`, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the fairlib.core.workhorse that powers
most single-agent and worker-agent systems.

**How it Works:**
The `SimpleAgent` orchestrates the fundamental "cognitive cycle" of an AI agent.
It connects the "brain" (the Planner), the "hands" (the Tool Executor), and the
"memory" into a cohesive loop, allowing the agent to perform multi-step reasoning
to solve problems. This loop is commonly known as the ReAct (Reason + Act) pattern.
"""

import json
import logging
from typing import List, Optional

from fairlib.core.base_agent import BaseAgent
from fairlib.core.interfaces.executor import AbstractToolExecutor
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.memory import AbstractMemory
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import Action, FinalAnswer, Message, Thought
from fairlib.modules.planning.react_planner import PlannerParseError
from fairlib.core.prompts import AgentCapability

# this kinda violates a pure, abstract design - I'll need to fix this later.
from fairlib.modules.planning.react_planner import ReActPlanner, SimpleReActPlanner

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
        self._last_run_trace: List[dict] = []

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

            self._last_run_trace = []

            turn_messages: List[Message] = [Message(role="user", content=user_input)]
            current_request = user_input

            _consecutive_parse_failures = 0

            for step in range(self.max_steps):
                logger.info(f"--- Step {step + 1}/{self.max_steps} ---")

                history = await self.memory.aget_history()

                # The planner generates a plan based on the history.
                try:
                    plan_result = await self.planner.aplan(history, current_request)
                    _consecutive_parse_failures = 0
                except PlannerParseError:
                    _consecutive_parse_failures += 1
                    # Capture whatever reasoning we can recover so the trace
                    # reflects every turn — including the ones we retry past.
                    retry_parse_error = getattr(
                        self.planner, "last_parse_error", None
                    )
                    retry_entry: dict = {
                        "step": step + 1,
                        "is_final_answer": False,
                        "parse_error_retry": True,
                    }
                    if retry_parse_error:
                        retry_entry["parse_error"] = retry_parse_error
                        recovered_thought = retry_parse_error.get("raw_thought")
                        if recovered_thought:
                            retry_entry["thought"] = recovered_thought
                            retry_entry["thought_recovered"] = True
                    self._last_run_trace.append(retry_entry)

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
                                "try again."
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
                        fallback = (
                            "I'm having difficulty processing this right now. "
                            "Could you try rephrasing your question or "
                            "breaking it into smaller parts?"
                        )
                        self.memory.add_message(
                            Message(role="assistant", content=fallback)
                        )
                        return fallback

                parse_error = getattr(self.planner, "last_parse_error", None)

                if isinstance(plan_result, FinalAnswer):
                    final_answer_text = plan_result.text
                    logger.info(f"Thought: {final_answer_text}")
                    logger.info("Action: Final Answer")
                    trace_entry = {
                        "step": step + 1,
                        "is_final_answer": True,
                        "text": final_answer_text,
                    }
                    if parse_error:
                        trace_entry["parse_error"] = parse_error
                        # Surface the recovered Thought so the trace still
                        # shows the agent's reasoning on parse-failure turns.
                        recovered_thought = parse_error.get("raw_thought")
                        if recovered_thought:
                            trace_entry["thought"] = recovered_thought
                            trace_entry["thought_recovered"] = True
                    self._last_run_trace.append(trace_entry)
                    turn_messages.append(Message(role="assistant", content=final_answer_text))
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
                
                assistant_response_content = ""
                
                # --- Create a history message that matches the specific  planner's format ---

                # NOTE: This is a sort of fudge for now, need a better way of handling
                #       specific planner needs or requirements - the agent should not have to care.       
                if isinstance(self.planner, SimpleReActPlanner):
                    # Simple planner expects a plain text key-value format in history.             
                    assistant_response_content = (
                        f"Thought: {thought.text}\n"
                        f"Action:\n"
                        f"tool_name: {action.tool_name}\n"
                        f"tool_input: {action.tool_input}"
                    )
                else: # Default to the JSON format for the standard ReActPlanner
                    assistant_response_content = json.dumps(
                        {
                            "thought": thought.text,
                            "action": {
                                "tool_name": action.tool_name,
                                "tool_input": action.tool_input,
                            },
                        },
                        indent=4
                    )
                
                # Append the full, (correcly formatted) content to the history for this turn.
                turn_messages.append(Message(role="assistant", content=assistant_response_content))

                try:
                    # Use async execution if available (for MCP tools, etc.)
                    if hasattr(self.tool_executor, 'aexecute'):
                        observation_output = await self.tool_executor.aexecute(action.tool_name, action.tool_input)
                    else:
                        observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
                    logger.info(f"Observation: {observation_output}")
                except Exception as e:
                    observation_output = f"Error: {e}"
                    logger.error(observation_output)

                trace_entry = {
                    "step": step + 1,
                    "thought": thought.text,
                    "tool": action.tool_name,
                    "tool_input": action.tool_input,
                    "observation": str(observation_output)[:2000],
                    "is_final_answer": False,
                }
                if parse_error:
                    trace_entry["parse_error"] = parse_error
                self._last_run_trace.append(trace_entry)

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

            final_response = "Agent stopped after reaching max steps."
            self._last_run_trace.append({
                "step": self.max_steps,
                "is_final_answer": True,
                "text": final_response,
                "max_steps_reached": True,
            })
            self.memory.add_message(Message(role="assistant", content=final_response))
            return final_response

