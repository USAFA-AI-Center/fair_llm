# modules/agent/simple_agent.py
"""
================================================================================
                        The Simple Agent Module
================================================================================

**Purpose:**
This module contains the `SimpleAgent`, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the core workhorse that powers
most single-agent and worker-agent systems.

**How it Works:**
The `SimpleAgent` orchestrates the fundamental "cognitive cycle" of an AI agent.
It connects the "brain" (the Planner), the "hands" (the Tool Executor), and the
"memory" into a cohesive loop, allowing the agent to perform multi-step reasoning
to solve problems. This loop is commonly known as the ReAct (Reason + Act) pattern.

This file is heavily commented to serve as a clear guide for developers who are
new to the agentic programming paradigm. Understanding this loop is the key to
understanding how AI agents "think" and operate within this framework.
"""

from typing import List
import json
from core.base_agent import BaseAgent
from core.interfaces.llm import AbstractChatModel
from core.interfaces.memory import AbstractMemory
from core.interfaces.planner import AbstractPlanner
from core.interfaces.executor import AbstractToolExecutor
from core.message import Message, Thought, Action, Observation, FinalAnswer


class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner (like the ReActPlanner) to reason and act in a
    loop. It connects all the core components into a functional, operational cycle.

    This class is designed to be a standalone agent capable of solving user
    requests that may require multiple steps of thought and tool use.
    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10,
        stateless: bool = False 
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner. This is
                 the agent's source of intelligence.
            planner: The planning component that decides the next action. This
                     is the agent's "brain" or reasoning engine.
            tool_executor: The component that executes tool actions. These are
                           the agent's "hands" to interact with the world.
            memory: The memory system for storing conversation history, providing
                    the agent with context.
            max_steps: The maximum number of steps in the reasoning loop to
                       prevent infinite execution. This is a critical guardrail.
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        self.stateless = stateless 
        # This custom attribute can be set to give role-specific context,
        # which is especially useful in multi-agent scenarios.
        self.role_description: str = "A helpful AI assistant."


    async def arun(self, user_input: str) -> str:
        """
        Runs the agent's main reasoning loop (the ReAct cycle).

        This method orchestrates the agent's entire process:
        1.  It receives user input and adds it to memory.
        2.  It enters a loop where, for a maximum of `max_steps`:
            a. **PLAN**: It calls the planner to generate a `Thought` and an `Action`.
            b. **ACT**: It executes the `Action` using the tool executor.
            c. **OBSERVE**: It takes the result of the action as an `Observation`.
        3.  It adds the results of each step to memory to inform the next step.
        4.  The loop continues until the planner returns a `FinalAnswer` or the
            step limit is reached.

        Args:
            user_input: The input or query from the user that kicks off the task.

        Returns:
            The agent's final response as a string.
        """

        # --- Conditionally clear memory for stateless agent ---
        if self.stateless:
            self.memory.clear()

        # Add the initial user message to the agent's working memory. This provides
        # the starting context for the reasoning loop.
        self.memory.add_message(Message(role="user", content=user_input))
        
        # This variable holds the user's request. We will clear it after the
        # first loop to prevent the agent from getting stuck re-evaluating the
        # same initial request. This is a crucial fix for multi-step tasks.
        current_request = user_input
        
        # Start the main reasoning loop. This loop is the core of the agent's "life".
        for step in range(self.max_steps):
            print(f"--- Step {step + 1}/{self.max_steps} ---")
            
            # Get the full conversation history from memory for the planner.
            history = self.memory.get_history()
            
            # --- 1. PLAN ---
            # The planner uses the history and the current request to decide what to do next.
            # On subsequent loops, `current_request` will be empty, forcing the
            # planner to react to the latest observation from a tool.
            plan_result = self.planner.plan(history, current_request)

            # --- Check if the planner has finished the task ---
            if isinstance(plan_result, FinalAnswer):
                # The planner has determined it can provide a final answer.
                final_answer_text = plan_result.text
                print(f"Thought: {final_answer_text}")
                print("Action: Final Answer")
                
                # --- ROBUSTNESS PATCH ---
                # Sometimes, an LLM might mistakenly return a JSON tool call inside a
                # FinalAnswer object. This block checks for that edge case and
                # executes the tool if necessary, making the agent more resilient.
                try:
                    action_data = json.loads(final_answer_text)
                    if "tool_name" in action_data and action_data.get("tool_name") != "final_answer":
                        print(f"Info: Detected tool call embedded in FinalAnswer. Executing...")
                        # Execute the embedded tool call.
                        final_answer_text = self.tool_executor.execute(
                            action_data["tool_name"],
                            action_data["tool_input"]
                        )
                except (json.JSONDecodeError, TypeError):
                    # This is the expected case: the FinalAnswer is just plain text.
                    pass

                # Store the definitive final answer in memory and return it.
                self.memory.add_message(Message(role="assistant", content=final_answer_text))
                return final_answer_text

            # If we are here, the planner has returned a (Thought, Action) pair.
            try:
                thought, action = plan_result
                print(f"Thought: {thought.text}")
                print(f"Action: Using tool '{action.tool_name}' with input '{action.tool_input}'")
            except (ValueError, TypeError):
                # Handle cases where the planner returns an unexpected format.
                error_message = "Error: The planner returned a malformed response. Ending task."
                print(error_message)
                return error_message
            
            # Log the agent's thought process to memory.
            self.memory.add_message(Message(role="assistant", content=thought.text))

            # --- 2. ACT & 3. OBSERVE ---
            # Execute the planned action and get the result (the observation).
            # Wrap this in a try-except block to handle tool execution errors gracefully.
            try:
                observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
                print(f"Observation: {observation_output}")
            except Exception as e:
                # If the tool fails, create an error observation to inform the agent.
                observation_output = f"Error executing tool '{action.tool_name}': {e}"
                print(observation_output)

            # Add the tool's output to memory. This is critical for the agent to
            # know the result of its action in the next planning step.
            self.memory.add_message(
                Message(role="tool", content=str(observation_output), name=action.tool_name))
            
            # *** CRITICAL BUG FIX ***
            # After the first step, we clear the `current_request`. This forces the
            # planner in the next loop to react to the new `Observation` we just
            # added to memory, rather than re-processing the original user input.
            current_request = ""

        # If the loop finishes without a FinalAnswer, it means the agent has
        # timed out. Return a clear message.
        final_response = "Agent stopped after reaching max steps."
        self.memory.add_message(Message(role="assistant", content=final_response))
        return final_response

