# modules/agent/simple_agent.py

from typing import List
import json
from modules.agent.base_agent import BaseAgent
from core.interfaces.llm import AbstractChatModel
from core.interfaces.memory import AbstractMemory
from core.interfaces.planner import AbstractPlanner
from core.interfaces.executor import AbstractToolExecutor
from core.message import Message, Thought, Action, Observation, FinalAnswer

"""
This module contains the `SimpleAgent`, the primary concrete implementation of a
reasoning agent in the FAIR-LLM framework. It is the workhorse that powers most
of the single-agent and worker-agent demos.
"""

class SimpleAgent(BaseAgent):
    """
    An agent that uses a planner (like the ReActPlanner) to reason and act in a
    loop. It connects the "brain" (planner), "hands" (executor), and "memory"
    into a cohesive, operational cycle.
    
    This is a standalone agent capable of solving user requests via multi-step reasoning.

    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10
    ):
        """
        Initializes the SimpleAgent.

        Args:
            llm: The language model that powers the agent's planner.
            planner: The planning component that decides the next action.
            tool_executor: The component that executes tool actions.
            memory: The memory system for storing conversation history.
            max_steps: The maximum number of steps in the reasoning loop to
                       prevent infinite execution.
        """
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps
        # This custom attribute can be set to give role-specific context,
        # especially useful in multi-agent scenarios.
        self.role_description: str = "A helpful AI assistant."


    async def arun(self, user_input: str) -> str:
        """
        Runs the agent's main reasoning loop (e.g., ReAct cycle).

        This method orchestrates the agent's entire process:
        1. It receives user input and adds it to memory.
        2. It enters a loop where it:
           a. **Plans**: Calls the planner to generate a thought and an action.
           b. **Acts**: Executes the action using the tool executor.
           c. **Observes**: Takes the result of the action as an observation.
        3. It adds the results of each step to memory to inform the next step.
        4. The loop continues until the planner returns a `FinalAnswer` or the
           max step limit is reached.

        Args:
            user_input: The input or query from the user.

        Returns:
            The agent's final response as a string.
        """
        # Add the initial user message to the agent's working memory.
        self.memory.add_message(Message(role="user", content=user_input))
        
        for step in range(self.max_steps):
            print(f"--- Step {step + 1}/{self.max_steps} ---")
            
            # Get the current conversation history from memory.
            history = self.memory.get_history()
            
            # --- 1. PLAN ---
            # The planner uses the history to decide the next thought and action.
            plan_result = self.planner.plan(history, user_input)

            # --- Check if the planner signaled completion with a FinalAnswer ---
            if isinstance(plan_result, FinalAnswer):
                # Log what the LLM provided as its final thought
                print(f"Thought: {plan_result.text}")
                print("Action: Final Answer")

                # --- PATCH: Handle special case where the LLM mistakenly returns a JSON tool call
                #            inside a FinalAnswer instead of returning it as a proper Action.

                try:
                    # Attempt to parse the FinalAnswer string as JSON.
                    # This might happen if the LLM used: {"tool_name": "safe_calculator", "tool_input": "..." }
                    action_data = json.loads(plan_result.text)

                    # If the JSON contains tool call structure AND it's NOT a final_answer
                    if (
                        "tool_name" in action_data and
                        "tool_input" in action_data and
                        action_data["tool_name"] != "final_answer"
                    ):
                        # Log that we’ve detected and will handle an embedded tool call
                        print(f"Detected tool call embedded in FinalAnswer: executing...")

                        # Execute the tool manually using the executor
                        result = self.tool_executor.execute(
                            action_data["tool_name"],
                            action_data["tool_input"]
                        )

                        # Store the tool output in memory, just like normal tool output
                        self.memory.add_message(Message(role="assistant", content=result))

                        # Return the computed result as the true final answer
                        return result

                except Exception:
                    # If parsing fails (e.g., malformed JSON or tool execution fails), ignore and continue.
                    # This ensures robustness — the fallback behavior still returns the LLM's final answer.
                    pass

                # --- Default handling for regular FinalAnswer ---
                # If the result is not an embedded tool call, treat it as a plain final response
                self.memory.add_message(Message(role="assistant", content=plan_result.text))
                return plan_result.text

            # Otherwise, we have a thought and an action to perform.
            try:
                thought, action = plan_result
                print(f"Thought: {thought.text}")
                print(f"Action: Using tool '{action.tool_name}' with input '{action.tool_input}'")
            except Exception as exec_err:
                observation = f"Tool execution failed: {exec_err}"
                print(observation)
            
            # Log the thought process to memory.
            self.memory.add_message(Message(role="assistant", content=thought.text))


            try:
                # --- 2. ACT ---
                # Execute the planned action using the tool executor.
                observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
                
                # --- 3. OBSERVE ---
                # The result of the action is the observation.
                print(f"Observation: {observation_output}")
            except Exception as exec_err:
                observation = f"Tool execution failed: {exec_err}"
                print(observation)

            # Add the tool's output to memory to inform the next planning step.
            self.memory.add_message(
                Message(role="tool", content=observation_output, name=action.tool_name))

        # If the loop finishes without a FinalAnswer, return a timeout message.
        final_response = "Agent stopped after reaching max steps."
        self.memory.add_message(Message(role="assistant", content=final_response))
        return final_response
