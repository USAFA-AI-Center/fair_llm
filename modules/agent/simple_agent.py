# modules/agent/simple_agent.py

from typing import List
from agent.base_agent import BaseAgent
from core.interfaces.llm import AbstractChatModel
from core.interfaces.memory import AbstractMemory
from core.interfaces.planner import AbstractPlanner
from core.interfaces.executor import AbstractToolExecutor
from core.message import Message, Thought, Action, Observation, FinalAnswer

class SimpleAgent(BaseAgent):
    """
    An agent that uses the ReAct planner to reason and act.
    """
    def __init__(
        self,
        llm: AbstractChatModel,
        planner: AbstractPlanner,
        tool_executor: AbstractToolExecutor,
        memory: AbstractMemory,
        max_steps: int = 10
    ):
        self.llm = llm
        self.planner = planner
        self.tool_executor = tool_executor
        self.memory = memory
        self.max_steps = max_steps

    async def arun(self, user_input: str) -> str:
        """
        Runs the agent's ReAct loop.
        """
        self.memory.add_message(Message(role="user", content=user_input))
        
        for step in range(self.max_steps):
            print(f"--- Step {step+1}/{self.max_steps} ---")
            
            history = self.memory.get_history()
            
            # 1. Plan
            plan_result = self.planner.plan(history, user_input)

            if isinstance(plan_result, FinalAnswer):
                print(f"Thought: {plan_result.text}")
                print("Action: Final Answer")
                self.memory.add_message(Message(role="assistant", content=plan_result.text))
                return plan_result.text

            thought, action = plan_result
            print(f"Thought: {thought.text}")
            print(f"Action: Using tool '{action.tool_name}' with input '{action.tool_input}'")
            self.memory.add_message(Message(role="assistant", content=thought.text))

            # 2. Act
            observation_output = self.tool_executor.execute(action.tool_name, action.tool_input)
            observation = Observation(tool_name=action.tool_name, tool_output=observation_output)
            print(f"Observation: {observation.tool_output}")

            # 3. Add Observation to memory
            self.memory.add_message(Message(role="tool", content=f"Tool {action.tool_name} returned: {observation.tool_output}"))

        final_response = "Agent stopped after reaching max steps."
        self.memory.add_message(Message(role="assistant", content=final_response))
        return final_response