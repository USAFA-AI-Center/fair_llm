# agent/multi_agent_runner.py

import json
from typing import Dict, List, Any, Union, Tuple
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from .base_agent import BaseAgent
from core.message import Message, Thought, Action, FinalAnswer

"""
This module implements an advanced, hierarchical multi-agent collaboration pattern.
This pattern is designed for solving complex problems that require multiple,
distinct steps or areas of expertise.

It consists of two main components:
1.  ManagerPlanner: A specialized planner for a "manager" agent that instructs it
    to delegate tasks to a team of "worker" agents.
2.  HierarchicalAgentRunner: The central orchestrator that manages the workflow
    between the manager and the workers, passing tasks down and results back up.
"""

class ManagerPlanner(AbstractPlanner):
    """
    A specialized planner for a manager agent, designed to decompose problems
    and delegate sub-tasks to a team of worker agents.

    Its core logic is embedded in the DELEGATION_PROMPT_TEMPLATE, which guides
    the LLM to think like a dispatcher rather than a direct problem-solver. This
    is a key example of "prompt engineering" to define an agent's role.
    """

    # This prompt is the instruction set for the Manager agent's brain. It is
    # a detailed "meta-program" that defines the agent's behavior.
    DELEGATION_PROMPT_TEMPLATE = """
# --- Role and Goal ---
You are a highly intelligent manager agent. Your primary function is to analyze a complex user request,
break it down into logical sub-tasks, and delegate each sub-task to the most appropriate worker agent from your team.
You do NOT perform tasks yourself; you orchestrate the work of others.

# --- Available Workers ---
You have the following worker agents on your team. Each has a specific role and set of tools:
{worker_descriptions}

# --- Your Workflow ---
1.  **Analyze**: Carefully examine the user's request and the conversation history.
2.  **Decompose**: Break the request into a sequence of smaller, independent steps.
3.  **Delegate**: For each step, identify the best worker for the job and delegate the task to them using the 'delegate' tool.
4.  **Synthesize**: Once all workers have reported back with their results (Observations), synthesize their findings into a single, comprehensive final answer for the user.

# --- Required Output Format ---
Your response MUST follow this format precisely. This structured format is essential for the system to parse your actions.

Thought: Your detailed reasoning. Describe which step you are on, why you are choosing a specific worker, and what you want them to do.
Action: A single JSON object specifying your action. This must be one of two types:
    1. Delegate a task: {{"tool_name": "delegate", "tool_input": {{"worker_name": "WorkerName", "task": "The specific instruction for the worker."}}}}
    2. Provide the final answer: {{"tool_name": "final_answer", "tool_input": "The complete, synthesized answer for the user."}}

# --- Conversation History ---
{history}

# --- Current Request ---
User's Request: {user_input}

# --- Your Response ---
Your turn:
"""
    
    def __init__(self, llm: AbstractChatModel, workers: Dict[str, BaseAgent]):
        """
        Initializes the ManagerPlanner.

        Args:
            llm: The language model that will power the manager's reasoning.
            workers: A dictionary of available worker agents, where keys are worker
                     names and values are the agent objects. This is used to
                     inform the manager of its team's capabilities.
        """
        self.llm = llm
        self.workers = workers

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Synchronously generates the manager's next thought and action.

        Args:
            history: The conversation history, including results from previous worker tasks.
            user_input: The original user request.

        Returns:
            - A `FinalAnswer` object if the manager has a complete answer.
            - A (`Thought`, `Action`) tuple if the manager is delegating a task.
        """
        # Create descriptions of each worker to insert into the prompt's "Available Workers" section.
        worker_descriptions = "\n".join(
            [f"- {name}: {worker.role_description}" for name, worker in self.workers.items()]
        )
        # Populate the prompt with all the necessary context.
        prompt = self.DELEGATION_PROMPT_TEMPLATE.format(
            worker_descriptions=worker_descriptions,
            history="\n".join([f"{msg.role}: {msg.content}" for msg in history]),
            user_input=user_input
        )
        # Call the LLM to get the manager's decision.
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        return self._parse_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Asynchronously generates the manager's next thought and action.
        For this implementation, it wraps the synchronous `plan` method.
        """
        return self.plan(history, user_input)

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the LLM's raw text output into structured data objects. This is a
        critical step to convert the model's natural language output into
        machine-executable actions.
        """
        try:
            thought_text = response_text.split("Action:")[0].replace("Thought:", "").strip()
            action_json_str = response_text.split("Action:")[1].strip()
            action_data = json.loads(action_json_str)
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            thought = Thought(text=thought_text)
            
            if tool_name == "final_answer":
                return FinalAnswer(text=tool_input)
            else:
                return thought, Action(tool_name=tool_name, tool_input=tool_input)
        except Exception as e:
            # If the LLM output doesn't follow the format perfectly, we treat
            # it as a final answer to avoid crashing the system.
            print(f"ManagerPlanner could not parse response: {e}. Treating as Final Answer.")
            return FinalAnswer(text=response_text)


class HierarchicalAgentRunner:
    """
    Orchestrates a team of agents with a central manager and multiple workers.

    This runner manages the entire lifecycle of a complex request, passing it to
    the manager, facilitating the delegation of sub-tasks to workers, and
    returning the final, synthesized result.
    """
    
    def __init__(self, manager_agent: BaseAgent, workers: Dict[str, BaseAgent], max_steps: int = 15):
        """
        Initializes the HierarchicalAgentRunner.

        Args:
            manager_agent: The agent designated as the manager/dispatcher.
            workers: A dictionary of available worker agents.
            max_steps: The maximum number of turns the manager can take to prevent
                       infinite loops.
        """
        self.manager = manager_agent
        self.workers = workers
        self.max_steps = max_steps
        
    async def arun(self, user_input: str) -> str:
        """
        Runs the hierarchical multi-agent workflow from start to finish.

        Args:
            user_input: The initial, complex request from the user.

        Returns:
            A string containing the final answer from the manager agent.
        """
        print(f"\n--- Running Hierarchical Team for Request: '{user_input}' ---")
        self.manager.memory.add_message(Message(role="user", content=user_input))

        # The main orchestration loop.
        for i in range(self.max_steps):
            print(f"\n--- Manager Turn {i+1}/{self.max_steps} ---")
            history = self.manager.memory.get_history()
            
            # 1. MANAGER PLANS: The manager analyzes the full history to decide the next step.
            plan_result = await self.manager.planner.aplan(history, user_input)

            # If the manager provides a final answer, the job is done.
            if isinstance(plan_result, FinalAnswer):
                print(f"Manager Thought: {plan_result.text}")
                print("Manager Action: Final Answer")
                return plan_result.text

            # The planner returns a thought and an action (delegation).
            thought, action = plan_result
            self.manager.memory.add_message(Message(role="assistant", content=thought.text))
            print(f"Manager Thought: {thought.text}")

            # 2. MANAGER ACTS: The only valid action for the manager is 'delegate'.
            if action.tool_name == "delegate":
                worker_name = action.tool_input.get("worker_name")
                task = action.tool_input.get("task")
                
                if worker_name in self.workers:
                    print(f"Manager Action: Delegating task to '{worker_name}': '{task}'")
                    
                    # 3. WORKER EXECUTES: The selected worker runs its own internal
                    #    ReAct loop to complete the sub-task.
                    worker = self.workers[worker_name]
                    worker_result = await worker.arun(task)
                    
                    # 4. OBSERVATION: The worker's result is passed back to the
                    #    manager's memory as an observation to inform the next step.
                    print(f"Observation (from {worker_name}): {worker_result}")
                    self.manager.memory.add_message(
                        Message(role="tool", content=f"Result from {worker_name}: {worker_result}", name="delegate")
                    )
                else:
                    # Handle cases where the manager hallucinates a non-existent worker.
                    error_msg = f"Error: Manager tried to delegate to a non-existent worker '{worker_name}'."
                    print(error_msg)
                    self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
            else:
                # Handle cases where the manager tries to do something other than delegate.
                error_msg = f"Error: Manager attempted an invalid action '{action.tool_name}'. Only 'delegate' is allowed."
                print(error_msg)
                self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))

        return "Team could not complete the request in the maximum number of steps."