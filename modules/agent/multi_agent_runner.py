# modules/agent/multi_agent_runner.py
"""
================================================================================
                    Hierarchical Multi-Agent Orchestrator
================================================================================

**Purpose:**
This module implements an advanced, hierarchical multi-agent collaboration pattern,
often referred to as the "manager-worker" or "dispatcher" model. This pattern is
designed for solving complex problems that require multiple, distinct steps or
areas of expertise that would be difficult for a single agent to handle alone.

**How it Works:**
The system is composed of a central "manager" agent that acts as a project
lead or dispatcher. The manager analyzes a complex task, breaks it down into
smaller, logical sub-tasks, and delegates each sub-task to a specialized
"worker" agent. The workers execute their tasks and report the results back to
the manager, who then synthesizes the information into a final, comprehensive
answer.

This approach mimics how effective human teams operate and leads to more robust
and reliable solutions for complex problems.

**Key Components in this Module:**
1.  **`ManagerPlanner`:** A specialized planner for the manager agent. Its sole
    purpose is to instruct the manager on how to delegate tasks. It uses a
    custom prompt designed to make the LLM think like a dispatcher.

2.  **`HierarchicalAgentRunner`:** The central orchestrator that manages the
    entire workflow. It sits above the manager and the workers, passing tasks
    down and routing results back up, ensuring the collaborative process runs
    smoothly.
"""

import json
import logging
import re
from typing import Dict, List, Any, Union, Tuple

# --- Core Framework Imports ---
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from core.base_agent import BaseAgent
from core.message import Message, Thought, Action, FinalAnswer

# --- Prompt Engineering Imports ---
from core.prompts import (
    PromptBuilder,
    RoleDefinition,
    FormatInstruction,
    History,
    UserRequest,
    Example
)

logger = logging.getLogger(__name__)


# In modules/agent/multi_agent_runner.py

def _create_default_manager_prompt_builder() -> PromptBuilder:
    """
    Creates the default, high-quality prompt builder for the ManagerPlanner.
    This function assembles the prompt from modular PromptItem components.
    """
    builder = PromptBuilder()

    builder.role_definition = RoleDefinition(
        "You are a highly intelligent manager agent. Your primary function is to analyze a complex user request, "
        "break it down into logical sub-tasks, and delegate each sub-task to the most appropriate worker agent from your team.\n"
        "You do NOT perform tasks yourself; you orchestrate the work of others."
    )

    # Add granular format instructions
    builder.format_instructions.extend([
        FormatInstruction(
            "Your response MUST follow this format precisely. This structured format is essential for the system to parse your actions.\n\n"
            "**Thought:** Your detailed reasoning. Describe which step you are on, why you are choosing a specific worker, and what you want them to do.\n"
            "**Action:** A single JSON object specifying your action. This must be one of two types:"
        ),
        FormatInstruction(
            "1. Delegate a task: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"WorkerName\", \"task\": \"The specific instruction for the worker.\"}}"
        ),
        FormatInstruction(
            "2. Provide the final answer: {\"tool_name\": \"final_answer\", \"tool_input\": \"The complete, synthesized answer for the user.\"}"
        ),
        # --- THE FIX: Add a new, dedicated rules section for the manager ---
        FormatInstruction(
            "# --- CRITICAL MANAGER RULES ---\n"
            "1. Your ONLY job is to delegate tasks to workers or provide a final answer once all sub-tasks are complete.\n"
            "2. After you delegate a task, you will receive an 'Observation' with the result from the worker.\n"
            "3. You MUST analyze this new 'Observation' to decide the next step. DO NOT get confused by the empty 'Current Request' on subsequent turns. Your context comes from the 'Observation'.\n"
            "4. If the first sub-task is done, immediately delegate the next sub-task based on the information you just received.\n"
            "5. Once all necessary information has been gathered from workers, synthesize it into a single, complete response and use the 'final_answer' tool."
        )
    ])

    # The example workflow is still excellent and does not need to change.
    builder.examples.append(
        Example(
            "# User Request: Find the current price of gold and calculate how much 10 ounces would cost.\n\n"
            "# Thought: The user has a two-part request. First, I need to find the price of gold. The 'Researcher' is the best worker for this. I will delegate that task first.\n"
            "# Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"Researcher\", \"task\": \"Find the current price of one ounce of gold.\"}}\n\n"
            "# Observation: Result from Researcher: The current price of one ounce of gold is $2,300.\n\n"
            "# Thought: I have the price of gold. Now I need to calculate the cost of 10 ounces. The 'Analyst' worker is the specialist for calculations. I will delegate this task to them.\n"
            "# Action: {\"tool_name\": \"delegate\", \"tool_input\": {\"worker_name\": \"Analyst\", \"task\": \"Calculate 2300 * 10.\"}}\n\n"
            "# Observation: Result from Analyst: The result of '2300 * 10' is 23000.\n\n"
            "# Thought: I have all the necessary information. The price is $2,300 per ounce and the cost for 10 ounces is $23,000. I can now provide the final answer.\n"
            "# Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"Based on a price of $2,300 per ounce, 10 ounces of gold would cost $23,000.\"}"
        )
    )
    return builder


class ManagerPlanner(AbstractPlanner):
    """
    A specialized planner for a manager agent, designed to decompose problems
    and delegate sub-tasks to a team of worker agents.
    
    This planner uses the composable PromptBuilder system, making it more
    flexible and consistent with the rest of the framework. Its primary job is
    to generate the correct "delegate" or "final_answer" action for the
    HierarchicalAgentRunner to process.
    """
    def __init__(self, llm: AbstractChatModel,
                workers: Dict[str, BaseAgent], 
                prompt_builder: PromptBuilder = None):
        """
        Initializes the ManagerPlanner.
        
        Args:
            llm: The language model that will power the manager's reasoning.
            workers: A dictionary of available worker agents. The planner needs this
                     to inform the LLM about the team's capabilities.
            prompt_builder: An optional, pre-configured `PromptBuilder` instance.
                            If None, a default manager prompt is created. This serves
                            as a cloneable template.
        """
        self.llm = llm
        self.workers = workers
        self.prompt_builder = prompt_builder or _create_default_manager_prompt_builder()

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Generates the manager's next thought and action by building a prompt and
        querying the LLM.
        """
        local_builder = self.prompt_builder.clone()
        local_builder.add_worker_dict(self.workers)
        local_builder.history = History(history)
        local_builder.user_request = UserRequest(user_input)
        
        prompt = local_builder.build()
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        
        return self._parse_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Asynchronously generates the manager's next thought and action."""
        return self.plan(history, user_input)

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the LLM's raw text output into structured data objects.
        This method uses a robust regex-based approach to handle common
        LLM formatting variations, such as including markdown.
        """
        try:
            text = response_text.strip()
            
            # This regex finds the JSON block reliably, even with markdown.
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON object found in the response.")

            action_json_str = json_match.group(0)

            # Extract the thought text, which is everything before the JSON block.
            thought_text = text.split(action_json_str)[0]
            thought_text = re.sub(r'\*?\s*Thought\s*\*?:\s*', '', thought_text, flags=re.IGNORECASE).strip()

            action_data = json.loads(action_json_str)
            
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            if not tool_name or tool_input is None:
                raise KeyError("Parsed action JSON is missing 'tool_name' or 'tool_input'.")

            thought = Thought(text=thought_text if thought_text else f"Decided to delegate to: {tool_input.get('worker_name', 'a worker')}")
            
            if tool_name == "final_answer":
                return FinalAnswer(text=str(tool_input))
            
            return thought, Action(tool_name=tool_name, tool_input=tool_input)

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # Fallback for any parsing error.
            logger.warning(
                f"ManagerPlanner could not parse response due to '{e}'. Treating as Final Answer. Response: '{response_text}'"
            )
            return FinalAnswer(text=response_text)


class HierarchicalAgentRunner:
    """
    Orchestrates a team of agents with a central manager and multiple workers.

    This runner manages the entire lifecycle of a complex request, passing it to
    the manager, facilitating the delegation of sub-tasks to workers, and
    returning the final, synthesized result. It is the top-level controller for
    any multi-agent workflow.
    """
    def __init__(self, manager_agent: BaseAgent, workers: Dict[str, BaseAgent], max_steps: int = 15):
        """
        Initializes the HierarchicalAgentRunner.

        Args:
            manager_agent: The agent designated as the manager/dispatcher.
            workers: A dictionary of available worker agents, keyed by name.
            max_steps: The maximum number of turns the manager can take to prevent
                       infinite loops. This is a critical safety guardrail.
        """
        self.manager = manager_agent
        self.workers = workers
        self.max_steps = max_steps
        

    async def arun(self, user_input: str) -> str:
        """
        Runs the hierarchical multi-agent workflow from start to finish.
        This method contains the main orchestration loop.
        """
        logger.info(f"\n--- Running Hierarchical Team for Request: '{user_input}' ---")
        self.manager.memory.add_message(Message(role="user", content=user_input))
        
        current_request = user_input

        # The main orchestration loop for the manager.
        for i in range(self.max_steps):
            logger.info(f"\n--- Manager Turn {i+1}/{self.max_steps} ---")
            
            # 1. MANAGER PLANS based on the full history.
            plan_result = await self.manager.planner.aplan(self.manager.memory.get_history(), current_request)

            # 2. CHECK FOR FINAL ANSWER FROM MANAGER. This is the only valid exit point.
            if isinstance(plan_result, FinalAnswer):
                logger.info(f"Manager has concluded the task with a final answer.")
                return plan_result.text

            # If not a final answer, it must be a Thought and an Action.
            thought, action = plan_result
            self.manager.memory.add_message(Message(role="assistant", content=thought.text))
            logger.info(f"Manager Thought: {thought.text}")

            # 3. MANAGER DELEGATES.
            if action.tool_name == "delegate":
                worker_name = action.tool_input.get("worker_name")
                task = action.tool_input.get("task")
                
                if worker_name in self.workers and task:
                    logger.info(f"Manager Action: Delegating task to '{worker_name}': '{task}'")
                    
                    # 4. WORKER EXECUTES its own full loop to complete the sub-task.
                    worker = self.workers[worker_name]
                    worker_result = await worker.arun(task)
                    
                    # 5. CREATE OBSERVATION for the manager with the worker's result.
                    observation = f"Result from {worker_name}: {worker_result}"
                    logger.info(f"Observation for Manager: {observation}")
                    self.manager.memory.add_message(Message(role="tool", content=observation, name="delegate"))
                else:
                    # Handle cases where the manager hallucinates a worker.
                    error_msg = f"Error: Manager tried to delegate to a non-existent worker '{worker_name}'."
                    logger.error(error_msg)
                    self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
            else:
                # Handle cases where the manager tries an invalid action.
                error_msg = f"Error: Manager attempted an invalid action '{action.tool_name}'. Only 'delegate' is allowed."
                logger.error(error_msg)
                self.manager.memory.add_message(Message(role="tool", content=error_msg, name="delegate"))
            
            # After the first turn, the manager reacts to observations, not the initial request.
            current_request = ""

        # If the loop finishes, the manager has timed out.
        logger.warning("Agent team stopped after reaching max steps.")
        return "The team could not complete the request in the maximum number of steps."
