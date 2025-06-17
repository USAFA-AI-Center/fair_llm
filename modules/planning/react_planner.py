# modules/planning/react_planner.py
import json
from typing import Union, List, Tuple
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from modules.action.tools.base import AbstractToolRegistry
from core.message import Message, Thought, Action, FinalAnswer

"""
This module contains the ReActPlanner, a key component that serves as the
primary reasoning engine for an autonomous agent. It implements the popular
ReAct (Reason + Act) design pattern.
"""


# The REACT_PROMPT_TEMPLATE is the most critical piece of this planner. It is a
# carefully engineered set of instructions that guides a large language model
# to follow a specific, structured reasoning process. This is a form of
# "prompt engineering" used to program the agent's behavior.
REACT_PROMPT_TEMPLATE = """
# --- Role and Goal ---
You are a reasoning agent. Your purpose is to use a combination of thinking and tool usage to answer a user's request.
You must reason step-by-step to determine the best course of action.

# --- Available Tools ---
You have access to the following tools. Use them when you need information you don't have, or to perform a specific action.
{tool_descriptions}

# --- Output Format ---
Your reasoning process must follow this exact format, with two distinct parts: Thought and Action.
This structure is non-negotiable and is how the system understands your decisions.

Thought: First, describe your reasoning. Analyze the user's request and the history. Decide if you need a tool or if you can answer directly. Explain your plan.
Action: After your thought, provide a single, valid JSON object that specifies your action. This must be one of two choices:
1. Use a tool: {{"tool_name": "name_of_the_tool", "tool_input": "the specific input for the tool"}}
2. Provide the final answer: {{"tool_name": "final_answer", "tool_input": "This is the final, complete answer to the user."}}

# --- Example Workflow ---
# User Request: What is the weather in Paris and what is 5 * 12?
#
# Thought: The user has two requests. I need to find the weather and do a calculation. I will start with the weather tool.
# Action: {{"tool_name": "weather", "tool_input": "Paris, France"}}
#
# (The system will execute this and provide you an Observation.)
#
# Observation: The weather in Paris is 22°C and sunny.
#
# Thought: I have the weather. Now I need to solve the math problem. I will use the calculator tool.
# Action: {{"tool_name": "safe_calculator", "tool_input": "5 * 12"}}
#
# (The system provides the next Observation.)
#
# Observation: The result of '5 * 12' is 60.
#
# Thought: I have all the information I need to answer the user's request completely. I will now provide the final answer.
# Action: {{"tool_name": "final_answer", "tool_input": "The weather in Paris is 22°C and sunny, and 5 * 12 is 60."}}


# --- Conversation History ---
Here is the conversation history so far:
{history}

# --- Current Request ---
User's Request: {user_input}

# --- Your Response ---
Your turn:
"""

class ReActPlanner(AbstractPlanner):
    """
    A planner that implements the ReAct (Reason + Act) logic, acting as the
    agent's primary reasoning engine.

    This planner constructs a detailed prompt to guide a language model,
    instructing it to generate a 'Thought' (its reasoning) followed by an
    'Action' (a tool call or a final answer) in a structured JSON format.
    """
    def __init__(self, llm: AbstractChatModel, tool_registry: AbstractToolRegistry):
        """
        Initializes the ReActPlanner.

        Args:
            llm: The language model to be used for generating thoughts and actions.
            tool_registry: The registry containing all available tools for the agent,
                           so the planner can inform the LLM of its capabilities.
        """
        self.llm = llm
        self.tool_registry = tool_registry

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Synchronously generates the next thought and action based on the conversation history.

        Args:
            history: A list of previous `Message` objects in the conversation.
            user_input: The most recent input or request from the user.

        Returns:
            - A `FinalAnswer` object if the planner decides the conversation is complete.
            - A tuple containing a `Thought` and an `Action` object if a tool needs
              to be used.
        """
        # Create a formatted string of tool descriptions for the prompt's "Available Tools" section.
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in self.tool_registry.get_all_tools().items()]
        )

        # Populate the master prompt template with all the current contextual information.
        prompt = REACT_PROMPT_TEMPLATE.format(
            tool_descriptions=tool_descriptions,
            history="\n".join([f"{msg.role}: {msg.content}" for msg in history]),
            user_input=user_input
        )

        # Call the LLM with the fully constructed prompt.
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        
        # Parse the structured response from the LLM.
        return self._parse_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Asynchronously generates the next thought and action.

        For this implementation, it wraps the synchronous `plan` method. A true
        async implementation would use an async-native LLM call (`llm.ainvoke`).
        """
        # This implementation can be enhanced to use `await self.llm.ainvoke(...)`
        # for true non-blocking I/O if the underlying LLM adapter supports it robustly.
        return self.plan(history, user_input)


    def _parse_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the LLM's raw text output into structured data objects.

        This method is critical for making the agent robust. It carefully splits
        the response into the 'Thought' and 'Action' parts and deserializes the
        'Action' JSON. If the LLM fails to follow the format exactly, the
        `except` block acts as a fallback, preventing a crash.

        Args:
            response_text: The raw string output from the language model.

        Returns:
            - A `FinalAnswer` object if the model signals the end of the task.
            - A (`Thought`, `Action`) tuple for the next step in the ReAct loop.
            - A `FinalAnswer` with the raw text if parsing fails.
        """
        try:
            # Separate the natural language thought process from the machine-readable JSON action.
            thought_text = response_text.split("Action:")[0].replace("Thought:", "").strip()
            action_json_str = response_text.split("Action:")[1].strip()
            
            # Deserialize the JSON part of the action.
            action_data = json.loads(action_json_str)
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            thought = Thought(text=thought_text)
            
            # Check if the model has decided to provide the final answer.
            if tool_name == "final_answer":
                return FinalAnswer(text=tool_input)
            else:
                # If not, package the thought and action for the agent to execute.
                action = Action(tool_name=tool_name, tool_input=tool_input)
                return thought, action
                
        except (IndexError, json.JSONDecodeError) as e:
            # Fallback mechanism: If parsing fails (e.g., malformed JSON or
            # unexpected format from the LLM), we assume the entire response is
            # a direct, final answer. This makes the agent more resilient.
            print(f"Could not parse ReAct response: {e}. Treating as final answer.")
            return FinalAnswer(text=response_text)

