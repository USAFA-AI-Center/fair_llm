# modules/planning/react_planner.py
import json
from typing import Union, List, Tuple
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from core.interfaces.tools import AbstractToolRegistry
from core.message import Message, Thought, Action, FinalAnswer

# This prompt template is the core of the ReAct (Reason + Act) engine.
# It is a carefully structured set of instructions that guides the language model
# to break down a problem, think step-by-step, and decide when to use tools.
REACT_PROMPT_TEMPLATE = """
# --- Role and Goal ---
You are a reasoning agent. Your purpose is to use a combination of thinking and tool usage to answer a user's request.
You must reason step-by-step to determine the best course of action.

# --- Available Tools ---
You have access to the following tools. Use them when you need information you don't have.
{tool_descriptions}

# --- Output Format ---
Your reasoning process must follow this exact format, with two distinct parts: Thought and Action.

Thought: First, describe your reasoning. Analyze the user's request and the history. Decide if you need a tool or if you can answer directly.
Action: After your thought, provide a single, valid JSON object that specifies your action. This must be one of two choices:
1. Use a tool: {{"tool_name": "name_of_the_tool", "tool_input": "input for the tool"}}
2. Provide the final answer: {{"tool_name": "final_answer", "tool_input": "This is the final answer to the user."}}

# --- Example Workflow ---
# User Request: What is the weather in Paris?
# Thought: The user is asking for the weather. I need to use the 'weather' tool to get this information.
# Action: {{"tool_name": "weather", "tool_input": "Paris, France"}}
#
# (After this, you will receive an Observation with the tool's output.)
#
# Observation: The weather in Paris is 22°C and sunny.
# Thought: I have the weather information. I can now provide the final answer to the user.
# Action: {{"tool_name": "final_answer", "tool_input": "The weather in Paris is 22°C and sunny."}}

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
            tool_registry: The registry containing all available tools for the agent.
        """
        self.llm = llm
        self.tool_registry = tool_registry

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Generates the next thought and action based on the conversation history.

        Args:
            history: A list of previous `Message` objects in the conversation.
            user_input: The most recent input or request from the user.

        Returns:
            - A `FinalAnswer` object if the planner decides the conversation is complete.
            - A tuple containing a `Thought` and an `Action` object if a tool needs
              to be used.
        """
        # Create a formatted string of tool descriptions for the prompt.
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in self.tool_registry.get_all_tools().items()]
        )

        # Populate the master prompt template with the current context.
        prompt = REACT_PROMPT_TEMPLATE.format(
            tool_descriptions=tool_descriptions,
            history="\n".join([f"{msg.role}: {msg.content}" for msg in history]),
            user_input=user_input
        )

        # Call the LLM with the fully constructed prompt.
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        
        return self._parse_response(response_text)

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the LLM's raw text output into structured data objects.

        This method carefully splits the response into the 'Thought' and 'Action'
        parts and deserializes the 'Action' JSON.

        Args:
            response_text: The raw string output from the language model.

        Returns:
            - A `FinalAnswer` object if the model signals the end of the task.
            - A (`Thought`, `Action`) tuple for the next step in the ReAct loop.
            - A `FinalAnswer` with the raw text if parsing fails, as a fallback.
        """
        try:
            # Separate the thought process from the JSON action string.
            thought_text = response_text.split("Action:")[0].replace("Thought:", "").strip()
            action_json_str = response_text.split("Action:")[1].strip()
            
            # Deserialize the JSON part of the action.
            action_data = json.loads(action_json_str)
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            thought = Thought(text=thought_text)
            
            # Check if the action is to provide a final answer.
            if tool_name == "final_answer":
                return FinalAnswer(text=tool_input)
            else:
                action = Action(tool_name=tool_name, tool_input=tool_input)
                return thought, action
                
        except (IndexError, json.JSONDecodeError) as e:
            # If parsing fails (e.g., malformed JSON or unexpected format),
            # we treat the entire response as a direct, final answer.
            # This makes the agent more robust to model errors.
            print(f"Could not parse ReAct response: {e}. Treating as final answer.")
            return FinalAnswer(text=response_text)