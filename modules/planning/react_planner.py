# modules/planning/react_planner.py
"""
================================================================================
                        ReAct Planner Module
================================================================================

**Purpose:**
This module provides the "brain" for an agent, containing the logic for how it
reasons and decides what to do next. It implements the ReAct (Reason + Act)
design pattern, which is a powerful technique for enabling language models to
solve complex problems by thinking step-by-step and using tools.

**Two Planners for Different Needs:**
This module contains two distinct planner classes to accommodate the wide range
of language models available:

1.  **`ReActPlanner` (for powerful models):**
    -   Uses a sophisticated prompt that requires the LLM to output its
        decision as a structured JSON object.
    -   **Best For:** High-end models like GPT-4, Claude 3 Opus, or other large,
        instruction-following models that reliably adhere to complex formatting
        rules.
    -   **Advantage:** The JSON format is highly reliable and less prone to
        parsing errors when the model supports it well.

2.  **`SimpleReActPlanner` (for smaller/local models):**
    -   Uses a simplified prompt that asks the LLM for a basic key-value
        pair format instead of strict JSON.
    -   **Best For:** Smaller, open-source models (e.g., Llama 3 8B, Mistral 7B)
        that may struggle with generating perfect JSON.
    -   **Advantage:** The flexible parsing logic is much more tolerant of minor
        formatting mistakes, making it more reliable with less capable models.

**Architectural Note:**
These planners use the `PromptBuilder` from `core/prompts.py` to
construct their prompts dynamically. This is a more robust and flexible approach
than using static, hardcoded template strings.
"""

import json
import re
import logging
from typing import Union, List, Tuple
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from core.interfaces.tools import AbstractToolRegistry
from core.message import Message, Thought, Action, FinalAnswer
from core.prompts import (
    PromptBuilder, RoleDefinition, ToolInstructions, FormatInstructions,
    Examples, History, UserRequest
)

logger = logging.getLogger(__name__)

# --- Helper functions to create default prompts ---
def _create_default_json_builder() -> PromptBuilder:
    """Creates the default, high-quality prompt builder for powerful, JSON-based models."""
    return (
        PromptBuilder()
        .add_component(RoleDefinition(
            "You are a reasoning agent. Your purpose is to use a combination of thinking and tool usage to answer a user's request.\n"
            "You must reason step-by-step to determine the best course of action. If a user's request requires multiple steps or tools, you must break it down and execute them sequentially."
        ))
        .add_component(ToolInstructions())
        .add_component(FormatInstructions(
            "Your reasoning process must follow this exact format, with two distinct parts: Thought and Action.\n"
            "This structure is non-negotiable.\n\n"
            "**Thought:** Describe your reasoning. Analyze the user's request. If it requires multiple steps, identify the first step. Explain your plan.\n"
            "**Action:** After your thought, provide a single, valid JSON object that specifies your action. This must be one of two choices:\n"
            "1. Use a tool: {\"tool_name\": \"name_of_the_tool\", \"tool_input\": \"the specific input for the tool\"}\n"
            "2. Provide the final answer: {\"tool_name\": \"final_answer\", \"tool_input\": \"This is the final, complete answer to the user.\"}\n\n"
            "# --- CRITICAL REASONING RULES ---\n"
            "1. If the latest 'Observation' in the history contains the complete information needed to answer the user's request, you MUST use the 'final_answer' tool and echo back the completed information in the Observation.\n"
            "2. If the user's request has multiple parts (e.g., 'do X and then do Y'), complete the first part, get the observation, and then begin the second part in your next thought.\n\n"
            "# --- JSON FORMATTING RULES ---\n"
            "1. ALWAYS use double quotes for all keys and string values.\n"
            "2. DO NOT use Markdown formatting like ```json in your response."
        ))
        .add_component(Examples(
            "# User Request: What is the weather in Paris and what is 5 * 12?\n"
            "#\n"
            "# Thought: The user has two requests. I need to find the weather and do a calculation. I will start with the weather tool first.\n"
            "# Action: {\"tool_name\": \"weather\", \"tool_input\": \"Paris, France\"}\n"
            "#\n"
            "# Observation: The weather in Paris is 22°C and sunny.\n"
            "#\n"
            "# Thought: I have the weather. Now I need to solve the second part of the request, which is the math problem. I will use the calculator tool.\n"
            "# Action: {\"tool_name\": \"safe_calculator\", \"tool_input\": \"5 * 12\"}\n"
            "#\n"
            "# Observation: The result of '5 * 12' is 60.\n"
            "#\n"
            "# Thought: I have successfully completed both parts of the user's request. I will now combine the results into a final answer.\n"
            "# Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"The weather in Paris is 22°C and sunny, and 5 * 12 is 60.\"}"
        ))
        .add_component(History())
        .add_component(UserRequest())
    )

def _create_default_simple_kv_builder() -> PromptBuilder:
    """Creates the default prompt builder for simpler, key-value based models."""
    return (
        PromptBuilder()
        .add_component(RoleDefinition(
            "You are a reasoning agent designed to think step-by-step and use tools to solve the user's request."
        ))
        .add_component(ToolInstructions())
        .add_component(FormatInstructions(
            "ALWAYS respond with exactly this format and indentation:\n\n"
            "Thought: [write your reasoning here]\n"
            "Action:\n"
            "tool_name: [tool_name goes here, like safe_calculator or final_answer]\n"
            "tool_input: [input for the tool OR the final answer text here]"
        ))
        .add_component(Examples(
            "User Request: What is 8 * 3?\n"
            "Thought: I need to calculate 8 * 3, so I will use the safe_calculator tool.\n"
            "Action:\n"
            "tool_name: safe_calculator\n"
            "tool_input: 8 * 3\n\n"
            "Observation: The result is 24.\n\n"
            "Thought: I now have the answer. I will return it.\n"
            "Action:\n"
            "tool_name: final_answer\n"
            "tool_input: The result of 8 * 3 is 24."
        ))
        .add_component(History())
        .add_component(UserRequest())
    )

class ReActPlanner(AbstractPlanner):
    """
    The standard ReAct planner, designed for powerful models that can reliably
    generate structured JSON output.

    This planner orchestrates the agent's main thinking loop. It builds a
    detailed prompt using the `PromptBuilder`, sends it to the language model,
    and then parses the model's response to determine the next step—either
    using a tool or providing a final answer.
    """
    def __init__(self, llm: AbstractChatModel, tool_registry: AbstractToolRegistry, prompt_builder: PromptBuilder = None):
        """
        Initializes the ReActPlanner.

        Args:
            llm: An initialized language model adapter that conforms to `AbstractChatModel`.
            tool_registry: An initialized `AbstractToolRegistry` containing the tools
                           the agent is allowed to use.
            prompt_builder: An optional, pre-configured `PromptBuilder` instance.
                            If not provided, a default builder optimized for JSON
                            output will be created and used.
        """
        self.llm = llm
        self.tool_registry = tool_registry
        # If the user doesn't supply a custom prompt builder, create the default one.
        self.prompt_builder = prompt_builder or _create_default_json_builder()

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Generates the next reasoning step (plan) for the agent.

        Args:
            history: The full conversation and reasoning history.
            user_input: The latest input from the user.

        Returns:
            A `FinalAnswer` if the task is complete, or a `(Thought, Action)`
            tuple if another reasoning step is required.
        """
        # Use the builder to construct the final prompt string, passing in all
        # necessary dynamic context (tools, history, user input).
        prompt = self.prompt_builder.build(
            tool_registry=self.tool_registry,
            history=[msg.to_dict() for msg in history],
            user_input=user_input
        )
        # Send the prompt to the language model.
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        # Parse the structured response.
        return self._parse_json_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Asynchronously generates the next plan. Delegates to the sync method."""
        return self.plan(history, user_input)

    def _parse_json_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the raw response from the LLM, handling multiple formats and errors.
        This function is critical for agent robustness against common LLM formatting quirks.
        """
        try:
            # Prepare the text for parsing by removing leading/trailing whitespace.
            text = response_text.strip()
            
            # --- Robust Parsing Logic ---
            # Step 1: Isolate the Action block first. This is more reliable than
            # splitting, as it's less sensitive to markdown in the Thought.
            # This regex looks for 'Action:' (with optional markdown) and captures everything after it.
            # The `re.IGNORECASE` flag handles cases where the model might use "action:" instead of "Action:".
            action_match = re.search(r'\*?\*?Action\*?\*?:\s*(.*)', text, re.DOTALL | re.IGNORECASE)
            
            # If the keyword 'Action:' is not found, the LLM has likely provided a direct,
            # conversational answer or completely failed to follow the format.
            if not action_match:
                raise ValueError("No 'Action:' keyword found in the response.")

            # The action_block is all the text that came after the "Action:" keyword.
            action_block = action_match.group(1).strip()
            
            # Step 2: Extract the JSON from within the Action block.
            # This regex greedily finds the first string that starts with '{' and ends with '}'.
            # This is robust against cases where the LLM might add trailing text after the JSON.
            json_match = re.search(r'\{.*\}', action_block, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON object found in the Action block.")

            # Isolate the clean JSON string.
            action_json_str = json_match.group(0)
            
            # Step 3: Sanitize and parse the JSON.
            # A common LLM error is to use single quotes (') instead of the double quotes (")
            # required by the JSON standard. This line proactively fixes that issue.
            action_json_str = action_json_str.replace("'", '"')
            
            # Convert the sanitized string into a Python dictionary.
            action_data = json.loads(action_json_str)
            
            # Safely extract the tool name and input from the dictionary.
            tool_name, tool_input = action_data.get("tool_name"), action_data.get("tool_input")
            
            # If either of the required keys is missing, the JSON is malformed.
            if not tool_name or tool_input is None:
                raise ValueError("Missing 'tool_name' or 'tool_input' in Action JSON.")

            # Step 4: Extract the Thought. The thought is everything before the Action keyword.
            # We use the entire matched action block as the delimiter for the split.
            thought_text = text.split(action_match.group(0))[0]
            # Clean up the thought text to remove the "Thought:" keyword and any markdown.
            thought_text = re.sub(r'\*?\*?Thought\*?\*?:\s*', '', thought_text, flags=re.IGNORECASE).strip()
            # If the thought is empty after cleaning, create a synthetic thought for consistency.
            if not thought_text:
                thought_text = f"Decided to use tool: {tool_name}"

            # Create the structured Thought object.
            thought = Thought(text=thought_text)

            # Step 5: Return the final structured result.
            # If the model has decided it's finished, return a FinalAnswer.
            if tool_name == "final_answer":
                return FinalAnswer(text=tool_input)
            
            # Otherwise, return the plan for the next step.
            return thought, Action(tool_name=tool_name, tool_input=tool_input)

        except Exception as e:
            # This is the final fallback. If any part of the parsing fails for any reason,
            # we prevent the agent from crashing by treating the entire raw response
            # from the LLM as the final answer.
            logger.warning(f"Could not parse ReAct JSON response due to '{e}'. Treating as Final Answer.")
            return FinalAnswer(text=response_text)



class SimpleReActPlanner(AbstractPlanner):
    """
    A simplified ReAct planner that uses a key-value prompt format.
    This is more reliable for smaller or less capable language models that
    often struggle with generating strict, valid JSON.
    """
    def __init__(self, llm: AbstractChatModel, tool_registry: AbstractToolRegistry, prompt_builder: PromptBuilder = None):
        """Initializes the SimpleReActPlanner."""
        self.llm = llm
        self.tool_registry = tool_registry
        # Defaults to the key-value prompt builder if none is provided.
        self.prompt_builder = prompt_builder or _create_default_simple_kv_builder()

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Generates the next reasoning step for a simpler model."""
        prompt = self.prompt_builder.build(
            tool_registry=self.tool_registry,
            history=[msg.to_dict() for msg in history],
            user_input=user_input
        )
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        return self._parse_simplified_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Asynchronously generates the next plan."""
        return self.plan(history, user_input)

    def _parse_simplified_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the simplified key-value format, designed to be highly tolerant
        of formatting errors from less capable models.
        """
        try:
            # This regex is designed to be very greedy and find the LAST valid
            # Thought/Action block in the output. This is robust against models
            # that might repeat themselves or add extra conversational text.
            matches = re.findall(
                r"Thought:(.*?)(?=Action:|$).*?Action:\s*tool_name:\s*(.*?)\s*tool_input:\s*(.*)",
                response_text,
                re.DOTALL | re.IGNORECASE # Ignore case for "Thought" and "Action"
            )
            
            if not matches:
                # If no valid block is found, the LLM completely failed to follow instructions.
                raise ValueError("No valid Thought/Action block found in the response.")

            # Use the very last match found in the text, as it's the most recent decision.
            last_thought, tool_name, tool_input = matches[-1]
            thought_text = last_thought.strip()
            tool_name = tool_name.strip()
            tool_input = tool_input.strip()

            if not tool_name or not tool_input:
                raise ValueError("Empty tool_name or tool_input found in parsed action.")
            
            thought = Thought(text=thought_text)
            
            if tool_name.lower() == "final_answer":
                return FinalAnswer(text=tool_input)
            else:
                return thought, Action(tool_name=tool_name, tool_input=tool_input)
        except Exception as e:
            # Fallback for any parsing error.
            logger.warning(f"Could not parse simplified ReAct response due to '{e}'. Treating as Final Answer.")
            return FinalAnswer(text=response_text)
