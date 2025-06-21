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
    -   Best For: High-end models like GPT-4, Claude 3 Opus, or other large,
        instruction-following models that reliably adhere to complex formatting
        rules.
    -   Advantage: The JSON format is highly reliable and less prone to
        parsing errors when the model supports it well.

2.  **`SimpleReActPlanner` (for smaller/local models):**
    -   Uses a simplified prompt that asks the LLM for a basic key-value
        pair format instead of strict JSON.
    -   Best For: Smaller, open-source models (e.g., Llama 3 8B, Mistral 7B)
        that may struggle with generating perfect JSON.
    -   Advantage: The flexible parsing logic is much more tolerant of minor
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

# --- Core Framework Imports ---
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from core.interfaces.tools import AbstractToolRegistry
from core.message import Message, Thought, Action, FinalAnswer

# --- Prompt Engineering Imports ---
from core.prompts import (
    PromptBuilder,
    RoleDefinition,
    FormatInstruction,
    ToolInstruction,
    Example,
    History,
    UserRequest
)

logger = logging.getLogger(__name__)


# --- Helper functions to create default prompt builders ---

def _create_default_json_builder() -> PromptBuilder:
    """
    Creates the default, high-quality prompt builder for powerful, JSON-based models.
    This builder constructs a prompt with multiple granular instructions and varied examples.
    """
    builder = PromptBuilder()

    builder.role_definition = RoleDefinition(
        "You are a reasoning agent. Your purpose is to use a combination of thinking and tool usage to answer a user's request.\n"
        "You must reason step-by-step to determine the best course of action. If a user's request requires multiple steps or tools, you must break it down and execute them sequentially."
    )

    # Append format instructions one by one for clarity and modularity.
    builder.format_instructions.append(
        FormatInstruction(
            "Your reasoning process must follow this exact format, with two distinct parts: Thought and Action.\n"
            "This structure is non-negotiable.\n\n"
            "**Thought:** Describe your reasoning. Analyze the user's request. If it requires multiple steps, identify the first step. Explain your plan.\n"
            "**Action:** After your thought, provide a single, valid JSON object that specifies your action. This must be one of two choices:\n"
            "1. Use a tool: {\"tool_name\": \"name_of_the_tool\", \"tool_input\": \"the specific input for the tool\"}\n"
            "2. Provide the final answer: {\"tool_name\": \"final_answer\", \"tool_input\": \"This is the final, complete answer to the user.\"}"
        )
    )
    builder.format_instructions.append(
        FormatInstruction(
            "# --- CRITICAL REASONING RULES ---\n"
            "1. Your primary goal is to answer the user's last request. Analyze the 'Conversation History' to understand the context.\n"
            "2. After a tool is used, the result is added to the history as an 'Observation'. You MUST look at the most recent 'Observation' to decide your next step.\n"
            "3. **IF THE LATEST OBSERVATION CONTAINS THE ANSWER** to the user's request, your ONLY valid next action is to use the 'final_answer' tool. Do not ask for another request. Do not try to use another tool. Formulate the final answer based on the observation.\n"
            "4. If the request has multiple parts (e.g., 'do X and then do Y'), complete the first part, get the observation, and then begin the second part in your next thought."
        )
    )
    builder.format_instructions.append(
        FormatInstruction(
            "# --- JSON FORMATTING RULES ---\n"
            "1. ALWAYS use double quotes for all keys and string values.\n"
            "2. DO NOT use Markdown formatting like ```json in your response."
        )
    )

    # Append multiple, varied examples to guide the LLM's behavior effectively.
    # Example 1: Simple, single-step task with a tool.
    builder.examples.append(
        Example(
            "# User Request: What is 25 * 8?\n"
            "# Thought: The user is asking a simple math question. I should use the calculator tool to get the answer.\n"
            "# Action: {\"tool_name\": \"safe_calculator\", \"tool_input\": \"25 * 8\"}\n"
            "#\n"
            "# Observation: The result of '25 * 8' is 200.\n"
            "#\n"
            "# Thought: I have the result from the calculator. I can now provide the final answer.\n"
            "# Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"The result of 25 * 8 is 200.\"}"
        )
    )
    # Example 2: More complex, multi-step task requiring multiple tools.
    builder.examples.append(
        Example(
            "# User Request: What is the weather in Paris and what is 5 * 12?\n"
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
        )
    )
    # Example 3: A question that does not require a tool.
    builder.examples.append(
        Example(
            "# User Request: What is the capital of Canada?\n"
            "# Thought: This is a general knowledge question that I should know the answer to without using a tool. I will provide the final answer directly.\n"
            "# Action: {\"tool_name\": \"final_answer\", \"tool_input\": \"The capital of Canada is Ottawa.\"}"
        )
    )
    return builder

def _create_default_simple_kv_builder() -> PromptBuilder:
    """Creates the default prompt builder for simpler, key-value based models."""
    builder = PromptBuilder()

    builder.role_definition = RoleDefinition(
        "You are a reasoning agent designed to think step-by-step and use tools to solve the user's request."
    )
    builder.format_instructions.append(
        FormatInstruction(
            "ALWAYS respond with exactly this format and indentation:\n\n"
            "Thought: [write your reasoning here]\n"
            "Action:\n"
            "tool_name: [tool_name goes here, like safe_calculator or final_answer]\n"
            "tool_input: [input for the tool OR the final answer text here]"
        )
    )
    # Example 1: Simple calculation
    builder.examples.append(
        Example(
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
        )
    )
    # Example 2: Direct answer
    builder.examples.append(
        Example(
            "User Request: What is the tallest mountain?\n"
            "Thought: I know this fact. I will answer directly.\n"
            "Action:\n"
            "tool_name: final_answer\n"
            "tool_input: The tallest mountain is Mount Everest."
        )
    )
    return builder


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
                            output will be created and used. This builder serves
                            as a template that is cloned for each planning request.
        """
        self.llm = llm
        self.tool_registry = tool_registry
        self.prompt_builder = prompt_builder or _create_default_json_builder()

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Generates the next reasoning step (plan) for the agent.

        This method assembles the final prompt by cloning the base prompt_builder
        and populating it with dynamic, request-specific information like the
        available tools and conversation history.

        Args:
            history: The full conversation and reasoning history.
            user_input: The latest input from the user.

        Returns:
            A `FinalAnswer` if the task is complete, or a `(Thought, Action)`
            tuple if another reasoning step is required.
        """
        # 1. Clone the base builder to create a specific prompt for this run.
        #    This prevents modification of the shared template.
        local_builder = self.prompt_builder.clone()

        # 2. Populate the dynamic parts of the prompt.
        local_builder.add_tool_registry(self.tool_registry)
        # Manually add the pseudo-tool for providing a final answer.
        local_builder.tool_instructions.append(
            ToolInstruction("final_answer", "Use this tool to provide the final answer when the task is complete.")
        )
        
        local_builder.history = History(history)
        local_builder.user_request = UserRequest(user_input)

        # 3. Build the final prompt string from all the assembled items.
        prompt = local_builder.build()

        # 4. Send the prompt to the language model.
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        
        # 5. Parse the structured response.
        return self._parse_json_response(response_text)

    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Asynchronously generates the next plan for the agent.

        Note: In a truly asynchronous system, the call to the language model
        (`self.llm.ainvoke`) would be awaited here. This implementation delegates
        to the synchronous `plan` method for simplicity.
        """
        # In a real-world high-concurrency application, this would use `await self.llm.ainvoke(...)`
        return self.plan(history, user_input)

    def _parse_json_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the raw response from the LLM, expecting a thought and a JSON action.
        This function is designed to be robust against common LLM formatting quirks.
        """
        try:
            text = response_text.strip()
            
            # Use regex to find the JSON block. This is more reliable than splitting
            # and handles cases where the LLM might add extra text after the JSON.
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON object found in the Action block.")

            action_json_str = json_match.group(0)

            # Extract the thought text, which is everything before the JSON block.
            thought_text = text.split(action_json_str)[0]
            # Clean up the thought text to remove the "Thought:" keyword and markdown.
            thought_text = re.sub(r'\*?\s*Thought\s*\*?:\s*', '', thought_text, flags=re.IGNORECASE).strip()

            # Sanitize and parse the JSON string.
            action_data = json.loads(action_json_str)
            
            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            if not tool_name or tool_input is None:
                raise KeyError("Action JSON is missing 'tool_name' or 'tool_input'.")

            # If the thought is empty, create a synthetic one for consistency.
            thought = Thought(text=thought_text if thought_text else f"Decided to use tool: {tool_name}")

            # If the model has decided it's finished, return a FinalAnswer.
            if tool_name == "final_answer":
                return FinalAnswer(text=str(tool_input))
            
            # Otherwise, return the plan for the next step.
            return thought, Action(tool_name=tool_name, tool_input=tool_input)

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # This is the final fallback. If parsing fails for a specific reason,
            # we log the error and treat the entire raw response from the LLM
            # as the final answer to prevent the agent from crashing.
            logger.warning(
                f"Could not parse ReAct JSON response due to '{e}'. Treating as Final Answer. Response: '{response_text}'"
            )
            return FinalAnswer(text=response_text)


class SimpleReActPlanner(AbstractPlanner):
    """
    A simplified ReAct planner that uses a key-value prompt format. This is more
    reliable for smaller or less capable language models that often struggle
    with generating strict, valid JSON.
    """
    def __init__(self, llm: AbstractChatModel, tool_registry: AbstractToolRegistry, prompt_builder: PromptBuilder = None):
        """
        Initializes the SimpleReActPlanner.

        Args:
            llm: An initialized language model adapter.
            tool_registry: An initialized tool registry.
            prompt_builder: An optional, pre-configured `PromptBuilder` template.
        """
        self.llm = llm
        self.tool_registry = tool_registry
        self.prompt_builder = prompt_builder or _create_default_simple_kv_builder()

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Generates the next reasoning step for a simpler model."""
        local_builder = self.prompt_builder.clone()

        local_builder.add_tool_registry(self.tool_registry)
        local_builder.tool_instructions.append(
            ToolInstruction("final_answer", "Use this to provide the final answer.")
        )
        local_builder.history = History(history)
        local_builder.user_request = UserRequest(user_input)

        prompt = local_builder.build()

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
            # This regex greedily finds the LAST valid Thought/Action block. This is
            # robust against models that might repeat themselves or add extra text.
            # It captures three groups: (1) Thought, (2) tool_name, (3) tool_input.
            matches = re.findall(
                r"Thought:(.*?)(?=Action:|$).*?Action:\s*tool_name:\s*(.*?)\s*tool_input:\s*(.*)",
                response_text,
                re.DOTALL | re.IGNORECASE
            )
            
            if not matches:
                raise ValueError("No valid Thought/Action block found in the response.")

            # Use the very last match found in the text, as it's the most recent decision.
            last_thought, tool_name, tool_input = matches[-1]

            # Clean up the captured strings.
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
                
        except (ValueError) as e:
            logger.warning(
                f"Could not parse simplified ReAct response due to '{e}'. Treating as Final Answer. Response: '{response_text}'"
            )
            return FinalAnswer(text=response_text)