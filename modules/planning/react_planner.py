# modules/planning/react_planner.py
import json
import re  
from typing import Union, List, Tuple
from core.interfaces.llm import AbstractChatModel
from core.interfaces.planner import AbstractPlanner
from core.interfaces.tools import AbstractToolRegistry
from core.message import Message, Thought, Action, FinalAnswer

# Import the prompt template library to get predefined prompts
from modules.planning.prompt_templates import get_prompt_template

"""
This module contains the ReActPlanner, a key component that serves as the
primary reasoning engine for an autonomous agent. It implements the popular
ReAct (Reason + Act) design pattern.
"""


# The prompt template is the most critical piece of this planner.
# It is a carefully engineered set of instructions that guides a large
# language model to follow a specific, structured reasoning process.
# This is a form of "prompt engineering" used to program the agent's behavior.
#
# ======================= ⚠️ TEMPLATE FORMAT RULES (as they are now) ⚠️ =======================
# IMPORTANT: This string is passed to `.format(...)` with the following fields:
#     {tool_descriptions}, {history}, {user_input}
#
# Therefore, any literal curly braces used in sample JSON must be escaped
# with double braces: {{ and }}. For example:
#
#     WRONG  →  Action: {"tool_name": "X", "tool_input": "Y"}
#     RIGHT  →  Action: {{ "tool_name": "X", "tool_input": "Y" }}
#
# If you forget to escape them, Python will attempt to substitute them as
# named fields (e.g., {tool_name}) and crash with a KeyError.
#
# The LLM is expected to output a response in this format:
#
#     Thought: <reasoning>
#     Action: {{ "tool_name": "...", "tool_input": "..." }}
#
# Always double-check:
#   - All sample JSON blocks are escaped with {{ }}
#   - All format keys (like {user_input}) match the `.format()` call
#   - Multiline examples don't contain nested unescaped braces
#
# Use `.format(...)` safely only after validating this template structure.

class ReActPlanner(AbstractPlanner):
    """
    A planner that implements the ReAct (Reason + Act) logic, acting as the
    agent's primary reasoning engine.

    This planner constructs a detailed prompt to guide a language model,
    instructing it to generate a 'Thought' (its reasoning) followed by an
    'Action' (a tool call or a final answer) in a structured JSON format.
    """
    def __init__(self, llm: AbstractChatModel, 
                 tool_registry: AbstractToolRegistry, 
                 prompt_template = None):
        """
        Initializes the ReActPlanner.

        Args:
            llm: The language model to be used for generating thoughts and actions.
            tool_registry: The registry containing all available tools for the agent,
                           so the planner can inform the LLM of its capabilities.
        """
        self.llm = llm
        self.tool_registry = tool_registry
        
        # If a custom template isn't provided, get the default 'json' template.
        self.prompt_template = prompt_template or get_prompt_template("json")

    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Builds the prompt and calls the LLM to produce the next step in reasoning.

        The LLM is instructed to return a 'Thought:' followed by an 'Action:' (as a JSON object).
        The planner supports multiple reasoning steps, allowing the agent to decide what tool
        to use and how, based on the user's input and the prior conversation history.

        Args:
            history (List[Message]): The full conversation and reasoning memory.
            user_input (str): The current user query.

        Returns:
            Union[FinalAnswer, Tuple[Thought, Action]]: Either a tool plan or final answer.
        """
        # ---------------------------------------------------------------------
        # Step 1: Format the list of tool descriptions for the prompt
        # ---------------------------------------------------------------------
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in self.tool_registry.get_all_tools().items()]
        )

        # ---------------------------------------------------------------------
        # Step 2: Format the agent's memory into prompt-style history
        # We explicitly use Thought/Action/Observation markers to guide the LLM
        # ---------------------------------------------------------------------
        formatted_history = []
        for msg in history:
            if msg.role == "user":
                formatted_history.append(f"User: {msg.content}")
            elif msg.role == "assistant":
                # The assistant's response is a "Thought"
                formatted_history.append(f"Thought: {msg.content}")
            elif msg.role == "tool":
                # The tool's output is shown as an "Observation"
                formatted_history.append(f"Observation: {msg.content}")

        # ---------------------------------------------------------------------
        # Step 3: Format the prompt using the master template
        # ---------------------------------------------------------------------
        prompt = self.prompt_template.format(
            tool_descriptions=tool_descriptions,
            history="\n".join(formatted_history),
            user_input=user_input
        )

        # ---------------------------------------------------------------------
        # Step 4: Call the LLM and return parsed result
        # ---------------------------------------------------------------------
        response_text = self.llm.chat([Message(role="system", content=prompt)])
        print(f"\n🔍 Raw LLM Response:\n{response_text}\n")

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
        Parses the raw response from the LLM into either:
            - A (Thought, Action) tuple if the response contains structured reasoning and a tool call.
            - A FinalAnswer if the LLM decides the user’s query is fully answered.
            - A fallback FinalAnswer if parsing fails (e.g., invalid formatting, no JSON, or missing keywords).

        NOTE: This method is CRITICAL for making the agent ROBUST. It carefully splits
            the response into the 'Thought' and 'Action' parts and deserializes the
            'Action' JSON - also has fallbacks in cases where LLM does not respond as expected.

        This function supports two formats:
        
        1. ✅ ReAct format (preferred, and what the prompt instructs):
            Thought: <reasoning text>
            Action: {"tool_name": "...", "tool_input": "..."}

        2. ✅ Direct tool call as raw JSON (common fallback):
            {"tool_name": "...", "tool_input": "..."}

        If neither format is recognized or something fails (e.g. bad JSON), the response is returned
        as a FinalAnswer so the agent doesn't crash and still produces an answer.

        Args:
            response_text (str): The complete response string from the LLM.

        Returns:
            Union[FinalAnswer, Tuple[Thought, Action]]: A structured agent decision.
        """
        try:
            # --- Clean up Markdown code block if present ---
            response_text = response_text.strip()

            # Handle common LLM output where it wraps the JSON in a markdown-style code block
            if response_text.startswith("```") and response_text.endswith("```"):
                lines = response_text.splitlines()
                # Remove opening/closing ```json or ``` or similar
                lines = [line for line in lines if not line.strip().startswith("```")]
                response_text = "\n".join(lines).strip()

            # ----------------------------------------------------------------------
            # CASE 1: Full ReAct format, with "Thought:" and "Action:" present
            # ----------------------------------------------------------------------
            if "Thought:" in response_text and "Action:" in response_text:
                # Split once on the first occurrence of 'Action:' to isolate the two parts
                parts = response_text.split("Action:", 1)

                # Extract and clean the "Thought" portion
                # Example: "Thought: I will use the calculator to solve the expression."
                thought_text = parts[0].replace("Thought:", "").strip()

                # Extract the JSON string from the Action part
                # Example: {"tool_name": "safe_calculator", "tool_input": "5 + 2"}
                action_json_str = parts[1].strip()

                # Parse the action block as JSON
                action_data = json.loads(action_json_str)

                # Extract required fields
                tool_name = action_data.get("tool_name")
                tool_input = action_data.get("tool_input")

                # Ensure both fields exist, otherwise it's a bad format
                if not tool_name or not tool_input:
                    raise ValueError("Missing 'tool_name' or 'tool_input' in Action JSON.")

                # If the LLM is providing a final answer instead of a tool call, stop here
                if tool_name == "final_answer":
                    return FinalAnswer(text=tool_input)

                # Otherwise, return a structured Thought and Action to continue reasoning
                return Thought(text=thought_text), Action(tool_name=tool_name, tool_input=tool_input)

            # ----------------------------------------------------------------------
            # CASE 2: Raw JSON tool call (no "Thought:" or "Action:" prefix)
            # ----------------------------------------------------------------------
            elif response_text.strip().startswith("{"):
                # Direct JSON response from the LLM (just a tool call)
                # Example: {"tool_name": "advanced_calculus_tool", "tool_input": "integral(...)"}
                action_data = json.loads(response_text.strip())

                # Extract fields
                tool_name = action_data.get("tool_name")
                tool_input = action_data.get("tool_input")

                # Validate structure
                if not tool_name or not tool_input:
                    raise ValueError("Missing 'tool_name' or 'tool_input' in raw tool JSON.")

                # If this is a final answer encoded as JSON, return it
                if tool_name == "final_answer":
                    return FinalAnswer(text=tool_input)

                # If there was no "Thought:", we synthesize a basic one for logging and memory
                synthetic_thought = f"Using {tool_name} with input: {tool_input}"

                # Return a structured response to execute the tool
                return Thought(text=synthetic_thought), Action(tool_name, tool_input)

            # ----------------------------------------------------------------------
            # CASE 3: Format is completely unrecognized (not JSON, no Action)
            # ----------------------------------------------------------------------
            else:
                # We reached this point because neither "Thought:" nor valid JSON was found.
                # This is likely a free-form sentence from the LLM — treat it as a final answer.
                raise ValueError("Unrecognized format (no Action: section and not valid JSON)")

        except Exception as e:
            # ----------------------------------------------------------------------
            # FALLBACK CASE: If anything went wrong during parsing (e.g. IndexError, JSONDecodeError),
            # we gracefully fall back and treat the raw text as a final answer.
            # This prevents the agent from crashing due to a malformed LLM response.
            # ----------------------------------------------------------------------
            print(f"⚠️ Could not parse ReAct response properly. Reason: {e}")
            print(f"⚠️ LLM said:\n{response_text}\n")
            return FinalAnswer(text=response_text.strip())


# --- New, Simpler Planner for Less Capable Models ---

class SimpleReActPlanner(AbstractPlanner):
    """
    A simplified ReAct planner that uses a key-value prompt format.
    This is more reliable for smaller or less capable language models that
    often struggle with generating strict, valid JSON.
    """
    def __init__(self, llm: AbstractChatModel, 
                tool_registry: AbstractToolRegistry, 
                prompt_template: str = None):
        self.llm = llm
        self.tool_registry = tool_registry
        self.prompt_template = prompt_template or get_prompt_template("simple_kv")

        # Ensure final_answer is present
        if "final_answer" not in self.tool_registry.get_all_tools():
            class FinalAnswerTool:
                name = "final_answer"
                description = "Use this to return your final answer to the user and stop reasoning."

                def __call__(self, input_text: str) -> str:
                    return input_text

            self.tool_registry.register_tool(FinalAnswerTool())


    def plan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Builds the prompt and calls the LLM to produce the next step in reasoning.
        Uses explicit "Thought", "Action", and "Observation" formatting for small models.
        """
        # Step 1: Tool descriptions
        tool_descriptions = "\n".join(
            [f"- {name}: {tool.description}" for name, tool in self.tool_registry.get_all_tools().items()]
        )

        # Step 2: Build prompt-friendly history
        formatted_history = []
        for msg in history:
            if msg.role == "user":
                formatted_history.append(f"User: {msg.content}")
            elif msg.role == "assistant":
                formatted_history.append(f"Thought: {msg.content}")
            elif msg.role == "tool":
                formatted_history.append(f"Observation: {msg.content}")

        # Step 3: Fill in the prompt template
        prompt = self.prompt_template.format(
            tool_descriptions=tool_descriptions,
            history="\n".join(formatted_history),
            user_input=user_input
        )

        # Step 4: Call the model (HF-compatible format)
        response_text = self.llm.chat([Message(role="system", content=prompt)], temperature=0.3)

        # Step 5: Log and parse
        print(f"\n🔍 Raw LLM Response:\n{response_text}\n")
        return self._parse_simplified_response(response_text)


    async def aplan(self, history: List[Message], user_input: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Asynchronously generates the next thought and action."""
        return self.plan(history, user_input)

    def _parse_simplified_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """
        Parses the most recent valid Thought + Action pair from the response.
        Handles multiple Action blocks if the model fails to alternate.
        """
        try:
            # Match all Thought + Action blocks in sequence
            matches = re.findall(
                r"Thought:\s*(.*?)\nAction:\s*tool_name:\s*(.*?)\s*\ntool_input:\s*(.*?)(?=\nThought:|\Z)",
                response_text,
                re.DOTALL,
            )

            if not matches:
                return FinalAnswer(text=response_text)

            # Use the LAST match (most recent decision)
            last_thought, tool_name, tool_input = matches[-1]

            if not tool_name or not tool_input:
                return FinalAnswer(text=response_text)

            if tool_name.lower().strip() == "final_answer":
                return FinalAnswer(text=tool_input.strip())
            else:
                return Thought(text=last_thought.strip()), Action(
                    tool_name=tool_name.strip(),
                    tool_input=tool_input.strip()
                )

        except Exception as e:
            print(f"Could not parse ReAct response: {e}")
            return FinalAnswer(text=response_text)


