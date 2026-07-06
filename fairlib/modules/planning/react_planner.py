# fairlib.modules.planning/react_planner.py
"""
ReAct planner module.

This module provides the brain for an agent: the logic for how it reasons and
decides what to do next. It implements the ReAct (Reason + Act) design pattern
for enabling language models to solve complex problems by thinking step-by-step
and using tools.

Two planners are provided to accommodate the wide range of language models
available:

1. ReActPlanner (for powerful models). Uses a prompt that requires the LLM to
   output its decision as a structured JSON object. Best for high-end models
   like GPT-4 or Claude Opus that reliably adhere to complex formatting rules.

2. SimpleReActPlanner (for smaller or local models). Uses a simplified prompt
   that asks the LLM for a basic key-value format instead of strict JSON. Best
   for smaller open-source models that may struggle with generating perfect
   JSON.

Architectural note: this version uses the native chat message format (a list
of Message objects) for interacting with LLMs, rather than compiling the
entire context into a single system prompt string.
"""
import json
import re
import logging
from typing import Union, List, Optional, Tuple

# --- Core Framework Imports ---
from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    Message,
    Thought,
    Action,
    FinalAnswer,
)
from fairlib.modules.planning.base_react_planner import BaseReActPlanner
from fairlib.utils.json_utils import safe_json_loads

# --- Prompt Engineering Imports ---
from fairlib.core.prompts import (
    PromptBuilder,
    RoleDefinition,
    FormatInstruction,
    ToolInstruction,
    Example,
)

logger = logging.getLogger(__name__)


# --- Helper functions for mandatory format instructions ---

def _get_mandatory_json_format_instructions() -> List[FormatInstruction]:
    """
    Returns the MANDATORY format instructions for the JSON-based ReActPlanner.

    These instructions are tightly coupled with the _parse_json_response() parser
    and MUST be included in every prompt, regardless of user customization.
    """
    return [
        FormatInstruction(
            "# --- RESPONSE FORMAT (MANDATORY JSON) ---\n"
            "Your entire response MUST be a single, valid JSON object.\n"
            "This JSON object MUST have exactly two top-level keys: 'thought' and 'action'.\n\n"
            "1.  `thought`: A string explaining your reasoning for the current step.\n"
            "2.  `action`: An object containing the tool you will use, with two keys:\n"
            "    -   `tool_name`: The string name of the tool to use (e.g., 'safe_calculator' or 'final_answer').\n"
            "    -   `tool_input`: The string input for that tool."
        ),
        FormatInstruction(
            "# --- JSON RULES ---\n"
            "- ALWAYS use double quotes for all keys and string values.\n"
            "- Do NOT include any text or markdown formatting (like ```json) outside of the main JSON object."
        ),
        FormatInstruction(
            "# --- ABSOLUTE RULE ---\n"
            "Under NO circumstances should you ever respond with anything other than the JSON object described above. Your adherence to this format is non-negotiable."
        )
    ]


def _get_mandatory_simple_kv_format_instructions() -> List[FormatInstruction]:
    """
    Returns the MANDATORY format instructions for the SimpleReActPlanner.

    These instructions are tightly coupled with the _parse_simplified_response() parser
    and MUST be included in every prompt, regardless of user customization.
    """
    return [
        FormatInstruction(
            "# --- YOUR RESPONSE FORMAT (MANDATORY) ---\n"
            "On every turn, you MUST provide your reasoning in a 'Thought' and your action in an 'Action' block.\n"
            "Your response must use this exact key-value format:\n\n"
            "Thought: [Your analysis and step-by-step reasoning for what to do next.]\n"
            "Action:\n"
            "tool_name: [The name of the ONE tool to use, or 'final_answer']\n"
            "tool_input: [The input for that tool, or the complete final answer for the user.]\n\n"
            "==> IMPORTANT: Your response MUST end immediately after the 'tool_input:' line."
        )
    ]


# --- Helper functions to create default prompt builders ---

def _create_default_json_builder() -> PromptBuilder:
    """
    Creates a robust, high-quality prompt builder for powerful, JSON-based models.

    This prompt is engineered for maximum consistency between the instructions
    and the agent's real-world behavior, preventing common ReAct failures. It
    explicitly tells the model that tool observations will arrive in 'system'
    messages, aligning it with the SimpleAgent's implementation.
    """
    builder = PromptBuilder()

    # --- 1. Define the Core Role and Goal ---
    builder.role_definition = RoleDefinition(
        "You are a precise, reasoning agent. Your purpose is to solve a user's request by breaking it down into a sequence of logical steps. At each step, you must reason about your goal and then act by selecting an appropriate tool."
    )

    # --- 2. Strict JSON output structure ---
    # The MANDATORY response-format rules are NOT baked here: the planner
    # base merges _get_mandatory_json_format_instructions() ahead of these
    # on every build, for the default and user builders alike, so the parser
    # contract cannot be customized away.

    # --- 3. Define the Explicit Reasoning Process ---
    # This resolves the original contradiction by correctly explaining how observations are received.
    builder.format_instructions.append(
        FormatInstruction(
            "# --- REASONING WORKFLOW ---\n"
            "1.  Analyze the user's request and the conversation history.\n"
            "2.  After using a tool, its result will appear as a 'system' message prefixed with 'Observation:'.\n"
            "3.  You MUST carefully analyze this observation to plan your next step.\n"
            "4.  If the observation provides the final answer, your ONLY next action is to use the 'final_answer' tool.\n"
            "5.  NEVER respond conversationally. Your ONLY output is the JSON object with your thought and action."
        )
    )

    # --- 4. Provide Clear, Consistent Examples ---
    # These examples perfectly match the rules and agent behavior, creating a reliable pattern.
    builder.examples.append(
        Example(
            '# --- Example 1: Simple, Single-Step Task ---\n'
            'user: "What is (100 + 50) / 25?"\n\n'
            'system: Observation: The result of \'(100 + 50) / 25\' is 6.0\n\n'
            'assistant: {\n'
            '    "thought": "I have received the result from the calculator, which is 6.0. This fully answers the user\'s request, so I can now provide the final answer.",\n'
            '    "action": {\n'
            '        "tool_name": "final_answer",\n'
            '        "tool_input": "The result of (100 + 50) / 25 is 6.0."\n'
            '    }\n'
            '}'
        )
    )
    builder.examples.append(
        Example(
            '# --- Example 2: Complex, Multi-Step Task ---\n'
            'user: "What is the weather in Paris, and what is the derivative of x**3?"\n\n'
            'system: Observation: The weather in Paris is 22°C and sunny.\n\n'
            'assistant: {\n'
            '    "thought": "I have successfully retrieved the weather in Paris. Now I need to address the second part of the request, which is to find the derivative of x**3. I will use the advanced_calculus_tool for this.",\n'
            '    "action": {\n'
            '        "tool_name": "advanced_calculus_tool",\n'
            '        "tool_input": "derivative(x**3, x)"\n'
            '    }\n'
            '}'
        )
    )
    return builder

def _create_default_simple_kv_builder() -> PromptBuilder:
    """
    Creates a direct and robust prompt builder for smaller or less instruction-
    compliant models.

    This prompt is engineered for maximum clarity and consistency to prevent
    common failure modes. It explicitly aligns the instructions and examples
    with the agent's actual behavior (i.e., receiving tool results in a
    'system' message).
    """
    builder = PromptBuilder()

    # --- 1. Define the Core Role ---
    # A simple, direct statement of the agent's purpose.
    builder.role_definition = RoleDefinition(
        "You are a helpful assistant that solves problems by reasoning and using tools in a step-by-step manner. You must strictly follow all formatting rules."
    )

    # --- 2. Strict output format ---
    # The MANDATORY key-value rules are NOT baked here: the planner base
    # merges _get_mandatory_simple_kv_format_instructions() ahead of these
    # on every build, for the default and user builders alike.

    # --- 3. Define the Explicit Decision-Making Process ---
    # This tells the model HOW to think. It resolves the fairlib.core.contradiction by
    # correctly stating that observations come from a 'system' message.
    builder.format_instructions.append(
        FormatInstruction(
            "# --- YOUR REASONING PROCESS ---\n"
            "1.  First, look at the user's request to understand their ultimate goal.\n"
            "2.  Next, look at the most recent 'system' message in the history. This is the 'Observation' from your last action.\n"
            "3.  If this Observation contains the complete answer to the user's goal, your action MUST be to use the 'final_answer' tool.\n"
            "4.  If the Observation is not enough, you MUST choose another tool to get closer to the solution."
        )
    )

    # --- 4. Provide Clear, Consistent Examples ---
    # These examples perfectly match the rules defined above, creating a
    # consistent and easy-to-follow pattern for the model.

    # A single-step example demonstrating the basic loop.
    builder.examples.append(
        Example(
            "# --- Example 1: Single-Step Calculation ---\n"
            "user: What is 50 multiplied by 3?\n"
            "assistant: "
            "Thought: The user wants to multiply 50 by 3. I will use the safe_calculator tool for this.\n"
            "Action:\n"
            "tool_name: safe_calculator\n"
            "tool_input: 50 * 3\n"
            "\n"
            "system: Observation: The result of '50 * 3' is 150.\n"
            "assistant: "
            "Thought: I have the result from the calculator, which is 150. This fully answers the user's request, so I will use the final_answer tool.\n"
            "Action:\n"
            "tool_name: final_answer\n"
            "tool_input: The result of 50 multiplied by 3 is 150."
        )
    )

    # A multi-step example to demonstrate sequential tool use.
    builder.examples.append(
        Example(
            "# --- Example 2: Multi-Step Calculation ---\n"
            "user: What is the derivative of x**2, and then what is the integral of that result?\n"
            "assistant: "
            "Thought: The user has a two-part request. First, I need to find the derivative of x**2. I will use the advanced_calculus_tool for this first step.\n"
            "Action:\n"
            "tool_name: advanced_calculus_tool\n"
            "tool_input: derivative(x**2, x)\n"
            "\n"
            "system: Observation: The derivative of x**2 with respect to x is: 2*x\n"
            "assistant: "
            "Thought: I have the result of the first step, which is 2*x. Now I need to perform the second step, which is to find the integral of 2*x. I will use the advanced_calculus_tool again.\n"
            "Action:\n"
            "tool_name: advanced_calculus_tool\n"
            "tool_input: integral(2*x, x)\n"
            "\n"
            "system: Observation: The indefinite integral of 2*x with respect to x is: x**2\n"
            "assistant: "
            "Thought: I have the result of the second step. I have now completed all parts of the user's request. I can provide the final answer.\n"
            "Action:\n"
            "tool_name: final_answer\n"
            "tool_input: The derivative of x**2 is 2*x. The integral of that result is x**2."
        ))
    
    return builder

class ReActPlanner(BaseReActPlanner):
    """
    The standard ReAct planner, designed for powerful, JSON-compliant models.
    It uses the native chat format to communicate with the LLM.

    The class shell (builder property, mandatory-instruction merge, plan/
    aplan shim, parse preamble, prompt cache) lives on BaseReActPlanner;
    this class supplies the JSON prompt content and parser.

    Note: If you provide a custom prompt_builder, the mandatory JSON format
    instructions will be automatically merged to ensure parser compatibility.
    You can customize the role_definition and examples without breaking parsing
    (after the first plan call, re-assign prompt_builder or call
    invalidate_prompt_cache so the prepared-prompt cache picks the edit up).
    """

    # Enforced by the base tool_registry setter: None is rejected at
    # construction and on any later re-assignment - a ReAct planner without
    # tools is a miswiring, not a configuration.
    _registry_required = True

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
    ):
        super().__init__(llm, tool_registry, prompt_builder)

    def _build_default_builder(self) -> PromptBuilder:
        return _create_default_json_builder()

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        return _get_mandatory_json_format_instructions()

    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        return self._parse_json_response(response_text)

    def format_turn_for_memory(
        self, step: Union[Tuple[Thought, Action], FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the JSON shape this planner's parser accepts.

        Mirrors the Example prompts in the default builder so the stored
        history reinforces the format the model is expected to emit.
        """
        if isinstance(step, FinalAnswer):
            payload = {
                "thought": "(final answer)",
                "action": {
                    "tool_name": FINAL_ANSWER_TOOL,
                    "tool_input": step.text,
                },
            }
        else:
            thought, action = step
            payload = {
                "thought": thought.text,
                "action": {
                    "tool_name": action.tool_name,
                    "tool_input": action.tool_input,
                },
            }
        return self._dump_turn(payload)

    def _parse_json_response(self, response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Parse the JSON response under the strict ReAct contract.

        Expects a single JSON object with a top-level 'thought' string and
        an 'action' object containing 'tool_name' and 'tool_input'. Any
        deviation raises PlannerParseError so the agent's retry loop can
        re-prompt the model rather than silently treating malformed output
        as an answer.

        Raises:
            PlannerParseError: when the response is not valid JSON, is not
                a JSON object, or is missing required keys. The response
                text rides on the error's raw_output attribute (capped at
                PLANNER_RAW_OUTPUT_MAX by the error type).
        """
        try:
            response_data = safe_json_loads(response_text.strip())
            thought_text = response_data.get("thought")
            action_data = response_data.get("action")

            if not thought_text or not action_data:
                raise PlannerParseError(
                    "The JSON response is missing 'thought' or 'action' keys.",
                    raw_output=response_text,
                )

            tool_name = action_data.get("tool_name")
            tool_input = action_data.get("tool_input")

            if not tool_name or tool_input is None:
                raise PlannerParseError(
                    "The 'action' object is missing 'tool_name' or 'tool_input' keys.",
                    raw_output=response_text,
                )

            thought = Thought(text=str(thought_text))

            if self._is_final_answer_name(str(tool_name)):
                return FinalAnswer(text=str(tool_input))

            return thought, Action(tool_name=str(tool_name), tool_input=tool_input)

        except json.JSONDecodeError as e:
            logger.warning("ReActPlanner: LLM response was not valid JSON.")
            raise PlannerParseError(
                "ReActPlanner: LLM response was not valid JSON. The planner "
                "contract requires a single JSON object with top-level "
                "'thought' (string) and 'action' (object) keys.",
                raw_output=response_text,
            ) from e

        except (KeyError, TypeError, AttributeError) as e:
            # AttributeError covers valid-JSON-but-wrong-shape completions:
            # a bare list, string, or null at the top level, or a string
            # where the 'action' object should be - .get on a non-dict.
            # Untyped, these escape the agent's PlannerParseError retry path.
            logger.warning("ReActPlanner: LLM response was missing required keys.")
            raise PlannerParseError(
                "ReActPlanner: LLM response was valid JSON but missing "
                "required keys. The planner contract requires top-level "
                "'thought' and an 'action' object containing 'tool_name' "
                "and 'tool_input'.",
                raw_output=response_text,
            ) from e


class SimpleReActPlanner(BaseReActPlanner):
    """
    A simplified ReAct planner for smaller models, using key-value format.

    The class shell lives on BaseReActPlanner; this class supplies the
    key-value prompt content, the parser, and the continuation prompt it
    synthesizes when a mid-session turn arrives with empty user input.

    Note: If you provide a custom prompt_builder, the mandatory key-value format
    instructions will be automatically merged to ensure parser compatibility.
    You can customize the role_definition and examples without breaking parsing
    (after the first plan call, re-assign prompt_builder or call
    invalidate_prompt_cache so the prepared-prompt cache picks the edit up).
    """

    # Same enforcement as ReActPlanner, via the base tool_registry setter.
    _registry_required = True

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
    ):
        super().__init__(llm, tool_registry, prompt_builder)

    def _build_default_builder(self) -> PromptBuilder:
        return _create_default_simple_kv_builder()

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        return _get_mandatory_simple_kv_format_instructions()

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        return ToolInstruction(
            FINAL_ANSWER_TOOL,
            "Use this to provide the final answer when all steps are complete.",
        )

    def _effective_user_input(self, history: List[Message], user_input: str) -> str:
        if not user_input and history:
            # This prompt defaults to finishing but allows for multi-step tasks.
            # It explicitly asks the LLM to check the original request for remaining steps.
            return (
                "The last step was successful. Review the original user request in the history. "
                "If all parts of the original request have been fully addressed by the observations, "
                "your ONLY action is to use the 'final_answer' tool to summarize the final result. "
                "If there are still remaining steps in the original request, perform the very next one."
            )
        return user_input

    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        return self._parse_simplified_response(response_text)

    def format_turn_for_memory(
        self, step: Union[Tuple[Thought, Action], FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the KV shape this planner's parser accepts.

        Matches the Example prompts in the default builder so the stored
        history reinforces the exact format the model is expected to emit.
        The final_answer case uses the same scaffolding as intermediate
        tool calls - otherwise a raw-prose assistant message at the end
        of the session would teach the model to drop the format on the
        next turn.
        """
        if isinstance(step, FinalAnswer):
            return Message(
                role="assistant",
                content=(
                    f"Thought: (final answer)\n"
                    f"Action:\n"
                    f"tool_name: {FINAL_ANSWER_TOOL}\n"
                    f"tool_input: {step.text}"
                ),
            )
        thought, action = step
        return Message(
            role="assistant",
            content=(
                f"Thought: {thought.text}\n"
                f"Action:\n"
                f"tool_name: {action.tool_name}\n"
                f"tool_input: {action.tool_input}"
            ),
        )

    def _parse_simplified_response(self,
                                   response_text: str) -> Union[FinalAnswer, Tuple[Thought, Action]]:
        """Parse the simplified key-value response under the strict contract.

        Expects 'Thought:', 'Action:', 'tool_name:', and 'tool_input:' lines,
        or a JSON object with 'thought' and 'action' keys as a secondary
        accepted shape. Any deviation raises PlannerParseError so the agent
        loop can re-prompt the model rather than silently treating malformed
        output as an answer.

        Raises:
            PlannerParseError: when neither the key-value format nor the
                JSON shape is parsable, or when a parsed action is missing
                its tool_name. The response text rides on the error's
                raw_output attribute (capped at PLANNER_RAW_OUTPUT_MAX by
                the error type).
        """
        # Non-greedy tool_input so it stops at end-of-line and does not
        # consume hallucinated continuations.
        pattern = r"Thought:(.*?)(?=Action:|$).*?Action:\s*tool_name:\s*(.*?)\s*tool_input:\s*([^\n]*)"
        try:
            match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
        except TypeError as exc:
            # A non-string reached the parser directly (the base preamble
            # guards the plan path, not direct callers). Typed, so the
            # retry loop still routes it.
            raise PlannerParseError(
                "SimpleReActPlanner: the completion was not text.",
                raw_output=repr(response_text),
            ) from exc

        if match:
            thought_text, tool_name, tool_input = match.groups()
        else:
            # Secondary accepted shape: JSON object.
            try:
                response_data = safe_json_loads(response_text.strip())
                thought_text = response_data.get("thought")
                action_data = response_data.get("action") or {}
                tool_name = action_data.get("tool_name")
                tool_input = action_data.get("tool_input")
                if not all([thought_text, action_data, tool_name, tool_input is not None]):
                    raise PlannerParseError(
                        "JSON response is missing required keys.",
                        raw_output=response_text,
                    )
            except (json.JSONDecodeError, KeyError, ValueError, AttributeError) as e:
                logger.warning(
                    "SimpleReActPlanner: response did not match KV or JSON shape."
                )
                raise PlannerParseError(
                    "SimpleReActPlanner: LLM response did not match the "
                    "required key-value format and was not parsable as "
                    "JSON. The planner contract requires 'Thought:', "
                    "'Action:', 'tool_name:', and 'tool_input:' lines, or "
                    "a JSON object with 'thought' and 'action' keys.",
                    raw_output=response_text,
                ) from e

        thought_text = thought_text.strip()
        tool_name = tool_name.strip()
        tool_input = tool_input.strip()

        if not tool_name:
            raise PlannerParseError(
                "SimpleReActPlanner: parsed action block was missing a "
                "tool_name. Every Action must specify a non-empty "
                "'tool_name'.",
                raw_output=response_text,
            )

        thought = Thought(text=thought_text)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(text=tool_input)
        return thought, Action(tool_name=tool_name, tool_input=tool_input)
