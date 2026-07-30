# fairlib.modules.planning/react_planner.py
"""The standard ReAct planner for powerful, JSON-compliant models.

Implements the ReAct (Reason + Act) pattern with a strict-JSON output
contract: the model answers every turn with a single JSON object carrying a
'thought' string and an 'action' object. Best for high-end models that
reliably adhere to complex formatting rules; smaller or local models are
better served by SimpleReActPlanner (fairlib.modules.planning
.simple_react_planner), which asks for a forgiving key-value format instead.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here,
next to the parser that depends on them.
"""
import json
import logging
from typing import List, Optional, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.prompts import FormatInstruction, PromptBuilder
from fairlib.modules.planning.base_text_planner import (
    BaseTextPlanner,
)
from fairlib.modules.planning.parse_helpers import load_json_with_degenerate_fallback

logger = logging.getLogger(__name__)


class ReActPlanner(BaseTextPlanner):
    """
    The standard ReAct planner, designed for powerful, JSON-compliant models.
    It uses the native chat format to communicate with the LLM.

    The class shell (builder property, mandatory-instruction merge, plan/
    aplan shim, parse preamble, prompt cache) lives on BaseTextPlanner;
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
        sanitizer_enabled: Optional[bool] = None,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
    ):
        super().__init__(
            llm,
            tool_registry,
            prompt_builder,
            sanitizer_enabled=sanitizer_enabled,
            provider=provider,
            stream=stream,
        )

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_json_response depends on.

        Parser-coupled, so they live here in code rather than in the prompt
        file: editing them without editing the parser breaks every turn.
        The base merges them ahead of any builder content on every build,
        for the default and user builders alike, so the parser contract
        cannot be customized away.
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
                "- Do NOT include any text or markdown formatting (like ```json) outside of the main JSON object.\n"
                "- The FIRST character of your response is '{' and the LAST character is '}'. "
                "No introduction, no explanation, no 'Here is the JSON' - the JSON object is the entire response."
            ),
            FormatInstruction(
                "# --- ABSOLUTE RULE ---\n"
                "Under NO circumstances should you ever respond with anything other than the JSON object described above. Your adherence to this format is non-negotiable."
            ),
        ]

    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
        return self._parse_json_response(response_text)

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the JSON shape this planner's parser accepts.

        Mirrors the Example prompts in the default builder so the stored
        history reinforces the format the model is expected to emit. A
        batch here is always a batch of one (this planner parses exactly
        one action per turn), and it serializes to the single-"action"
        payload the prompt teaches, so stored memory bytes match what the
        model reads in its examples.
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
            action = step.actions[0]
            payload = {
                "thought": step.thought.text,
                "action": {
                    "tool_name": action.tool_name,
                    "tool_input": action.tool_input,
                },
            }
        return self._dump_turn(payload)

    def _parse_json_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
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
            response_data = load_json_with_degenerate_fallback(
                response_text,
                sanitizer_enabled=getattr(self, "_sanitizer_enabled", False),
                provider=getattr(self, "_provider", "mal"),
                event_bus=getattr(self, "_event_bus", None),
            )
            thought_text = response_data.get("thought")
            action_data = response_data.get("action")

            # Only a MISSING thought is a contract violation; an empty
            # thought string is accepted, matching MultiActionReActPlanner.
            if thought_text is None or not action_data:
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
            # Strip tool_name whitespace: the sentinel comparison strips, so
            # " Final_Answer " finishes cleanly - a padded tool name must
            # dispatch equally cleanly instead of missing the registry.
            tool_name = str(tool_name).strip()

            if self._is_final_answer_name(tool_name):
                return FinalAnswer(text=str(tool_input))

            return ToolCallBatch(
                thought=thought,
                actions=(Action(tool_name=tool_name, tool_input=tool_input),),
            )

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
