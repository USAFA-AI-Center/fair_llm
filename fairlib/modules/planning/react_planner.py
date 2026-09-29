# fairlib.modules.planning/react_planner.py
"""The standard ReAct planner for powerful, JSON-compliant models.

The model answers every turn with a single JSON object carrying a 'thought'
string and an 'action' object. Smaller or local models are better served by
SimpleReActPlanner, which asks for a forgiving key-value format.

When a model ignores the JSON contract and emits SimpleReAct-style
Thought/Action text instead, this planner accepts that shape as a fallback
after the JSON parse fails; tool_input field renderings are read for every
text planner by BaseTextPlanner. JSON loading also extracts the first
balanced object so role prefixes and trailing sibling objects from local
chat models still parse.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

import json
from typing import List, Optional, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.events import LeadingJsonRecoveredEvent, PlannerKvFallbackEvent
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import NO_ESCAPE_MIX, EscapeMix
from fairlib.core.log import get_logger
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
    FINAL_ANSWER_INPUT_RULE,
    BaseTextPlanner,
    final_answer_text,
    final_answer_tool_input,
)
from fairlib.modules.planning.json_recovery import (
    emit_leading_json_recovered,
    event_text,
    load_json_with_degenerate_fallback,
    try_load_leading_json_value,
)
from fairlib.modules.planning.simple_react_kv import (
    foreign_final_answer_refusal,
    match_simple_react_kv,
    writes_foreign_final_answer,
)

logger = get_logger(__name__)


class ReActPlanner(BaseTextPlanner):
    """The standard ReAct planner for JSON-compliant models.

    BaseTextPlanner owns the class shell; this class supplies the JSON
    format rules and parser, with SimpleReAct-style KV blocks accepted as
    a fallback when JSON parsing fails. A custom prompt_builder has the
    mandatory JSON format instructions merged automatically, so
    role_definition and examples can be customized without breaking
    parsing.
    """

    # The base tool_registry setter rejects None: a ReAct planner without
    # tools is a miswiring.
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

    def _strip_tool_input(self, tool_name: str, tool_input: object) -> object:
        """Strip a string tool_input; any other value passes through as written.

        A final answer passes through untouched. A dict keeps every key the
        model wrote: the executor refuses a key the tool does not declare.
        Field text in a string is read later, for every text planner, by
        BaseTextPlanner.
        """
        if self._is_final_answer_name(tool_name):
            return tool_input
        if isinstance(tool_input, str):
            return tool_input.strip()
        return tool_input

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_json_response depends on.

        They live in code next to the parser because editing one without
        the other breaks every turn. The base merges them ahead of any
        builder content, so the contract cannot be customized away.
        """
        return [
            FormatInstruction(
                "# --- RESPONSE FORMAT (MANDATORY JSON) ---\n"
                "Your entire response MUST be a single, valid JSON object.\n"
                "This JSON object MUST have exactly two top-level keys: 'thought' and 'action'.\n\n"
                "1.  `thought`: A string explaining your reasoning for the current step.\n"
                "2.  `action`: An object containing the tool you will use, with two keys:\n"
                "    -   `tool_name`: The string name of the tool to use, exactly as the tool list names it; 'final_answer' ends the task.\n"
                "    -   `tool_input`: The input for that tool: a JSON object mapping the "
                "tool's input field names to values, or the value itself for a tool with "
                f"one input field. {FINAL_ANSWER_INPUT_RULE}",
                name="response_format",
            ),
            FormatInstruction(
                "# --- JSON RULES ---\n"
                "- ALWAYS use double quotes for all keys and string values.\n"
                "- Do NOT include any text or markdown formatting (like ```json) outside of the main JSON object.\n"
                "- The FIRST character of your response is '{' and the LAST character is '}'. "
                "No introduction, no explanation, no 'Here is the JSON' - the JSON object is the entire response.",
                name="json_rules",
            ),
            FormatInstruction(
                "# --- ABSOLUTE RULE ---\n"
                "Under NO circumstances should you ever respond with anything other than the JSON object described above. Your adherence to this format is non-negotiable.",
                name="absolute_rule",
            ),
        ]

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        return self._parse_json_response(response_text)

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the JSON shape this planner's parser accepts.

        Stored history then reinforces the format the model is expected to
        emit. A batch here is always a batch of one, serialized to the
        single-action payload the prompt teaches. A final answer is stored
        through final_answer_tool_input, so it reparses to the same text.
        """
        if isinstance(step, FinalAnswer):
            payload = {
                "thought": "(final answer)",
                "action": {
                    "tool_name": FINAL_ANSWER_TOOL,
                    "tool_input": final_answer_tool_input(step.text),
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
        return self._dump_turn(payload, usage=step.usage)

    def _parse_kv_fallback(
        self, response_text: str
    ) -> Optional[Union[FinalAnswer, ToolCallBatch]]:
        """Accept SimpleReAct KV when the model ignored the JSON contract.

        Anchored at response start (after an optional chat role prefix) so a
        mid-prose description of the format cannot dispatch a tool. Emits
        PlannerKvFallbackEvent when acceptance succeeds.
        """
        kv_match = match_simple_react_kv(response_text, anchored=True)
        if kv_match is None:
            return None
        thought_text = kv_match.thought
        tool_name = kv_match.tool_name
        if not tool_name:
            return None
        if self._is_final_answer_name(tool_name):
            # Multi-line final answers: keep everything after tool_input:.
            remainder = kv_match.tool_input_remainder()
            # A body of whitespace only is empty, as the anchored stream
            # filter sends it; any other body keeps its edges.
            self._emit_or_log_kv_fallback(response_text, tool_name)
            return FinalAnswer(
                text=final_answer_text(remainder if remainder.strip() else "")
            )
        tool_input = kv_match.tool_input_value(self._tool_schema(tool_name))
        tool_input = self._strip_tool_input(tool_name, tool_input)
        self._emit_or_log_kv_fallback(response_text, tool_name)
        return ToolCallBatch(
            thought=Thought(text=thought_text),
            actions=(Action(tool_name=tool_name, tool_input=tool_input),),
        )

    def _emit_or_log_kv_fallback(self, response_text: str, tool_name: str) -> None:
        """Trace KV-fallback acceptance on the bus, or log when none is bound."""
        event_bus = getattr(self, "_event_bus", None)
        if event_bus is not None:
            event_bus.emit(
                PlannerKvFallbackEvent(
                    provider=getattr(self, "_provider", "mal"),
                    original_length=len(response_text),
                    tool_name=tool_name,
                    original_text=event_text(response_text),
                )
            )
            return
        logger.info(
            "ReActPlanner: accepted SimpleReAct-style KV fallback "
            "after JSON failure (%s).",
            tool_name,
        )

    def _step_from_react_json_data(
        self,
        response_data: object,
        response_text: str,
        escapes: EscapeMix = NO_ESCAPE_MIX,
    ) -> Union[FinalAnswer, ToolCallBatch]:
        """Build a plan step from a parsed ReAct JSON object (shared paths).

        A tool call whose tool_input mixes literal backslashes with decoded
        escapes (escapes, from the read) is refused; a final answer is not.
        """
        if not isinstance(response_data, dict):
            raise PlannerParseError(
                "ReActPlanner: LLM response was valid JSON but not an object. "
                "The planner contract requires a JSON object with top-level "
                "'thought' and 'action' keys.",
                raw_output=response_text,
            )
        thought_text = response_data.get("thought")
        action_data = response_data.get("action")

        # Only a missing thought is a contract violation; an empty string
        # is accepted.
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
        # The sentinel comparison strips whitespace, so a padded tool name
        # must dispatch equally cleanly instead of missing the registry.
        tool_name = str(tool_name).strip()
        tool_input = self._strip_tool_input(tool_name, tool_input)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(text=final_answer_text(tool_input))
        self._refuse_mixed_tool_input(escapes, ("action", "tool_input"), response_text)

        return ToolCallBatch(
            thought=thought,
            actions=(Action(tool_name=tool_name, tool_input=tool_input),),
        )

    def _parse_json_response(
        self, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the JSON response under the ReAct contract.

        Expects a single JSON object with a top-level 'thought' string and
        an 'action' object containing 'tool_name' and 'tool_input'. When
        the full string is not valid JSON, a leading JSON object is
        recovered before the KV fallback so trailing KV cannot hijack a
        valid leading object.

        Raises:
            PlannerParseError: when the response is not valid JSON and not
                recoverable as leading JSON or KV, is not a JSON object, or
                is missing required keys. The response text rides on
                raw_output.
        """
        try:
            response_data, leading_retained, escapes = (
                load_json_with_degenerate_fallback(
                    response_text,
                    sanitizer_enabled=getattr(self, "_sanitizer_enabled", False),
                    provider=getattr(self, "_provider", "mal"),
                    event_bus=getattr(self, "_event_bus", None),
                )
            )
            step = self._step_from_react_json_data(
                response_data, response_text, escapes
            )
            emit_leading_json_recovered(
                getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                original=response_text,
                retained=leading_retained or response_text,
            )
            return step

        except json.JSONDecodeError as e:
            # Prefer a leading JSON object over KV so trailing Thought/Action
            # scaffolding cannot hijack the intended action.
            leading_loaded = try_load_leading_json_value(
                response_text,
                event_bus=getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                emit_events=False,
            )
            if leading_loaded is not None:
                leading, retained_text, leading_escapes = leading_loaded
                if isinstance(leading, dict):
                    # Surface the specific contract error rather than
                    # claiming the response was not valid JSON.
                    try:
                        step = self._step_from_react_json_data(
                            leading, response_text, leading_escapes
                        )
                    except PlannerParseError:
                        raise
                    except (KeyError, TypeError, AttributeError) as shape_err:
                        raise PlannerParseError(
                            "ReActPlanner: LLM response was valid JSON but "
                            "missing required keys. The planner contract "
                            "requires top-level 'thought' and an 'action' "
                            "object containing 'tool_name' and 'tool_input'.",
                            raw_output=response_text,
                        ) from shape_err
                    event_bus = getattr(self, "_event_bus", None)
                    if event_bus is not None and retained_text != response_text:
                        event_bus.emit(
                            LeadingJsonRecoveredEvent(
                                provider=getattr(self, "_provider", "mal"),
                                original_length=len(response_text),
                                retained_length=len(retained_text),
                                original_text=event_text(response_text),
                            )
                        )
                    return step
                # A non-object leading value falls through to KV or the
                # generic JSON error.
            kv_step = self._parse_kv_fallback(response_text)
            if kv_step is not None:
                return kv_step
            logger.warning("ReActPlanner: LLM response was not valid JSON.")
            message = (
                "ReActPlanner: LLM response was not valid JSON. The planner "
                "contract requires a single JSON object with top-level "
                "'thought' (string) and 'action' (object) keys."
            )
            if writes_foreign_final_answer(response_text):
                message = (
                    foreign_final_answer_refusal(
                        'a final answer is the action {"tool_name": '
                        '"final_answer", "tool_input": "<the answer>"}'
                    )
                    + " "
                    + message
                )
            raise PlannerParseError(message, raw_output=response_text) from e

        except (KeyError, TypeError, AttributeError) as e:
            # AttributeError covers valid JSON of the wrong shape: a bare
            # list, string, or null, or a string where the 'action' object
            # should be.
            logger.warning("ReActPlanner: LLM response was missing required keys.")
            raise PlannerParseError(
                "ReActPlanner: LLM response was valid JSON but missing "
                "required keys. The planner contract requires top-level "
                "'thought' and an 'action' object containing 'tool_name' "
                "and 'tool_input'.",
                raw_output=response_text,
            ) from e
