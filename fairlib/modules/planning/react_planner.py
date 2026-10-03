# fairlib.modules.planning/react_planner.py
"""The standard ReAct planner for powerful, JSON-compliant models.

The model answers every turn with a single JSON object carrying a 'thought'
string and an 'action' object. Smaller or local models are better served by
SimpleReActPlanner, which asks for a forgiving key-value format.

A reply in SimpleReAct's key-value format is not read: it is refused with
PlannerParseError. JSON loading on the lenient path also extracts the first
balanced object so role prefixes and trailing sibling objects from local
chat models still parse.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

import json
from typing import List, Optional, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.events import LeadingJsonRecoveredEvent, ReplyFormat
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
from fairlib.core.prompts.schema_render import render_schema_example
from fairlib.core.tool_input_schema import FinalAnswerInput
from fairlib.modules.planning.base_text_planner import (
    BaseTextPlanner,
    final_answer_text,
    final_answer_tool_input,
    json_format_instructions,
)
from fairlib.modules.planning.json_recovery import (
    emit_leading_json_recovered,
    event_text,
    load_json_with_degenerate_fallback,
    try_load_leading_json_value,
)
from fairlib.modules.planning.simple_react_kv import (
    foreign_final_answer_refusal,
    writes_foreign_final_answer,
)

logger = get_logger(__name__)


class ReActPlanner(BaseTextPlanner):
    """The standard ReAct planner for JSON-compliant models.

    BaseTextPlanner owns the class shell; this class supplies the JSON
    format rules and parser. A custom prompt_builder has the
    mandatory JSON format instructions merged automatically, so
    role_definition and examples can be customized without breaking
    parsing.
    """

    # The base tool_registry setter rejects None: a ReAct planner without
    # tools is a miswiring.
    _registry_required = True

    # Every call, on either path, asks for the JSON action object.
    _text_reply_format = ReplyFormat.JSON_ACTION

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
        sanitizer_enabled: Optional[bool] = None,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
        *,
        constrained_decoding: Optional[bool] = None,
        tool_input_mode: Optional[str] = None,
    ):
        """Build the planner; see BaseTextPlanner for the keywords."""
        super().__init__(
            llm,
            tool_registry,
            prompt_builder,
            sanitizer_enabled=sanitizer_enabled,
            provider=provider,
            stream=stream,
            constrained_decoding=constrained_decoding,
            tool_input_mode=tool_input_mode,
        )

    def _strip_tool_input(self, tool_name: str, tool_input: object) -> object:
        """Strip a string tool_input; any other value passes through as written.

        A final answer passes through untouched. A dict keeps every key the
        model wrote: the executor refuses a key the tool does not declare.
        A string goes to the executor as written.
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
        builder content, so the contract cannot be customized away. The
        rules state the one-JSON-object reply once; a constrained call
        renders the same rules.
        """
        return json_format_instructions()

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        return self._parse_json_response(response_text)

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the JSON shape this planner's parser accepts.

        Stored history then reinforces the format the model is expected to
        emit. A batch here is always a batch of one, serialized to the
        single-action payload the prompt teaches. A final answer is stored
        as its {"text": "..."} input (final_answer_tool_input), so it
        reparses to the same text. The JSON is written on one line.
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

        if not tool_name:
            raise PlannerParseError(
                "The 'action' object is missing its 'tool_name'.",
                raw_output=response_text,
            )

        thought = Thought(text=str(thought_text))
        # The sentinel comparison strips whitespace, so a padded tool name
        # must dispatch equally cleanly instead of missing the registry.
        tool_name = str(tool_name).strip()
        if tool_input is None:
            # A missing or null tool_input is {} for a tool with no input
            # fields and refused, naming the input, for any other.
            tool_input = self._lenient_tool_input(tool_name, response_text)
        tool_input = self._strip_tool_input(tool_name, tool_input)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(text=final_answer_text(tool_input, response_text))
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
        recovered.

        Raises:
            PlannerParseError: when the response is not valid JSON and not
                recoverable as leading JSON, is not a JSON object, or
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
                # A non-object leading value falls through to the generic
                # JSON error.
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
                        '"final_answer", "tool_input": '
                        f"{render_schema_example(FinalAnswerInput)}}}"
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
