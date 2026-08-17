# fairlib.modules.planning/react_planner.py
"""The standard ReAct planner for powerful, JSON-compliant models.

Implements the ReAct (Reason + Act) pattern with a strict-JSON output
contract: the model answers every turn with a single JSON object carrying a
'thought' string and an 'action' object. Best for high-end models that
reliably adhere to complex formatting rules; smaller or local models are
better served by SimpleReActPlanner (fairlib.modules.planning
.simple_react_planner), which asks for a forgiving key-value format instead.

When a weak local model ignores the JSON contract and emits SimpleReAct-style
Thought/Action key-value text instead, this planner accepts that shape as a
resilience fallback after JSON parse fails (and applies the same gated
comma-KV tool_input repair used by SimpleReActPlanner). Shared JSON loading
also extracts the first balanced object so role prefixes (e.g. 'assistant')
and trailing sibling objects from local chat models still parse.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here,
next to the parser that depends on them.
"""

import json
import logging
from typing import List, Optional, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.events import LeadingJsonRecoveredEvent, PlannerKvFallbackEvent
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
from fairlib.modules.planning.json_recovery import (
    emit_leading_json_recovered,
    load_json_with_degenerate_fallback,
    try_load_leading_json_value,
)
from fairlib.modules.planning.kv_repair import (
    allowed_keys_for_tool,
    filter_tool_input_to_schema,
    repair_mangled_kv_tool_input,
    should_repair_kv_tool_input,
)
from fairlib.modules.planning.simple_react_kv import (
    match_simple_react_kv,
    simple_react_kv_tool_input_remainder,
)

logger = logging.getLogger(__name__)


class ReActPlanner(BaseTextPlanner):
    """
    The standard ReAct planner, designed for powerful, JSON-compliant models.
    It uses the native chat format to communicate with the LLM.

    The class shell (builder property, mandatory-instruction merge, plan/
    aplan shim, parse preamble, prompt cache) lives on BaseTextPlanner;
    this class supplies the JSON prompt content and parser.

    Primary contract is JSON. As a resilience fallback for weak local models,
    SimpleReAct-style KV blocks are accepted when JSON parsing fails.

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

    def _should_repair_kv_tool_input(self, tool_name: str) -> bool:
        """Only repair KV blobs for tools with multi-field structured schemas."""
        return should_repair_kv_tool_input(
            tool_name, getattr(self, "_tool_registry", None)
        )

    def _maybe_repair_tool_input(self, tool_name: str, tool_input: object) -> object:
        if self._is_final_answer_name(tool_name):
            return tool_input
        registry = getattr(self, "_tool_registry", None)
        allowed = allowed_keys_for_tool(tool_name, registry)
        if isinstance(tool_input, dict):
            return filter_tool_input_to_schema(tool_input, allowed)
        if not isinstance(tool_input, str):
            return tool_input
        tool_input = tool_input.strip()
        if self._should_repair_kv_tool_input(tool_name):
            return repair_mangled_kv_tool_input(
                tool_input,
                event_bus=getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                tool_name=tool_name,
                allowed_keys=allowed,
            )
        return tool_input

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

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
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
        thought_text, tool_name, tool_input = kv_match
        thought_text = str(thought_text).strip()
        tool_name = str(tool_name).strip()
        if not tool_name:
            return None
        if self._is_final_answer_name(tool_name):
            # Multi-line final answers: keep everything after tool_input:.
            remainder = simple_react_kv_tool_input_remainder(
                response_text, anchored=True
            )
            if remainder is not None:
                tool_input = remainder
            self._emit_or_log_kv_fallback(response_text, tool_name)
            return FinalAnswer(
                text=tool_input if isinstance(tool_input, str) else str(tool_input)
            )
        tool_input = self._maybe_repair_tool_input(tool_name, tool_input)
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
                    original_text=response_text[:500],
                )
            )
            return
        logger.info(
            "ReActPlanner: accepted SimpleReAct-style KV fallback "
            "after JSON failure (%s).",
            tool_name,
        )

    def _step_from_react_json_data(
        self, response_data: object, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
        """Build a plan step from a parsed ReAct JSON object (shared paths)."""
        if not isinstance(response_data, dict):
            raise PlannerParseError(
                "ReActPlanner: LLM response was valid JSON but not an object. "
                "The planner contract requires a JSON object with top-level "
                "'thought' and 'action' keys.",
                raw_output=response_text,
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
        tool_input = self._maybe_repair_tool_input(tool_name, tool_input)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(text=str(tool_input))

        return ToolCallBatch(
            thought=thought,
            actions=(Action(tool_name=tool_name, tool_input=tool_input),),
        )

    def _parse_json_response(
        self, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the JSON response under the ReAct contract.

        Expects a single JSON object with a top-level 'thought' string and
        an 'action' object containing 'tool_name' and 'tool_input'. When the
        full string is not valid JSON, a leading JSON object is recovered
        before SimpleReAct-style KV fallback (so trailing KV cannot hijack a
        valid leading ReAct object). Any other deviation raises
        PlannerParseError so the agent's retry loop can re-prompt the model.

        Raises:
            PlannerParseError: when the response is not valid JSON (and not
                recoverable as leading JSON or KV), is not a JSON object, or
                is missing required keys. The response text rides on the
                error's raw_output attribute (capped at PLANNER_RAW_OUTPUT_MAX
                by the error type).
        """
        try:
            response_data, leading_retained = load_json_with_degenerate_fallback(
                response_text,
                sanitizer_enabled=getattr(self, "_sanitizer_enabled", False),
                provider=getattr(self, "_provider", "mal"),
                event_bus=getattr(self, "_event_bus", None),
            )
            step = self._step_from_react_json_data(response_data, response_text)
            emit_leading_json_recovered(
                getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                original=response_text,
                retained=leading_retained or response_text,
            )
            return step

        except json.JSONDecodeError as e:
            # Prefer a leading JSON object over KV when both appear: otherwise
            # trailing Thought/Action scaffolding hijacks the intended action.
            leading_loaded = try_load_leading_json_value(
                response_text,
                event_bus=getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                emit_events=False,
            )
            if leading_loaded is not None:
                leading, retained_text = leading_loaded
                if isinstance(leading, dict):
                    # Object-shaped leading JSON: surface the specific
                    # contract error rather than claiming "not valid JSON".
                    try:
                        step = self._step_from_react_json_data(
                            leading, response_text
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
                                original_text=response_text[:500],
                            )
                        )
                    return step
                # Leading value is not object-shaped; fall through to KV
                # or the generic JSON error without claiming recovery.
            kv_step = self._parse_kv_fallback(response_text)
            if kv_step is not None:
                return kv_step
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
