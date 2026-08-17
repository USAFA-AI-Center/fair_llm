# fairlib.modules.planning/simple_react_planner.py
"""The simplified ReAct planner for smaller or local models.

Same ReAct (Reason + Act) loop as ReActPlanner
(fairlib.modules.planning.react_planner), but the output contract is a
forgiving key-value format instead of strict JSON - the right choice for
smaller open-source models that struggle to emit perfect JSON on every turn.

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
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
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
from fairlib.modules.planning.simple_react_kv import match_simple_react_kv

logger = logging.getLogger(__name__)


class SimpleReActPlanner(BaseTextPlanner):
    """
    A simplified ReAct planner for smaller models, using key-value format.

    The class shell lives on BaseTextPlanner; this class supplies the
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
        *,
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

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_simplified_response depends on.

        Parser-coupled, so they live here in code rather than in the prompt
        file: editing them without editing the parser breaks every turn.
        The base merges them ahead of any builder content on every build.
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
                "The Action block contains EXACTLY two lines - the 'tool_name:' line, "
                "then the 'tool_input:' line - and nothing else. Never write the tool "
                "name and its input together on one line, and never add extra lines "
                "inside the Action block.\n\n"
                "WRONG (packed schema fields on one line):\n"
                "tool_input: host=ok-plc, port=502\n"
                "RIGHT (one scalar value, or use JSON for structured tools):\n"
                'tool_input: {"host": "ok-plc", "port": 502}\n\n'
                "==> IMPORTANT: Your response MUST end immediately after the 'tool_input:' line."
            )
        ]

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        return ToolInstruction(
            FINAL_ANSWER_TOOL,
            "Use this to provide the final answer when all steps are complete.",
        )

    def _resolve_user_input(
        self, history: List[Message], user_input: Optional[str]
    ) -> Optional[str]:
        # None is the loop's continuation signal; an explicit string, even
        # one the caller left oddly short, is a real user message and passes
        # through untouched.
        if user_input is None and history:
            # This prompt defaults to finishing but allows for multi-step tasks.
            # It explicitly asks the LLM to check the original request for remaining steps.
            return (
                "The last step was successful. Review the original user request in the history. "
                "If all parts of the original request have been fully addressed by the observations, "
                "your ONLY action is to use the 'final_answer' tool to summarize the final result. "
                "If there are still remaining steps in the original request, perform the very next one."
            )
        return user_input

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        return self._parse_simplified_response(response_text)

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the KV shape this planner's parser accepts.

        Matches the Example prompts in the default builder so the stored
        history reinforces the exact format the model is expected to emit.
        The final_answer case uses the same scaffolding as intermediate
        tool calls - otherwise a raw-prose assistant message at the end
        of the session would teach the model to drop the format on the
        next turn. A batch here is always a batch of one (this planner
        parses exactly one action per turn).

        A value the KV block cannot round-trip - a tool_input or final
        answer containing a newline (the parser reads tool_input to end
        of line), or a structured non-string tool_input - serializes
        through the parser's secondary JSON shape instead, so every
        stored turn reparses to the step that produced it.
        """
        if isinstance(step, FinalAnswer):
            if "\n" in step.text:
                return Message(
                    role="assistant",
                    content=json.dumps(
                        {
                            "thought": "(final answer)",
                            "action": {
                                "tool_name": FINAL_ANSWER_TOOL,
                                "tool_input": step.text,
                            },
                        }
                    ),
                )
            return Message(
                role="assistant",
                content=(
                    f"Thought: (final answer)\n"
                    f"Action:\n"
                    f"tool_name: {FINAL_ANSWER_TOOL}\n"
                    f"tool_input: {step.text}"
                ),
            )
        action = step.actions[0]
        tool_input = action.tool_input
        if not isinstance(tool_input, str) or "\n" in tool_input:
            return Message(
                role="assistant",
                content=json.dumps(
                    {
                        "thought": step.thought.text or "(empty thought)",
                        "action": {
                            "tool_name": action.tool_name,
                            "tool_input": tool_input,
                        },
                    },
                    default=str,
                ),
            )
        return Message(
            role="assistant",
            content=(
                f"Thought: {step.thought.text}\n"
                f"Action:\n"
                f"tool_name: {action.tool_name}\n"
                f"tool_input: {tool_input}"
            ),
        )

    def _parse_simplified_response(
        self, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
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
        if not isinstance(response_text, str):
            # A non-string reached the parser directly (the base preamble
            # guards the plan path, not direct callers). Typed, so the
            # retry loop still routes it.
            raise PlannerParseError(
                "SimpleReActPlanner: the completion was not text.",
                raw_output=repr(response_text),
            )

        thought_text: Optional[str] = None
        tool_name: Optional[str] = None
        tool_input: Optional[Union[str, dict]] = None

        # Prefer a leading JSON object over trailing KV scaffolding (same
        # hybrid guard as ReActPlanner) so a valid leading plan is not
        # hijacked by later Thought/Action lines.
        leading_loaded = try_load_leading_json_value(
            response_text,
            event_bus=getattr(self, "_event_bus", None),
            provider=getattr(self, "_provider", "mal"),
            emit_events=False,
        )
        if leading_loaded is not None:
            leading, retained_text = leading_loaded
            if isinstance(leading, dict):
                try:
                    thought_text = leading.get("thought")
                    action_data = leading.get("action") or {}
                    tool_name = action_data.get("tool_name")
                    tool_input = action_data.get("tool_input")
                    if not all(
                        [thought_text, action_data, tool_name, tool_input is not None]
                    ):
                        raise PlannerParseError(
                            "JSON response is missing required keys.",
                            raw_output=response_text,
                        )
                    emit_leading_json_recovered(
                        getattr(self, "_event_bus", None),
                        provider=getattr(self, "_provider", "mal"),
                        original=response_text,
                        retained=retained_text or response_text,
                    )
                except PlannerParseError:
                    raise
                except (KeyError, ValueError, AttributeError) as e:
                    raise PlannerParseError(
                        "SimpleReActPlanner: LLM response was valid JSON but "
                        "missing required keys. The planner contract requires "
                        "top-level 'thought' and an 'action' object containing "
                        "'tool_name' and 'tool_input'.",
                        raw_output=response_text,
                    ) from e

        if thought_text is None:
            kv_match = match_simple_react_kv(response_text)

            if kv_match is not None:
                thought_text, tool_name, tool_input = kv_match
            else:
                # Secondary accepted shape: JSON object.
                try:
                    response_data, leading_retained = (
                        load_json_with_degenerate_fallback(
                            response_text,
                            sanitizer_enabled=getattr(
                                self, "_sanitizer_enabled", False
                            ),
                            provider=getattr(self, "_provider", "mal"),
                            event_bus=getattr(self, "_event_bus", None),
                        )
                    )
                    thought_text = response_data.get("thought")
                    action_data = response_data.get("action") or {}
                    tool_name = action_data.get("tool_name")
                    tool_input = action_data.get("tool_input")
                    if not all(
                        [thought_text, action_data, tool_name, tool_input is not None]
                    ):
                        raise PlannerParseError(
                            "JSON response is missing required keys.",
                            raw_output=response_text,
                        )
                    emit_leading_json_recovered(
                        getattr(self, "_event_bus", None),
                        provider=getattr(self, "_provider", "mal"),
                        original=response_text,
                        retained=leading_retained or response_text,
                    )
                except (
                    json.JSONDecodeError,
                    KeyError,
                    ValueError,
                    AttributeError,
                ) as e:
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

        # The KV regex always yields strings, but the JSON fallback may carry
        # non-string values (a numeric thought, a structured tool_input).
        # Mirror ReActPlanner: coerce names and thoughts to text, pass a
        # structured tool_input through untouched - a bare .strip() here
        # would escape as an untyped AttributeError past the retry loop.
        thought_text = str(thought_text).strip()
        tool_name = str(tool_name).strip()
        if isinstance(tool_input, str):
            tool_input = tool_input.strip()
            if not self._is_final_answer_name(
                tool_name
            ) and self._should_repair_kv_tool_input(tool_name):
                registry = getattr(self, "_tool_registry", None)
                tool_input = repair_mangled_kv_tool_input(
                    tool_input,
                    event_bus=getattr(self, "_event_bus", None),
                    provider=getattr(self, "_provider", "mal"),
                    tool_name=tool_name,
                    allowed_keys=allowed_keys_for_tool(tool_name, registry),
                )
        elif isinstance(tool_input, dict) and not self._is_final_answer_name(tool_name):
            registry = getattr(self, "_tool_registry", None)
            tool_input = filter_tool_input_to_schema(
                tool_input,
                allowed_keys_for_tool(tool_name, registry),
            )

        if not tool_name:
            raise PlannerParseError(
                "SimpleReActPlanner: parsed action block was missing a "
                "tool_name. Every Action must specify a non-empty "
                "'tool_name'.",
                raw_output=response_text,
            )

        thought = Thought(text=thought_text)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(
                text=tool_input if isinstance(tool_input, str) else str(tool_input)
            )
        return ToolCallBatch(
            thought=thought,
            actions=(Action(tool_name=tool_name, tool_input=tool_input),),
        )
