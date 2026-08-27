# fairlib.modules.planning/multi_action_planner.py
"""
Multi-action ReAct planner.

A planner whose per-turn output can carry several tool calls under one Thought,
so an agent can issue independent tool calls in a single turn and let the
executor dispatch them side-effect-aware (read-only calls in parallel, mutating
and external calls as sequential barriers). It is the producer that makes the
batch path in SimpleAgent load-bearing.

The contract is JSON: one object with a 'thought' string and an 'actions' array,
each element an object with 'tool_name' and 'tool_input'. A turn with one element
returns a ToolCallBatch like any other - a single-action turn is a batch of
one, and every turn takes the agent loop's one dispatch path. The final
answer is a single action whose tool_name is 'final_answer'.

This is a text planner - it emits actions from one completion and needs no
provider-native tool-calling, so the demo runs on a local model. Normalizing a
provider's native tool_calls into actions at the MAL boundary is a separate,
future capability; the contract here already accepts N actions regardless of
where they originate.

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
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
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
)

logger = logging.getLogger(__name__)


class MultiActionReActPlanner(BaseTextPlanner):
    """A ReAct planner that can issue several independent tool calls per turn.

    Returns a ToolCallBatch for every tool-calling turn (a single-call turn
    is a batch of one) and a FinalAnswer when the model emits the
    'final_answer' action. If a custom prompt_builder is provided, the mandatory
    JSON format instructions are merged so the parser stays compatible.
    """

    # Enforced by the base tool_registry setter: None is rejected at
    # construction and on any later re-assignment.
    _registry_required = True

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
        max_actions_per_turn: Optional[int] = None,
        sanitizer_enabled: Optional[bool] = None,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
    ):
        # Fall back to the centralized config so the per-turn ceiling lives
        # in the Pydantic schema, not in ad-hoc call sites. The ceiling is
        # int()'d downstream, so required=True turns a missing value into a
        # typed ConfigurationError rather than a raw conversion TypeError.
        from fairlib.core.config import resolve_setting

        max_actions_per_turn = resolve_setting(
            max_actions_per_turn,
            "tool_dispatch",
            "max_actions_per_turn",
            required=True,
        )
        # Resolved before the base constructor runs: _mandatory_instructions
        # states the ceiling to the model, so the limit the parser enforces
        # is one the model was actually told.
        ceiling = max(1, int(max_actions_per_turn))
        super().__init__(
            llm,
            tool_registry,
            prompt_builder,
            sanitizer_enabled=sanitizer_enabled,
            provider=provider,
            stream=stream,
        )
        self.max_actions_per_turn = ceiling
        self._max_actions_per_turn = ceiling

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_multi_action_response depends on.

        Parser-coupled, so they live here in code rather than in the prompt
        file: the parser and the agent dispatch boundary both reject an
        oversized turn, and a ceiling the prompt never mentions cannot be
        self-corrected. The ceiling is frozen at construction because the
        prepared prompt is cached and this hook is not part of the cache key.
        """
        return [
            FormatInstruction(
                "# --- RESPONSE FORMAT (MANDATORY JSON) ---\n"
                "Your entire response MUST be a single, valid JSON object with exactly "
                "two top-level keys: 'thought' and 'actions'.\n\n"
                "1.  thought: a string explaining your reasoning for this turn.\n"
                "2.  actions: a non-empty array. Each element is an object with "
                "'tool_name' (string) and 'tool_input' (string).\n\n"
                "Put SEVERAL actions in the array only when they are INDEPENDENT and "
                "could run at the same time (for example, several lookups that do not "
                "depend on each other's result). If one action's input depends on "
                "another's result, emit just that one action this turn and wait for "
                f"its Observation. Never issue more than {self._max_actions_per_turn} "
                "actions in one turn; split larger work across turns. To finish, "
                "emit a single action whose tool_name is 'final_answer' and whose "
                "tool_input is the complete answer."
            ),
            FormatInstruction(
                "# --- JSON RULES ---\n"
                "- ALWAYS use double quotes for all keys and string values.\n"
                "- Do NOT include any text or markdown (like ```json) outside the JSON object.\n"
                "- 'final_answer' must be the only action in the array when you use it."
            ),
        ]

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        return ToolInstruction(
            FINAL_ANSWER_TOOL,
            "Use this as the only action to provide the final answer when the task is complete.",
        )

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a step as the JSON shape this planner's parser round-trips."""
        if isinstance(step, FinalAnswer):
            payload = {
                "thought": "(final answer)",
                "actions": [{"tool_name": FINAL_ANSWER_TOOL, "tool_input": step.text}],
            }
        else:
            payload = {
                "thought": step.thought.text,
                "actions": [
                    {"tool_name": a.tool_name, "tool_input": a.tool_input}
                    for a in step.actions
                ],
            }
        return self._dump_turn(payload)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: Optional[str] = None
    ) -> Message:
        """Tag each observation with its tool so N results pair to N calls.

        The tag sits AFTER the "Observation: " marker, and the metadata
        marker rides along: memory sanitation and the summarization tail
        walk-back recognize observations by the marker (or by the bare
        prefix), so dropping either would silently hide these
        messages from summarization in long sessions.
        """
        # role="system" text shape; tool_call_id belongs only on role="tool"
        # (see the base contract), so it is not carried here.
        return Message(
            role="system",
            content=f"{OBSERVATION_PREFIX}[{tool_name}] {observation}",
            metadata={OBSERVATION_MARKER_KEY: True},
        )

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the JSON multi-action response under the strict contract.

        Expects a single JSON object with a 'thought' string and a non-empty
        'actions' array, each element carrying 'tool_name' and 'tool_input'.
        Every tool-calling turn returns a ToolCallBatch (one element is a
        batch of one); a single 'final_answer' action returns a FinalAnswer.

        Raises:
            PlannerParseError: on invalid JSON, a missing thought or actions,
                an empty actions array, more actions than
                max_actions_per_turn, a malformed action, or 'final_answer'
                mixed with other actions. A missing or non-string completion
                is rejected upstream by the base parse preamble. The original
                text is preserved on raw_output (the error type caps it).
        """
        try:
            data, leading_retained = load_json_with_degenerate_fallback(
                response_text,
                sanitizer_enabled=getattr(self, "_sanitizer_enabled", False),
                provider=getattr(self, "_provider", "mal"),
                event_bus=getattr(self, "_event_bus", None),
            )
        except (json.JSONDecodeError, AttributeError) as exc:
            # AttributeError: a non-string reached the parser directly (the
            # base preamble guards the plan path, not direct callers) -
            # .strip() on None. Typed, so the retry loop still routes it.
            logger.warning("MultiActionReActPlanner: response was not valid JSON.")
            raise PlannerParseError(
                "MultiActionReActPlanner: LLM response was not valid JSON. The "
                "contract requires a single JSON object with a 'thought' string "
                "and a non-empty 'actions' array.",
                raw_output=repr(response_text)
                if not isinstance(response_text, str)
                else response_text,
            ) from exc

        if not isinstance(data, dict):
            raise PlannerParseError(
                "MultiActionReActPlanner: top-level JSON must be an object.",
                raw_output=response_text,
            )

        thought_text = data.get("thought")
        actions_data = data.get("actions")
        # An empty thought string is a usable turn; only a missing thought is a
        # contract violation, matching the tool_input is-None rule below.
        if (
            thought_text is None
            or not isinstance(actions_data, list)
            or not actions_data
        ):
            raise PlannerParseError(
                "MultiActionReActPlanner: response is missing 'thought' or a "
                "non-empty 'actions' array.",
                raw_output=response_text,
            )

        # Enforce the per-turn ceiling before any element is examined, so an
        # oversized turn costs one length check, never a walk of the payload.
        if len(actions_data) > self._max_actions_per_turn:
            raise PlannerParseError(
                "MultiActionReActPlanner: the turn requested "
                f"{len(actions_data)} actions but max_actions_per_turn is "
                f"{self._max_actions_per_turn}.",
                raw_output=response_text,
            )

        parsed: List[Action] = []
        for element in actions_data:
            if not isinstance(element, dict):
                raise PlannerParseError(
                    "MultiActionReActPlanner: every element of 'actions' must be "
                    "an object with 'tool_name' and 'tool_input'.",
                    raw_output=response_text,
                )
            tool_name = element.get("tool_name")
            tool_input = element.get("tool_input")
            if not tool_name or tool_input is None:
                raise PlannerParseError(
                    "MultiActionReActPlanner: an action is missing 'tool_name' "
                    "or 'tool_input'.",
                    raw_output=response_text,
                )
            if not isinstance(tool_name, str):
                raise PlannerParseError(
                    "MultiActionReActPlanner: 'tool_name' must be a string, "
                    f"got {type(tool_name).__name__}.",
                    raw_output=response_text,
                )
            # Strip tool_name whitespace: the sentinel comparison strips, so
            # a padded tool name must dispatch equally cleanly instead of
            # missing the registry.
            parsed.append(Action(tool_name=tool_name.strip(), tool_input=tool_input))

        thought = Thought(text=str(thought_text))

        final_answers = [a for a in parsed if self._is_final_answer_name(a.tool_name)]
        if final_answers:
            if len(parsed) != 1:
                raise PlannerParseError(
                    "MultiActionReActPlanner: 'final_answer' must be the only "
                    "action in the turn; it cannot be batched with tool calls.",
                    raw_output=response_text,
                )
            emit_leading_json_recovered(
                getattr(self, "_event_bus", None),
                provider=getattr(self, "_provider", "mal"),
                original=response_text,
                retained=leading_retained or response_text,
            )
            return FinalAnswer(text=str(final_answers[0].tool_input))

        emit_leading_json_recovered(
            getattr(self, "_event_bus", None),
            provider=getattr(self, "_provider", "mal"),
            original=response_text,
            retained=leading_retained or response_text,
        )
        return ToolCallBatch(thought=thought, actions=tuple(parsed))
