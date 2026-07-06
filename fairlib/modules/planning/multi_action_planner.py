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
returns the plain (Thought, Action) tuple, so single-tool turns take the agent
loop's one-call path unchanged; a turn with several elements returns a
ToolCallBatch. The final answer is a single action whose tool_name is
'final_answer'.

This is a text planner - it emits actions from one completion and needs no
provider-native tool-calling, so the demo runs on a local model. Normalizing a
provider's native tool_calls into actions at the MAL boundary is a separate,
future capability; the contract here already accepts N actions regardless of
where they originate.
"""
import json
import logging
from typing import List, Optional, Tuple, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    Action,
    FinalAnswer,
    Message,
    OBSERVATION_PREFIX,
    Thought,
    ToolCallBatch,
)
from fairlib.modules.planning.base_react_planner import BaseReActPlanner
from fairlib.utils.json_utils import safe_json_loads
from fairlib.core.prompts import (
    Example,
    FormatInstruction,
    PromptBuilder,
    RoleDefinition,
    ToolInstruction,
)

logger = logging.getLogger(__name__)


def _get_mandatory_multi_action_format_instructions(
    max_actions_per_turn: int,
) -> List[FormatInstruction]:
    """The format rules the parser depends on, merged into any custom builder.

    The per-turn action ceiling is stated to the model here because the
    parser and the agent dispatch boundary both reject an oversized turn;
    a ceiling the prompt never mentions cannot be self-corrected.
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
            f"its Observation. Never issue more than {max_actions_per_turn} "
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


def _create_default_multi_action_builder() -> PromptBuilder:
    """A default prompt builder for the JSON multi-action contract.

    The MANDATORY format instructions (which state the per-turn ceiling) are
    NOT baked here: the planner base merges _get_mandatory_multi_action_
    format_instructions() ahead of these on every build, for the default and
    user builders alike.
    """
    builder = PromptBuilder()
    # The independent-calls-together / dependent-calls-one-at-a-time batching
    # rule is stated ONCE, in the mandatory format instructions; the role,
    # workflow, and example below deliberately do not restate it.
    builder.role_definition = RoleDefinition(
        "You are a precise, reasoning agent. You solve a user's request by "
        "reasoning, then acting with one or more tools per turn."
    )
    builder.format_instructions.append(
        FormatInstruction(
            "# --- REASONING WORKFLOW ---\n"
            "1.  Analyze the user's request and the conversation history.\n"
            "2.  Each tool's result returns as a 'system' message of the form "
            "'Observation: [<tool_name>] <result>'. When you issue several "
            "actions, you receive one observation per action, in the order you "
            "listed them.\n"
            "3.  When the observations fully answer the request, emit a single "
            "'final_answer' action."
        )
    )
    builder.examples.append(
        Example(
            'user: "What is the weather in Paris and the weather in Tokyo?"\n\n'
            'assistant: {\n'
            '    "thought": "I need the weather in two cities to answer.",\n'
            '    "actions": [\n'
            '        {"tool_name": "get_weather", "tool_input": "Paris"},\n'
            '        {"tool_name": "get_weather", "tool_input": "Tokyo"}\n'
            '    ]\n'
            '}\n\n'
            'system: Observation: [get_weather] Paris is 22C and sunny.\n'
            'system: Observation: [get_weather] Tokyo is 18C and rainy.\n\n'
            'assistant: {\n'
            '    "thought": "I have both results and can answer.",\n'
            '    "actions": [\n'
            '        {"tool_name": "final_answer", "tool_input": "Paris is 22C and sunny; Tokyo is 18C and rainy."}\n'
            '    ]\n'
            '}'
        )
    )
    return builder


class MultiActionReActPlanner(BaseReActPlanner):
    """A ReAct planner that can issue several independent tool calls per turn.

    Returns a (Thought, Action) tuple for a single-call turn, a ToolCallBatch
    for a multi-call turn, and a FinalAnswer when the model emits the
    'final_answer' action. If a custom prompt_builder is provided, the mandatory
    JSON format instructions are merged so the parser stays compatible.
    """

    # Capability declaration on the AbstractPlanner contract: consumers that
    # only support single-action planners route on this at construction.
    emits_tool_call_batches: bool = True

    # Enforced by the base tool_registry setter: None is rejected at
    # construction and on any later re-assignment.
    _registry_required = True

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
        max_actions_per_turn: Optional[int] = None,
    ):
        if max_actions_per_turn is None:
            # Fall back to the centralized config so the per-turn ceiling lives
            # in the Pydantic schema, not in ad-hoc call sites. Imported lazily
            # so the planner stays constructable without loading settings when
            # the knob is passed explicitly.
            from fairlib.core.config import settings

            max_actions_per_turn = settings.tool_dispatch.max_actions_per_turn
        # Resolved before the base constructor runs: _mandatory_instructions
        # states the ceiling to the model, so the limit the parser enforces
        # is one the model was actually told.
        self._max_actions_per_turn = max(1, int(max_actions_per_turn))
        super().__init__(llm, tool_registry, prompt_builder)

    def _build_default_builder(self) -> PromptBuilder:
        return _create_default_multi_action_builder()

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        return _get_mandatory_multi_action_format_instructions(
            self._max_actions_per_turn
        )

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        return ToolInstruction(
            FINAL_ANSWER_TOOL,
            "Use this as the only action to provide the final answer when the task is complete.",
        )

    def format_turn_for_memory(
        self, step: Union[Tuple[Thought, Action], ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a step as the JSON shape this planner's parser round-trips."""
        if isinstance(step, FinalAnswer):
            payload = {
                "thought": "(final answer)",
                "actions": [
                    {"tool_name": FINAL_ANSWER_TOOL, "tool_input": step.text}
                ],
            }
        elif isinstance(step, ToolCallBatch):
            payload = {
                "thought": step.thought.text,
                "actions": [
                    {"tool_name": a.tool_name, "tool_input": a.tool_input}
                    for a in step.actions
                ],
            }
        else:
            thought, action = step
            payload = {
                "thought": thought.text,
                "actions": [
                    {"tool_name": action.tool_name, "tool_input": action.tool_input}
                ],
            }
        return self._dump_turn(payload)

    def format_observation_for_memory(self, tool_name: str, observation: str) -> Message:
        """Tag each observation with its tool so N results pair to N calls.

        The tag sits AFTER the "Observation: " marker: memory sanitation keys
        orphaned-observation pairing on that exact prefix, so moving it would
        silently hide these messages from summarization in long sessions.
        """
        return Message(
            role="system",
            content=f"{OBSERVATION_PREFIX}[{tool_name}] {observation}",
        )

    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, Tuple[Thought, Action], ToolCallBatch]:
        """Parse the JSON multi-action response under the strict contract.

        Expects a single JSON object with a 'thought' string and a non-empty
        'actions' array, each element carrying 'tool_name' and 'tool_input'. One
        element returns a (Thought, Action) tuple; several return a
        ToolCallBatch; a single 'final_answer' action returns a FinalAnswer.

        Raises:
            PlannerParseError: on invalid JSON, a missing thought or actions,
                an empty actions array, more actions than
                max_actions_per_turn, a malformed action, or 'final_answer'
                mixed with other actions. A missing or non-string completion
                is rejected upstream by the base parse preamble. The original
                text is preserved on raw_output (the error type caps it).
        """
        try:
            data = safe_json_loads(response_text.strip())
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
        if thought_text is None or not isinstance(actions_data, list) or not actions_data:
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
            parsed.append(Action(tool_name=tool_name, tool_input=tool_input))

        thought = Thought(text=str(thought_text))

        final_answers = [
            a for a in parsed if self._is_final_answer_name(a.tool_name)
        ]
        if final_answers:
            if len(parsed) != 1:
                raise PlannerParseError(
                    "MultiActionReActPlanner: 'final_answer' must be the only "
                    "action in the turn; it cannot be batched with tool calls.",
                    raw_output=response_text,
                )
            return FinalAnswer(text=str(final_answers[0].tool_input))

        if len(parsed) == 1:
            return thought, parsed[0]
        return ToolCallBatch(thought=thought, actions=tuple(parsed))
