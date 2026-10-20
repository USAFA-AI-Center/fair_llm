# <NOT_REVIEWED>
# fairlib.modules.planning/multi_action_planner.py
"""Multi-action ReAct planner.

A planner whose per-turn output carries several tool calls under one
Thought, so an agent can issue several calls in one turn; the executor
decides which run at the same time from each tool's declared side effect.

The contract is JSON: one object with a 'thought' string and an 'actions'
array, each element an object with 'tool_name' and 'tool_input'. A turn
with one element is a batch of one, and the final answer is a single action
whose tool_name is 'final_answer'.

This is a text planner: it emits actions from one completion and needs no
provider-native tool calling, so it runs on a local model. The reply is read
as exactly one JSON action object (BaseTextPlanner._parse_json_action); any
other reply is refused with PlannerParseError.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

from typing import List, Optional, Union

from fairlib.core.events import ReplyFormat
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS
from fairlib.core.limits import bounded
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
    FinalAnswer,
    Message,
    ToolCallBatch,
)
from fairlib.core.prompts import FormatInstruction, PromptBuilder
from fairlib.modules.planning.base_text_planner import (
    BaseTextPlanner,
    final_answer_tool_input,
)


class MultiActionReActPlanner(BaseTextPlanner):
    """A ReAct planner that can issue several tool calls per turn.

    The executor decides which calls of a turn run at the same time; the
    catalog states that schedule from each tool's declared side effect, and
    the format rules state only the per-turn ceiling. Returns a
    ToolCallBatch for every tool-calling turn (a single-call turn is a batch
    of one) and a FinalAnswer when the model emits the 'final_answer'
    action. A custom prompt_builder has the mandatory JSON format
    instructions merged automatically.
    """

    # The base tool_registry setter rejects None.
    _registry_required = True

    # Every call, on either path, asks for the JSON action object.
    _text_reply_format = ReplyFormat.JSON_ACTION

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
        max_actions_per_turn: Optional[int] = None,
        *,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
        constrained_decoding: Optional[bool] = None,
    ):
        """Build the planner; see BaseTextPlanner for the keywords."""
        # Resolve the per-turn ceiling from the centralized config;
        # required=True turns a missing value into a typed ConfigurationError.
        from fairlib.core.config import resolve_setting

        max_actions_per_turn = resolve_setting(
            max_actions_per_turn,
            "tool_dispatch",
            "max_actions_per_turn",
            required=True,
        )
        # Resolved before the base constructor runs: the parser and the
        # mandatory instructions it merges must agree on one ceiling.
        ceiling = max(1, int(max_actions_per_turn))
        super().__init__(
            llm,
            tool_registry,
            prompt_builder,
            provider=provider,
            stream=stream,
            constrained_decoding=constrained_decoding,
        )
        self._max_actions_per_turn = ceiling

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_response depends on.

        They live in code next to the parser, and they state the per-turn
        ceiling so an oversized turn is something the model was told
        about. The ceiling is frozen at construction because the prepared
        prompt is cached.
        """
        return [
            FormatInstruction(
                "Your entire response MUST be a single, valid JSON object with exactly "
                "two top-level keys: 'thought' and 'actions'.\n\n"
                "1.  thought: a string explaining your reasoning for this turn.\n"
                "2.  actions: a non-empty array. Each element is an object with "
                "'tool_name' (string) and 'tool_input': exactly the input that tool's "
                "entry in the tool list shows (its 'Example call' object with your "
                "values).\n\n"
                f"A turn holds at most {self._max_actions_per_turn} actions. "
                "An input can use only results you have already seen in an "
                "Observation.",
                name="response_format",
            ),
            FormatInstruction(
                "- ALWAYS use double quotes for all keys and string values.\n"
                "- Do NOT include any text or markdown (like ```json) outside the JSON object.\n"
                "- 'final_answer' must be the only action in the array when you use it.",
                name="json_rules",
            ),
        ]

    # A final answer ends the turn, so its catalog line says it stands alone.
    _final_answer_summary = (
        "Use this as the only action to provide the final answer when the task "
        "is complete."
    )

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a step as the JSON shape this planner's parser round-trips.

        A final answer is stored as its {"text": "..."} input
        (final_answer_tool_input), so it reparses to the same text. The JSON
        is written on one line.
        """
        if isinstance(step, FinalAnswer):
            payload = {
                "thought": "(final answer)",
                "actions": [
                    {
                        "tool_name": FINAL_ANSWER_TOOL,
                        "tool_input": final_answer_tool_input(step.text),
                    }
                ],
            }
        else:
            payload = {
                "thought": step.thought.text,
                "actions": [
                    {"tool_name": a.tool_name, "tool_input": a.tool_input}
                    for a in step.actions
                ],
            }
        return self._dump_turn(payload, usage=step.usage)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: Optional[str] = None
    ) -> Message:
        """Tag each observation with its tool so N results pair to N calls.

        The tag follows the "Observation: " label, and the metadata marker
        rides along because memory recognizes observations by it. The turn is
        a user turn in position, like the default.
        """
        # tool_call_id belongs only on role="tool" messages, so it is not
        # carried here. The tag is bounded because a name the registry did
        # not resolve is model text; a registered name is never that long.
        tag = bounded(tool_name, MAX_QUOTED_KEY_CHARS)
        return Message(
            role="user",
            content=f"{OBSERVATION_PREFIX}[{tag}] {observation}",
            metadata={OBSERVATION_MARKER_KEY: True},
        )
