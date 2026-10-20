# <NOT_REVIEWED>
# fairlib.modules.planning/react_planner.py
"""The standard ReAct planner for powerful, JSON-compliant models.

The model answers every turn with a single JSON object carrying a 'thought'
string and an 'action' object. Smaller or local models are better served by
SimpleReActPlanner, which asks for a key-value format. The reply is read as
exactly one JSON action object (BaseTextPlanner._parse_json_action); any
other reply, SimpleReAct's key-value format included, is refused with
PlannerParseError.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

from typing import List, Optional, Union

from fairlib.core.events import ReplyFormat
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import FINAL_ANSWER_TOOL, FinalAnswer, Message, ToolCallBatch
from fairlib.core.prompts import FormatInstruction, PromptBuilder
from fairlib.modules.planning.base_text_planner import (
    BaseTextPlanner,
    final_answer_tool_input,
    json_format_instructions,
)


class ReActPlanner(BaseTextPlanner):
    """The standard ReAct planner for JSON-compliant models.

    BaseTextPlanner owns the class shell and the JSON reader; this class
    supplies the JSON format rules and the memory format. A custom
    prompt_builder has the mandatory JSON format instructions merged
    automatically, so role_definition and examples can be customized
    without breaking parsing.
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
        *,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
        constrained_decoding: Optional[bool] = None,
    ):
        """Build the planner; see BaseTextPlanner for the keywords."""
        super().__init__(
            llm,
            tool_registry,
            prompt_builder,
            provider=provider,
            stream=stream,
            constrained_decoding=constrained_decoding,
        )

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_response depends on.

        They live in code next to the parser because editing one without
        the other breaks every turn. The base merges them ahead of any
        builder content, so the contract cannot be customized away. The
        rules state the one-JSON-object reply once; a constrained call
        renders the same rules.
        """
        return json_format_instructions()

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
