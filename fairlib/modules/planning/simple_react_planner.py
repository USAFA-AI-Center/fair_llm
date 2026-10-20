# <NOT_REVIEWED>
# fairlib.modules.planning/simple_react_planner.py
"""The simplified ReAct planner for smaller or local models.

Same ReAct loop as ReActPlanner, but the output contract is a key-value
envelope (Thought:, Action:, tool_name:, tool_input:) instead of one JSON
object, for open-source models that struggle to emit a whole JSON reply on
every turn. The tool_input line is exactly one JSON object, read strictly.
On a constrained call (the model declares response_schema) the schema
forces one JSON object, so that call's prompt teaches the JSON action format
and its turn is stored as JSON.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

import json
from typing import List, Optional, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.events import ReplyFormat
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import read_json_strict
from fairlib.core.limits import exception_text
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.prompts import FormatInstruction, PromptBuilder
from fairlib.modules.planning.base_text_planner import (
    BaseTextPlanner,
    PlanStep,
    final_answer_tool_input,
    json_format_instructions,
)
from fairlib.modules.planning.example_turns import (
    json_example_turns,
    strip_assistant_labels,
)
from fairlib.modules.planning.simple_react_kv import (
    SIMPLE_REACT_KV_LABELS,
    kv_scaffolding_label,
    match_simple_react_kv,
    missing_simple_react_kv_labels,
    simple_react_kv_blocks,
)


def _quoted_list(labels: tuple[str, ...]) -> str:
    """Join quoted labels as an English list, with a serial comma for three."""
    quoted = [f"'{label}'" for label in labels]
    if len(quoted) <= 2:
        return " and ".join(quoted)
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


class SimpleReActPlanner(BaseTextPlanner):
    """A simplified ReAct planner for smaller models, using key-value format.

    BaseTextPlanner owns the class shell and the continuation prompt; this
    class supplies the key-value format rules and the parser. A custom
    prompt_builder has the mandatory format instructions merged
    automatically.
    """

    # The base tool_registry setter rejects None.
    _registry_required = True

    # A text-path call asks for the key-value lines; a constrained call asks
    # for the JSON action object (the base states that one).
    _text_reply_format = ReplyFormat.KEY_VALUE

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
        builder content.
        """
        return [
            FormatInstruction(
                "On every turn, you MUST provide your reasoning in a 'Thought' and your action in an 'Action' block.\n"
                "Your response must use this exact key-value format:\n\n"
                "Thought: [Your analysis and step-by-step reasoning for what to do next.]\n"
                "Action:\n"
                "tool_name: [The name of the ONE tool to use, or 'final_answer']\n"
                "tool_input: [Exactly the input that tool's entry shows: its "
                "'Example call' object with your values.]\n\n"
                "The Action block is the 'tool_name:' line, then the 'tool_input:' "
                "line. Never write the tool name and its input together on one line.\n\n"
                "==> IMPORTANT: Every Action block carries BOTH lines, 'tool_name:' "
                "and then 'tool_input:'. Your response MUST end immediately after "
                "that Action block.",
                name="response_format",
            )
        ]

    def _constrained_instructions(self) -> List[FormatInstruction]:
        """A constrained call's rules: the one-JSON-object format the schema forces."""
        return json_format_instructions()

    def _parse_response(self, response_text: str) -> PlanStep:
        """Read a text-path reply: the key-value block, or the JSON action object.

        A reply that opens with "{" is read as the JSON action object
        (_parse_json_action). Otherwise it is the key-value block, and the
        text after tool_input: through the end of the response is exactly
        one JSON object, read by read_json_strict (a final answer's is
        {"text": "..."}); bare text, field text, a fence or text after the
        object is refused.

        Raises:
            PlannerParseError: When the reply is neither shape, or its
                tool_input is not one JSON object.
        """
        if not isinstance(response_text, str):
            raise PlannerParseError(
                "SimpleReActPlanner: the completion was not text.",
                raw_output=repr(response_text),
            )
        if response_text.lstrip().startswith("{"):
            return self._parse_json_action(response_text)
        match = match_simple_react_kv(response_text)
        if match is None:
            missing = missing_simple_react_kv_labels(response_text)
            raise PlannerParseError(
                self._kv_shape_error_text(missing),
                raw_output=response_text,
                missing_labels=missing,
            )
        tool_name = match.tool_name.strip()
        if not tool_name:
            raise PlannerParseError(
                "SimpleReActPlanner: parsed action block was missing a "
                "tool_name. Every Action must specify a non-empty "
                "'tool_name'.",
                raw_output=response_text,
            )
        remainder = match.tool_input_remainder().strip()
        try:
            tool_input = read_json_strict(remainder)
        except PlannerParseError as exc:
            raise PlannerParseError(
                f"SimpleReActPlanner: the tool_input of {tool_name!r} is not one "
                f"JSON object with nothing after it: {exception_text(exc)}"
                f"{self._unclosed_object_note(remainder, 'The tool_input')} "
                f"{self._input_hint(tool_name)}",
                raw_output=response_text,
            ) from exc
        read = self._json_action(
            {"tool_name": tool_name, "tool_input": tool_input}, response_text
        )
        if isinstance(read, str):
            return FinalAnswer(text=read)
        thought = match.thought.strip()
        self._refuse_unencodable(thought, "the Thought", response_text)
        return ToolCallBatch(thought=Thought(text=thought), actions=(read,))

    def _example_turns(self, text: str) -> List[str]:
        """Key-value blocks, plus the JSON objects this planner also accepts.

        A transcript's assistant labels are dropped first, so an example
        written as "assistant: Thought: ..." splits like a bare response.
        """
        return simple_react_kv_blocks(
            strip_assistant_labels(text)
        ) + json_example_turns(text)

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the shape this planner's parser accepts.

        On the text path the turn is the key-value block, the final_answer
        case included, so a raw-prose assistant message never teaches the
        model to drop the format. Its tool_input is one JSON object written
        on one line: a final answer is {"text": "..."}
        (final_answer_tool_input), so an answer of any number of lines keeps
        the key-value shape, and a tool call's input is its JSON text. A
        turn the key-value block cannot carry - a tool input that is not
        one object, or a thought that is not equal to its strip or holds a
        line the parser reads as a format label - is stored as the parser's
        JSON shape, and so is every turn when a call would now be
        constrained, the shape that call's schema forces. Every turn the
        parser read is stored in a shape that reparses to it.
        """
        if self._call_path().constrained:
            return self._json_turn(step)
        if isinstance(step, FinalAnswer):
            return Message(
                role="assistant",
                usage=step.usage,
                content=(
                    f"Thought: (final answer)\n"
                    f"Action:\n"
                    f"tool_name: {FINAL_ANSWER_TOOL}\n"
                    f"tool_input: {json.dumps(final_answer_tool_input(step.text))}"
                ),
            )
        action = step.actions[0]
        tool_input = action.tool_input
        if not isinstance(tool_input, dict) or not self._kv_thought_carries(
            step.thought.text
        ):
            return self._json_turn(step)
        input_text = json.dumps(tool_input, default=str)
        return Message(
            role="assistant",
            usage=step.usage,
            content=(
                f"Thought: {step.thought.text}\n"
                f"Action:\n"
                f"tool_name: {action.tool_name}\n"
                f"tool_input: {input_text}"
            ),
        )

    def _json_turn(self, step: Union[ToolCallBatch, FinalAnswer]) -> Message:
        """The step as the parser's JSON shape, on one line."""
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
                "thought": step.thought.text or "(empty thought)",
                "action": {
                    "tool_name": action.tool_name,
                    "tool_input": action.tool_input,
                },
            }
        return Message(
            role="assistant",
            usage=step.usage,
            content=json.dumps(payload, default=str),
        )

    @staticmethod
    def _kv_thought_carries(thought: str) -> bool:
        """Whether a thought reparses unchanged from the key-value block.

        It does when it equals its strip and no line of it is read as a
        format label (a line opening with Action:, for one, would end the
        thought there and start an Action block of the model's own).
        """
        return thought == thought.strip() and all(
            kv_scaffolding_label(line, ()) is None for line in thought.split("\n")
        )

    @staticmethod
    def _kv_shape_error_text(missing: tuple[str, ...]) -> str:
        """The parse error's wording, naming the exact lines a near-miss omitted.

        The agent's corrective retry message carries this text back to the
        model, so a response that had every line but one is told which one
        rather than re-reading the whole contract.
        """
        base = (
            "SimpleReActPlanner: LLM response did not match the required "
            "key-value format and was not parsable as JSON. The planner "
            "contract requires 'Thought:', 'Action:', 'tool_name:', and "
            "'tool_input:' lines, or a JSON object with 'thought' and "
            "'action' keys."
        )
        if not missing or len(missing) == len(SIMPLE_REACT_KV_LABELS):
            return base
        present = [label for label in SIMPLE_REACT_KV_LABELS if label not in missing]
        return (
            f"{base} The response omitted the "
            + _quoted_list(missing)
            + " line"
            + ("s" if len(missing) > 1 else "")
            + " (present: "
            + ", ".join(f"'{label}'" for label in present)
            + ")."
        )
