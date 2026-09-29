# fairlib.modules.planning/simple_react_planner.py
"""The simplified ReAct planner for smaller or local models.

Same ReAct loop as ReActPlanner, but the output contract is a forgiving
key-value format instead of strict JSON, for open-source models that
struggle to emit perfect JSON on every turn.

fairlib ships no prompt content for this planner: applications supply role,
examples, and workflow text through prompt_builder. Only the parser-coupled
mandatory format rules live here.
"""

import json
from typing import List, Optional, Tuple, Union

from fairlib.core.errors import PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import EscapeMix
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
from fairlib.modules.planning.example_turns import (
    json_example_turns,
    strip_assistant_labels,
)
from fairlib.modules.planning.json_recovery import (
    emit_leading_json_recovered,
    load_json_with_degenerate_fallback,
    try_load_leading_json_value,
)
from fairlib.modules.planning.simple_react_kv import (
    KV_FINAL_ANSWER_FORMAT,
    SIMPLE_REACT_KV_LABELS,
    SimpleReactKVMatch,
    foreign_final_answer_refusal,
    kv_scaffolding_label,
    match_simple_react_kv,
    missing_simple_react_kv_labels,
    simple_react_kv_blocks,
    writes_foreign_final_answer,
)

logger = get_logger(__name__)


def _quoted_list(labels: tuple[str, ...]) -> str:
    """Join quoted labels as an English list, with a serial comma for three."""
    quoted = [f"'{label}'" for label in labels]
    if len(quoted) <= 2:
        return " and ".join(quoted)
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


# The user turn synthesized for a continuation step. It states no outcome of
# its own: each call's outcome is already in its observation (a failed call's
# observation is the typed error's rendering), and a call that ran can still
# report a failed check in its output. It leads with finishing: a model told
# first to hunt for failures invents follow-up checks after an observation
# that already answers the request.
_CONTINUATION_PROMPT = (
    "Review the original user request and the observations in the history. "
    "If the observations already answer every part of the original request, "
    "your ONLY action is to use the 'final_answer' tool to report that answer "
    "as the observations show it. If an observation reports an error or a "
    "failed check, that step did not work: handle it or try another way, and "
    "never describe it as a success. Otherwise perform the very next "
    "remaining step of the original request; do not add checks the user did "
    "not ask for."
)


class SimpleReActPlanner(BaseTextPlanner):
    """A simplified ReAct planner for smaller models, using key-value format.

    BaseTextPlanner owns the class shell; this class supplies the
    key-value format rules, the parser, and the continuation prompt it
    synthesizes when a mid-session turn arrives with no user input. A
    custom prompt_builder has the mandatory format instructions merged
    automatically.
    """

    # The base tool_registry setter rejects None.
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

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules _parse_simplified_response depends on.

        They live in code next to the parser because editing one without
        the other breaks every turn. The base merges them ahead of any
        builder content.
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
                "The Action block is the 'tool_name:' line, then the 'tool_input:' "
                "line. Never write the tool name and its input together on one line.\n"
                f"{FINAL_ANSWER_INPUT_RULE}\n"
                "For every other tool, tool_input is the value itself for a tool "
                "with one input field, or a JSON object mapping field names to "
                "values, for example:\n"
                "tool_name: [the name of the tool]\n"
                'tool_input: {"host": "ok-plc", "port": 502}\n\n'
                "==> IMPORTANT: Every Action block carries BOTH lines, 'tool_name:' "
                "and then 'tool_input:'. Your response MUST end immediately after "
                "that Action block.",
                name="response_format",
            )
        ]

    def _resolve_user_input(
        self, history: List[Message], user_input: Optional[str]
    ) -> Optional[str]:
        # None is the loop's continuation signal; an explicit string is a
        # real user message and passes through untouched.
        if user_input is None and history:
            return _CONTINUATION_PROMPT
        return user_input

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        return self._parse_simplified_response(response_text)

    def _example_turns(self, text: str) -> List[str]:
        """Key-value blocks, plus the JSON objects this planner also accepts.

        A transcript's assistant labels are dropped first, so an example
        written as "assistant: Thought: ..." splits like a bare response.
        """
        return simple_react_kv_blocks(
            strip_assistant_labels(text)
        ) + json_example_turns(text)

    def _fields_from_react_json_dict(
        self,
        response_data: dict,
        response_text: str,
        retained_text: Optional[str],
        escapes: EscapeMix,
    ) -> Tuple[object, object, object]:
        """Extract thought/tool_name/tool_input from a ReAct JSON object.

        Raises PlannerParseError when required keys are missing, or when a
        tool call's tool_input mixes literal backslashes with decoded
        escapes (escapes, from the read). Emits LeadingJsonRecoveredEvent
        when retained text differs from the original.
        """
        thought_text = response_data.get("thought")
        action_data = response_data.get("action") or {}
        tool_name = action_data.get("tool_name")
        tool_input = action_data.get("tool_input")
        if not all([thought_text, action_data, tool_name, tool_input is not None]):
            raise PlannerParseError(
                "JSON response is missing required keys.",
                raw_output=response_text,
            )
        if not self._is_final_answer_name(str(tool_name)):
            self._refuse_mixed_tool_input(
                escapes, ("action", "tool_input"), response_text
            )
        emit_leading_json_recovered(
            getattr(self, "_event_bus", None),
            provider=getattr(self, "_provider", "mal"),
            original=response_text,
            retained=retained_text or response_text,
        )
        return thought_text, tool_name, tool_input

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step as the KV shape this planner's parser accepts.

        The final_answer case uses the same scaffolding as intermediate
        tool calls so a raw-prose assistant message never teaches the
        model to drop the format. A final answer is stored through
        final_answer_tool_input, so text that is itself a JSON string
        literal reads back unchanged. A multi-line answer, and a tool call's
        tool_input the KV block cannot carry exactly (a non-string value, or
        a string that is not one line equal to its strip, or a line the
        parser would read as a format label), serialize through the parser's
        secondary JSON shape, so every stored turn reparses to the step that
        produced it.
        """
        if isinstance(step, FinalAnswer):
            stored = final_answer_tool_input(step.text)
            if "\n" in stored:
                return Message(
                    role="assistant",
                    usage=step.usage,
                    content=json.dumps(
                        {
                            "thought": "(final answer)",
                            "action": {
                                "tool_name": FINAL_ANSWER_TOOL,
                                "tool_input": stored,
                            },
                        }
                    ),
                )
            return Message(
                role="assistant",
                usage=step.usage,
                content=(
                    f"Thought: (final answer)\n"
                    f"Action:\n"
                    f"tool_name: {FINAL_ANSWER_TOOL}\n"
                    f"tool_input: {stored}"
                ),
            )
        action = step.actions[0]
        tool_input = action.tool_input
        if not self._kv_form_carries(action.tool_name, tool_input):
            return Message(
                role="assistant",
                usage=step.usage,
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
            usage=step.usage,
            content=(
                f"Thought: {step.thought.text}\n"
                f"Action:\n"
                f"tool_name: {action.tool_name}\n"
                f"tool_input: {tool_input}"
            ),
        )

    def _kv_form_carries(self, tool_name: str, tool_input: object) -> bool:
        """Whether a tool call's tool_input reparses unchanged from the KV form.

        Only a one-line string equal to its strip, and not a format label
        line, does.
        """
        return (
            isinstance(tool_input, str)
            and "\n" not in tool_input
            and tool_input == tool_input.strip()
            and kv_scaffolding_label(tool_input, self._tool_field_names(tool_name))
            is None
        )

    def _kv_tool_input(self, match: SimpleReactKVMatch, tool_name: str) -> str:
        """The tool_input a key-value turn carries.

        A final answer's body is everything after tool_input: through the
        end of the response (tool_input_remainder), the text
        KVFinalAnswerStreamFilter streams. Any other tool's tool_input is
        read against the tool's schema (tool_input_value).
        """
        if self._is_final_answer_name(tool_name):
            return match.tool_input_remainder()
        return match.tool_input_value(self._tool_schema(tool_name))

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

    def _parse_simplified_response(
        self, response_text: str
    ) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the key-value response, or its secondary JSON shape.

        Expects 'Thought:', 'Action:', 'tool_name:', and 'tool_input:'
        lines, or a JSON object with 'thought' and 'action' keys.

        Raises:
            PlannerParseError: when neither shape parses, or when a parsed
                action is missing its tool_name. The response text rides
                on raw_output.
        """
        if not isinstance(response_text, str):
            # A non-string can reach the parser directly; the base preamble
            # guards only the plan path.
            raise PlannerParseError(
                "SimpleReActPlanner: the completion was not text.",
                raw_output=repr(response_text),
            )

        # The JSON shape hands back whatever the model wrote under each key,
        # so the three fields are untyped until they are coerced below.
        thought_text: object = None
        tool_name: object = None
        tool_input: object = None

        # Prefer a leading JSON object over trailing KV scaffolding, as
        # ReActPlanner does.
        leading_loaded = try_load_leading_json_value(
            response_text,
            event_bus=getattr(self, "_event_bus", None),
            provider=getattr(self, "_provider", "mal"),
            emit_events=False,
        )
        if leading_loaded is not None:
            leading, retained_text, leading_escapes = leading_loaded
            if isinstance(leading, dict):
                try:
                    thought_text, tool_name, tool_input = (
                        self._fields_from_react_json_dict(
                            leading, response_text, retained_text, leading_escapes
                        )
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
                thought_text, tool_name = kv_match.thought, kv_match.tool_name
                tool_input = self._kv_tool_input(kv_match, tool_name.strip())
            else:
                # Secondary accepted shape: JSON object.
                try:
                    response_data, leading_retained, escapes = (
                        load_json_with_degenerate_fallback(
                            response_text,
                            sanitizer_enabled=getattr(
                                self, "_sanitizer_enabled", False
                            ),
                            provider=getattr(self, "_provider", "mal"),
                            event_bus=getattr(self, "_event_bus", None),
                        )
                    )
                    thought_text, tool_name, tool_input = (
                        self._fields_from_react_json_dict(
                            response_data, response_text, leading_retained, escapes
                        )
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
                    missing = missing_simple_react_kv_labels(response_text)
                    message = self._kv_shape_error_text(missing)
                    if writes_foreign_final_answer(response_text):
                        message = (
                            f"{foreign_final_answer_refusal(KV_FINAL_ANSWER_FORMAT)} "
                            f"{message}"
                        )
                    raise PlannerParseError(
                        message,
                        raw_output=response_text,
                        missing_labels=missing,
                    ) from e

        # The KV path yields strings, but the JSON path may carry a numeric
        # thought or a structured tool_input: coerce names and thoughts to
        # text and pass a structured tool_input through untouched (the
        # executor refuses a key the tool does not declare).
        thought_text = str(thought_text).strip()
        tool_name = str(tool_name).strip()
        if isinstance(tool_input, str):
            tool_input = tool_input.strip()

        if not tool_name:
            raise PlannerParseError(
                "SimpleReActPlanner: parsed action block was missing a "
                "tool_name. Every Action must specify a non-empty "
                "'tool_name'.",
                raw_output=response_text,
            )

        thought = Thought(text=thought_text)

        if self._is_final_answer_name(tool_name):
            return FinalAnswer(text=final_answer_text(tool_input))
        return ToolCallBatch(
            thought=thought,
            actions=(Action(tool_name=tool_name, tool_input=tool_input),),
        )
