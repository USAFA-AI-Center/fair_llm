# <NOT_REVIEWED>
# fairlib.modules.planning/react_planner.py
"""The ReAct planner: one class whose reply format and per-turn count are settings.

ReActPlanner drives the ReAct loop for every configuration: it merges the
mandatory format instructions its reader depends on into the prompt
builder, attaches the tool catalog, builds the message list, invokes the
LLM, and reads the reply or raises PlannerParseError. Two settings, fixed
when the planner is built, choose what a reply looks like:

    reply_format: ReplyFormat.JSON_ACTION (the default) asks for one JSON
        object; ReplyFormat.KEY_VALUE asks for the Thought:, Action:,
        tool_name: and tool_input: lines, for a small model that struggles
        to write a whole JSON reply on every turn. A key-value planner also
        reads a reply that is one JSON action object.
    max_actions_per_turn: 1 (the default) reads an "action" object; a count
        above 1 reads an "actions" array of at most that many calls, and the
        catalog then states the scheduling rule and each tool's effect.
        One rule decides it everywhere: the reply is a batch when the count
        is above 1. KEY_VALUE takes one action per turn.

"ReAct" names the paradigm, not a wire format: the planner obtains structure
by reading text completions under a format contract. A native
tool-calling planner has no contract to merge and no text to read.

fairlib ships no prompt content. The planner contributes the mandatory
format instructions (in code, not overridable) and the live tool catalog
rendered from the registry. Role, workflow guidance, and worked examples are
application content supplied through the prompt_builder parameter or
property.

Every example in the builder must parse through the planner's own reader.
The check runs when the prompt is prepared and raises ConfigurationError
naming the example, so an example that teaches a shape the reader rejects
fails once, loudly, and does not cost a retry on every call.

The prepared builder is cached per (source builder, catalog snapshot) so a
long run does not re-render every tool schema per step. Re-assigning
prompt_builder or tool_registry, or a catalog entry change, invalidates it;
in-place edits are not detected and need invalidate_prompt_cache().

Each call takes one of two paths, decided per call. On the constrained path
the model declares response_schema and can express the planner's action
schema (action_json_schema over the catalog), so the call carries that
schema, adds no action-boundary stop, and the reply is read as exactly one
JSON object (read_json_strict) and checked against the action shape; its
prompt teaches the JSON rules whatever the reply format. Any other call
takes the text path, the fallback for a route with no constraint: the reply
is read in the configured reply format, every JSON value with
read_json_strict, nothing repaired, and a tool_input that is not one JSON
object refused. The switch (planner.constrained_decoding, or the planner's
keyword) is read on every call; stream is read when the planner is built.

A stored turn is written in the shape the reader of its path accepts, so
history reinforces the format the model is expected to emit. JSON turns
are serialized on one line (json.dumps with its default separators), so a
deep tool input costs its own size in memory.
"""

import asyncio
import copy
import dataclasses
import json
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.events import ConstrainedDecodingDeclinedEvent, StreamSource
from fairlib.core.generation_options import (
    checked_generation_options,
    current_generation_options,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, declares_response_schema
from fairlib.core.interfaces.planner import AbstractPlanner, ReplyFormat
from fairlib.core.interfaces.tools import AbstractToolRegistry, tool_name_refusal
from fairlib.core.json_utils import MAX_QUOTED_KEY_CHARS, read_json_strict
from fairlib.core.limits import (
    bounded,
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    OBSERVATION_MARKER_KEY,
    OBSERVATION_PREFIX,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    Usage,
)
from fairlib.core.model_invocation import reply_usage, resolve_model_identity
from fairlib.core.persistence import strict_json_data
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.core.prompts.items import ToolCatalogEntry, entry_name
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.prompts.schema_render import render_schema_hint
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_input_schema import FinalAnswerInput, action_json_schema
from fairlib.modules.planning.example_turns import (
    json_example_turns,
    strip_assistant_labels,
)
from fairlib.modules.planning.key_value_reply import (
    KEY_VALUE_REPLY_SHAPE,
    key_value_blocks,
    key_value_example_call,
    key_value_format_instructions,
    key_value_shape_error_text,
    key_value_thought_carries,
    key_value_turn_text,
    match_key_value_reply,
    missing_key_value_labels,
)
from fairlib.modules.planning.parse_helpers import names_final_answer

logger = get_logger(__name__)

# Catalog snapshot: (entry name, entry object) pairs sorted by name. The
# cache holds the entry objects strongly and compares them by identity, so a
# replaced tool whose address is recycled cannot produce a false hit.
_CatalogSnapshot = Tuple[Tuple[str, object], ...]
# Prompt-cache entry: (source builder, catalog snapshot, prepared builder).
_PreparedCache = Tuple[PromptBuilder, _CatalogSnapshot, PromptBuilder]
# Action-schema cache entry: (catalog snapshot, action schema).
_SchemaCache = Tuple[_CatalogSnapshot, Dict[str, Any]]

# Bound on a model's decline reason carried by ConstrainedDecodingDeclinedEvent.
_DECLINE_REASON_CHARS = 500


class _CallPath(NamedTuple):
    """How one planner call is made.

    constrained is True when the call carries the action schema; schema is
    that schema (None on the text path).
    """

    constrained: bool
    schema: Optional[Dict[str, Any]]


def _check_switch(constrained_decoding: object) -> None:
    """Refuse a constrained_decoding that is not None or a bool.

    Raises:
        ConfigurationError: Naming the switch and the type it got.
    """
    if constrained_decoding is not None and type(constrained_decoding) is not bool:
        raise ConfigurationError(
            f"constrained_decoding must be None, True or False, got "
            f"{type_name(constrained_decoding)}."
        )


def _final_answer_object_text(tool_input: object) -> Optional[str]:
    """The text of a {"text": "..."} object (its only key, holding a string), else None."""
    if not exact_isinstance(tool_input, dict) or len(tool_input) != 1:
        return None
    text = dict.get(tool_input, "text")
    if not exact_isinstance(text, str):
        return None
    return exact_str(text)


def _utf8_encodable(text: str) -> bool:
    """Whether UTF-8 can encode text: False when it holds a lone surrogate (an escape with no pair)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# What a reply holding a lone surrogate escape writes instead.
_SURROGATE_REMEDY = "write the character itself or its full escape pair."


def _unpaired_surrogate_note(field: str) -> str:
    """The refusal sentence for field holding a lone surrogate; it quotes nothing from the reply."""
    return (
        f"{field} holds an unpaired surrogate escape (a \\u escape in the "
        "range D800 to DFFF with no partner), which UTF-8 cannot encode; "
        f"{_SURROGATE_REMEDY}"
    )


def final_answer_tool_input(text: str) -> Dict[str, str]:
    """The tool_input that stores a final answer: {"text": text}, read back as text."""
    return {"text": text}


# The one statement that a JSON reply is the object alone, its first and
# last characters named; json_format_instructions opens with it at every
# count (so a key-value planner's constrained call states it too) and no
# other rule restates it.
JSON_ONLY_RULE = (
    "Your entire response is exactly one JSON object: its first character is "
    "'{' and its last character is '}', with nothing before or after it (no "
    "introduction, no explanation, no markdown fence)."
)

# What a JSON action's tool_input is: the tool_input of the tool's Example
# call, and for a tool listed with no Example call (one that defines no
# fields and allows other keys) one JSON object all the same.
_TOOL_INPUT_RULE = (
    "'tool_input': the tool_input of that tool's Example call in the tool list, "
    "with your values; a tool listed with no Example call takes one JSON object "
    "of the keys you send it."
)


def json_format_instructions(max_actions_per_turn: int = 1) -> List[FormatInstruction]:
    """The JSON action format at max_actions_per_turn, on either path, and a key-value planner's constrained call.

    One text for every count. At one action per turn the reply holds an
    "action" object; above it an "actions" array, and the rules state the
    count, so an oversized turn is something the model was told about, and
    that a final answer is the only action of its turn.
    """
    if max_actions_per_turn > 1:
        key = "actions"
        holder = (
            "2.  'actions': A non-empty array of the tools you will use, each an "
            "object with two keys:\n"
        )
        count = (
            f"\n\nA turn holds at most {max_actions_per_turn} actions. "
            "An input can use only results you have already seen in an "
            "Observation."
        )
        alone = (
            "\n- 'final_answer' must be the only action in the array when you use it."
        )
    else:
        key = "action"
        holder = (
            "2.  'action': An object containing the tool you will use, with two keys:\n"
        )
        count = ""
        alone = ""
    return [
        FormatInstruction(
            f"{JSON_ONLY_RULE}\n"
            f"This JSON object MUST have exactly two top-level keys: 'thought' and '{key}'.\n\n"
            "1.  'thought': A string explaining your reasoning for the current step.\n"
            f"{holder}"
            "    -   'tool_name': The string name of the tool to use, exactly as the tool list names it; 'final_answer' ends the task.\n"
            f"    -   {_TOOL_INPUT_RULE}{count}",
            name="response_format",
        ),
        FormatInstruction(
            f"- ALWAYS use double quotes for all keys and string values.{alone}",
            name="json_rules",
        ),
    ]


# The final_answer catalog summary; its call shape follows it in the entry.
_FINAL_ANSWER_SUMMARY = (
    "Use this tool to provide the final answer when the task is complete."
)

# The batch summary: a final answer ends the turn, so it stands alone.
_BATCH_FINAL_ANSWER_SUMMARY = (
    "Use this as the only action to provide the final answer when the task is complete."
)


# The stop sequence a text planner's own call adds when the model declares
# stop: the label that starts a tool's observation, so a reply ends before a
# model writes an observation of its own.
_ACTION_BOUNDARY_STOP = "\nObservation:"

# The user turn a continuation step sends; see ReActPlanner._continuation_prompt.
_CONTINUATION_PROMPT = (
    "Review the original user request and the observations in the history. If "
    "an observation reports an error or a failed check, that step did not "
    "work: correct the call or try another way, and never describe it as a "
    "success or make up its output. Use the 'final_answer' tool only when the "
    "observations show everything the original request asks for, and report "
    "it as the observations show it; a confirmation that a change was made "
    "answers only the request to make it, and anything the request asks you "
    "to report must appear in an observation first. Otherwise perform the "
    "very next remaining step of the original request; do not add checks the "
    "user did not ask for."
)


class ReActPlanner(AbstractPlanner):
    """The ReAct planner; its reply format and per-turn action count are settings.

    Owns construction, the builder and registry properties, the mandatory-
    instruction merge, catalog attachment, plan/aplan, the reply readers of
    both formats, the stored-turn serializer and the prompt cache. A custom
    prompt_builder has the mandatory format instructions merged
    automatically, so role_definition and examples can be customized
    without breaking parsing.
    """

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: AbstractToolRegistry,
        prompt_builder: Optional[PromptBuilder] = None,
        *,
        reply_format: ReplyFormat = ReplyFormat.JSON_ACTION,
        max_actions_per_turn: int = 1,
        stream: Optional[bool] = None,
        constrained_decoding: Optional[bool] = None,
    ):
        """Build the planner.

        reply_format is the format a text-path call asks for (a
        constrained call asks for the JSON action object whatever it is),
        and max_actions_per_turn the most tool calls one reply holds. Both
        are fixed for the planner's lifetime, because the prepared prompt
        is cached per path.

        stream controls whether aplan consumes the model via astream and
        emits ModelStream events on the bound bus; None falls back to the
        streaming.enabled config setting. It governs only the planner's
        own completions, not SimpleAgent's validator-rewrite call. The
        plan result is identical either way.

        constrained_decoding beats the setting planner.constrained_decoding
        when given; None follows the setting. It is read on every call,
        while stream is read here, once.

        Raises:
            ConfigurationError: When reply_format is not a ReplyFormat
                member, max_actions_per_turn is not an int of at least 1,
                KEY_VALUE is asked for with more than one action per turn,
                tool_registry is None, or constrained_decoding is not None
                or a bool.
        """
        # Resolve the streaming flag from the centralized config;
        # required=True turns a missing value into a typed ConfigurationError.
        from fairlib.core.config import resolve_setting

        if not exact_isinstance(reply_format, ReplyFormat):
            raise ConfigurationError(
                "ReActPlanner reply_format must be a ReplyFormat member "
                "(ReplyFormat.JSON_ACTION or ReplyFormat.KEY_VALUE); got "
                f"{type_name(reply_format)}."
            )
        count = exact_int(
            max_actions_per_turn, "ReActPlanner max_actions_per_turn", minimum=1
        )
        if reply_format is ReplyFormat.KEY_VALUE and count > 1:
            raise ConfigurationError(
                "ReActPlanner takes one action per turn in the key-value reply "
                f"format: reply_format is ReplyFormat.KEY_VALUE and "
                f"max_actions_per_turn is {count}. Use ReplyFormat.JSON_ACTION "
                "for more than one action per turn."
            )
        _check_switch(constrained_decoding)
        self._reply_format = reply_format
        self._max_actions_per_turn = count
        self._constrained_decoding = constrained_decoding
        self._llm = llm
        # The cache slots exist before tool_registry is assigned because the
        # setter clears them.
        self._prepared_cache: Optional[Dict[bool, _PreparedCache]] = None
        self._schema_cache: Optional[_SchemaCache] = None
        self.tool_registry = tool_registry
        self._user_prompt_builder = prompt_builder
        self._stream = bool(
            resolve_setting(stream, "streaming", "enabled", required=True)
        )
        self._event_bus: Optional[AbstractEventBus] = None
        # The default builder is empty: fairlib ships no prompt content.
        self._default_builder = PromptBuilder()

    @property
    def reply_format(self) -> ReplyFormat:
        """The format a text-path call asks for (read-only)."""
        return self._reply_format

    @property
    def max_actions_per_turn(self) -> int:
        """The most tool calls one reply holds (read-only)."""
        return self._max_actions_per_turn

    @property
    def _batch(self) -> bool:
        """Whether a reply holds an "actions" array: the count is above 1."""
        return self._max_actions_per_turn > 1

    @property
    def llm(self) -> AbstractChatModel:
        """The chat model this planner invokes for plan steps."""
        return self._llm

    @llm.setter
    def llm(self, value: AbstractChatModel) -> None:
        self._llm = value

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Bind the bus that receives the planner's recovery and stream events."""
        self._event_bus = bus

    # The format rules and the reply reader of the configured format.

    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules a text-path call's prompt carries; the reader depends on them.

        They live in code next to the reader because editing one without
        the other breaks every turn, and they are merged ahead of any
        builder content, so the contract cannot be customized away. Each is
        named, so no application entry can take one of those names. They
        are constant for the planner's lifetime: the prepared prompt is
        cached and these rules are not part of the cache key.
        """
        if self.reply_format is ReplyFormat.KEY_VALUE:
            return key_value_format_instructions()
        return json_format_instructions(self._max_actions_per_turn)

    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        """Read a text-path reply in the configured reply format.

        Returns a ToolCallBatch (one shared Thought and N actions; a
        single-action turn is a batch of one) or a FinalAnswer, and raises
        PlannerParseError on any deviation. A JSON_ACTION reply is exactly
        the action object action_json_schema describes (_parse_json_action);
        a KEY_VALUE reply is the key-value block or that JSON object
        (_parse_key_value).
        """
        if self.reply_format is ReplyFormat.KEY_VALUE:
            return self._parse_key_value(response_text)
        return self._parse_json_action(response_text)

    def _example_turns(self, text: str) -> List[str]:
        """The response turns a worked example demonstrates, in the configured format.

        The JSON objects that start a line are turns in every format; an
        object later on a line, such as an observation's payload, is not a
        turn. A key-value planner also takes its key-value blocks, a
        transcript's assistant labels dropped first, so an example written
        as "assistant: Thought: ..." splits like a bare response.
        """
        if self.reply_format is ReplyFormat.KEY_VALUE:
            return key_value_blocks(strip_assistant_labels(text)) + json_example_turns(
                text
            )
        return json_example_turns(text)

    def validate_examples(self) -> None:
        """Check that every example in the prompt parses through this planner.

        Each example is split into the response turns it demonstrates, and
        every turn goes through the text-path parser (_parse_response).
        Planning runs this check itself when it prepares the prompt; call
        it directly to check a builder before any model call.

        Raises:
            ConfigurationError: When an example demonstrates no response
                turn in this planner's format, or one of its turns does not
                parse.
        """
        self._check_examples(self.prompt_builder)

    def _constrained_instructions(self) -> List[FormatInstruction]:
        """The format rules a constrained call's prompt carries.

        A JSON_ACTION planner's text format is already the action schema's
        JSON shape, so it teaches the same rules on both paths; a KEY_VALUE
        planner's constrained call teaches the JSON rules at one action per
        turn, the shape the schema forces. Constant for the planner's
        lifetime, as _mandatory_instructions.
        """
        if self.reply_format is ReplyFormat.KEY_VALUE:
            return json_format_instructions()
        return self._mandatory_instructions()

    def _mandatory_names(self) -> frozenset:
        """The names of the mandatory format instructions of both paths, reserved to the planner."""
        return frozenset(
            instruction.name
            for instruction in (
                self._mandatory_instructions() + self._constrained_instructions()
            )
            if instruction.name is not None
        )

    def _check_examples(self, builder: PromptBuilder) -> None:
        """Parse every turn of every example in builder, or refuse the builder.

        Each turn is read by the text path (_parse_response), whichever path
        a call then takes: an example is application content, and on a
        constrained call the schema decides the reply's shape.
        """
        # The parse runs on a copy with no bus bound, so checking an example
        # emits no event a live response would.
        probe = copy.copy(self)
        probe._event_bus = None
        planner_name = type(self).__name__
        for index, example in enumerate(builder.examples, start=1):
            label = f"example {index}"
            name = entry_name(example)
            if name is not None:
                label += f" ({name!r})"
            if not exact_isinstance(example.text, str):
                raise ConfigurationError(
                    f"{planner_name}: {label} is not text; an example is the "
                    "transcript string the prompt shows the model."
                )
            # Read as plain text, so a str subclass's own methods never run.
            turns = self._example_turns(exact_str(example.text))
            if not turns:
                raise ConfigurationError(
                    f"{planner_name}: {label} demonstrates no response turn in "
                    "this planner's format, so it teaches the model a shape the "
                    "parser does not accept."
                )
            for number, turn in enumerate(turns, start=1):
                try:
                    probe._parse_response(turn)
                except PlannerParseError as exc:
                    raise ConfigurationError(
                        f"{planner_name}: turn {number} of {label} does not "
                        f"parse: {exception_text(exc)}"
                    ) from exc

    @staticmethod
    def _example_call(fmt: ReplyFormat) -> Callable[[str, str], str]:
        """The composer that writes a tool's Example call as a reply in fmt writes it."""
        if fmt is ReplyFormat.KEY_VALUE:
            return key_value_example_call
        return _json_example_call

    def _final_answer_instruction(self, fmt: ReplyFormat) -> ToolInstruction:
        """The catalog entry advertising the final_answer sentinel, its Example call in fmt.

        The entry is rendered from FinalAnswerInput like any tool's, so it
        shows the text field and the whole call with the tool_input
        {"text": "[text]"}. The prepared prompt must advertise the sentinel,
        or the model never emits it and the loop runs to max_steps. Above
        one action per turn its summary says it is the only action of its
        turn.
        """
        summary = _BATCH_FINAL_ANSWER_SUMMARY if self._batch else _FINAL_ANSWER_SUMMARY
        return ToolCatalogEntry(
            FINAL_ANSWER_TOOL,
            summary,
            FinalAnswerInput,
            example_call=self._example_call(fmt),
        )

    def _attach_catalog(self, builder: PromptBuilder, path: _CallPath) -> None:
        """Attach what this planner can call to the prepared builder of path.

        Every entry's Example call is the whole call in the format a call
        on path asks for, so the model copies a call its reader accepts.
        """
        fmt = self._wire_format(path)
        # A batch planner shows the schedule the executor applies; nothing
        # can batch at one action per turn.
        builder.add_tool_registry(
            self.tool_registry,
            show_scheduling=self._batch,
            example_call=self._example_call(fmt),
        )
        builder.tool_instructions.append(self._final_answer_instruction(fmt))

    def _catalog_snapshot(self) -> _CatalogSnapshot:
        """The attachable catalog as (name, entry object) pairs, name-sorted.

        Registering, removing, or replacing a tool under the same name
        changes the snapshot and invalidates the prompt cache. Mutating a
        tool in place is not detected; call invalidate_prompt_cache().
        """
        return tuple(
            sorted(
                self.tool_registry.get_all_tools().items(),
                key=lambda pair: pair[0],
            )
        )

    def _with_boundary_stop(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """The call's options with the action boundary added as a stop sequence.

        When the model declares stop, this planner's own call also stops at
        _ACTION_BOUNDARY_STOP, so a model that goes on to write the tool's
        observation itself is cut there. Stop sequences add up across the
        layers (the model's configured ones, the run's, the call's), so the
        call carries the run's and its own stops, each once in that order,
        with the boundary appended once; it is added at this call only and
        never enters the run's options. A model that does not declare stop
        gets none. A tool input with a line that starts with the boundary is
        cut there and fails to parse, and the parse retries end in the typed
        parse failure, never a dispatched half-call. When the model declares
        a stop-count limit (max_stop_sequences) the run's and the call's
        stops plus the boundary must fit it; otherwise the call is refused
        before any request is sent. Stops configured on the model are the
        adapter's own; its merged check refuses those past the limit.

        Raises:
            ConfigurationError: When the run's and the call's stops already
                hold as many sequences as the model takes, so the boundary
                cannot be added.
        """
        llm = self.llm
        if llm is None:
            return options
        capabilities = llm.get_model_capabilities()
        declared = capabilities.generation_options
        if type(declared) is not frozenset or "stop" not in declared:
            return options
        stops: List[str] = []
        # Each entry is checked as an exact str before it is kept, so a set
        # keeps the dedup linear in the total length of the stop lists.
        seen: Set[str] = set()
        for stop in (current_generation_options().get("stop"), options.get("stop")):
            if stop is None:
                continue
            if type(stop) is str:
                entries: List[object] = [stop]
            elif type(stop) is list or type(stop) is tuple:
                entries = list(stop)
            else:
                # A malformed stop is the model's option check to refuse, typed.
                return options
            for entry in entries:
                if type(entry) is not str:
                    return options
                if entry not in seen:
                    seen.add(entry)
                    stops.append(entry)
        if _ACTION_BOUNDARY_STOP in stops:
            return options
        # Read by exact type, like the declaration above; a forged limit
        # reads as none and the model's own option check still applies.
        limit = capabilities.max_stop_sequences
        if type(limit) is int and len(stops) + 1 > limit:
            noun = "sequence" if limit == 1 else "sequences"
            raise ConfigurationError(
                f"{type(self).__name__} cannot add its action boundary stop: the "
                f"model takes at most {limit} stop {noun} per request and the "
                f"run's and the call's stops hold {len(stops)}, so pass at most "
                f"{limit - 1} stop sequences of your own."
            )
        return {**options, "stop": [*stops, _ACTION_BOUNDARY_STOP]}

    def _continuation_prompt(self) -> str:
        """The user turn a continuation step sends after the observations.

        It states no outcome of its own: each call's outcome is already in
        its observation (a failed call's observation is the typed error's
        rendering), and a call that ran can still report a failed check in
        its output. It names an error first and gates the final answer on
        what the observations show, because a small model reads a write
        confirmation or an error as the answer when told first to finish;
        it still asks for no checks the user did not ask for. A subclass
        overrides it to reword.
        """
        return _CONTINUATION_PROMPT

    def _resolve_user_input(
        self, history: List[Message], user_input: Optional[str]
    ) -> Optional[str]:
        """Resolve the input the prompt is built with.

        Mid-session, SimpleAgent drives follow-up steps with user_input None
        as the continuation signal; with a non-empty history the prompt then
        ends on _continuation_prompt(), a user turn, because a request that
        ends on an observation gives a model no turn to answer. An explicit
        string, the empty one included, is a real user message and passes
        through untouched.
        """
        if user_input is None and history:
            return self._continuation_prompt()
        return user_input

    # Builder machinery and the prompt cache.

    @property
    def prompt_builder(self) -> PromptBuilder:
        """The planner's prompt content: the source builder, for customization.

        Read it to inspect the current content, export it through
        AgentFactory.save or save_agent_config as an editing scaffold, or
        mutate it for programmatic tweaks. Mandatory format instructions are
        merged at build time whatever the builder carries. After an in-place
        mutation, re-assign this property or call invalidate_prompt_cache();
        the prepared-prompt cache cannot see in-place edits.
        """
        if self._user_prompt_builder is not None:
            return self._user_prompt_builder
        return self._default_builder

    @prompt_builder.setter
    def prompt_builder(self, value: PromptBuilder):
        """Swap the planner's prompt content at runtime.

        The supported surface for every load-new-prompts flow: a builder
        from an agent config file, an optimized configuration coming back
        from fair_prompt_optimizer (load_prompts_into_agent drives this), an
        A/B variant mid-experiment, or a per-model overlay. Assignment
        invalidates the prepared-prompt cache, so the next plan call rebuilds
        from the new content with the mandatory rules merged.
        demos/demo_agent_config_export_load.py shows the save, edit, and
        hot-swap loop.
        """
        self._user_prompt_builder = value
        self._prepared_cache = None
        self._schema_cache = None

    @property
    def tool_registry(self) -> AbstractToolRegistry:
        """The attached tool registry.

        Assignment invalidates the prepared-prompt cache so a swapped
        registry never serves a stale catalog. None is refused: a planner
        without tools is a miswiring.
        """
        return self._tool_registry

    @tool_registry.setter
    def tool_registry(self, value: AbstractToolRegistry):
        if value is None:
            raise ConfigurationError(
                f"{type(self).__name__} requires a tool registry; without one "
                "it would silently prompt the model with an empty catalog."
            )
        self._tool_registry = value
        self._prepared_cache = None
        self._schema_cache = None

    def invalidate_prompt_cache(self) -> None:
        """Force the next plan call to rebuild the prepared prompt.

        Needed after an in-place edit to the prompt builder or to a tool,
        which the cache cannot see. A ToolCatalogEntry renders its text at
        construction, so editing one in place needs a replacement entry,
        not invalidation.
        """
        self._prepared_cache = None
        self._schema_cache = None

    @staticmethod
    def _same_snapshot(cached: _CatalogSnapshot, snapshot: _CatalogSnapshot) -> bool:
        """Whether two catalog snapshots hold the same names and entry objects.

        Names compare by value; every catalog entry compares by identity,
        never __eq__.
        """
        if len(cached) != len(snapshot):
            return False
        return all(
            cached_name == name and cached_entry is entry
            for (cached_name, cached_entry), (name, entry) in zip(cached, snapshot)
        )

    def _prepared_builder(self, path: Optional[_CallPath] = None) -> PromptBuilder:
        """The merged, catalog-attached builder for a call path, prepared once and cached.

        Preparation clones the source builder, merges the path's mandatory
        instructions, checks the examples, and renders every catalog entry's
        schema to text, so it runs once per (builder, catalog, path) rather
        than on every plan call. The prepared builder is only read after
        preparation, so reuse across calls is safe. path None is the path a
        call would take.
        """
        if path is None:
            path = self._call_path()
        source = self.prompt_builder
        if source.tool_instructions:
            raise ConfigurationError(
                "Hand-written tool_instructions on the prompt builder are not "
                "supported; tool descriptions are generated from the registry."
            )
        snapshot = self._catalog_snapshot()
        key = path.constrained
        # Bind once and read from the local so a concurrent invalidation
        # between the freshness check and the read cannot hit a None cache.
        cache = getattr(self, "_prepared_cache", None)
        cached = None if cache is None else cache.get(key)
        if (
            cached is not None
            and cached[0] is source
            and self._same_snapshot(cached[1], snapshot)
        ):
            return cached[2]

        source.check_names(reserved=self._mandatory_names())
        self._check_examples(source)
        local_builder = source.clone()
        instructions = (
            self._constrained_instructions()
            if path.constrained
            else self._mandatory_instructions()
        )
        local_builder.format_instructions = (
            instructions + local_builder.format_instructions
        )
        self._attach_catalog(local_builder, path)
        # A cache built for another source or catalog is dropped whole, so
        # the two paths never hold builders of different catalogs.
        fresh = {
            cached_key: entry
            for cached_key, entry in (cache or {}).items()
            if entry[0] is source and self._same_snapshot(entry[1], snapshot)
        }
        fresh[key] = (source, snapshot, local_builder)
        self._prepared_cache = fresh
        return local_builder

    def _prepare_and_build_messages(
        self,
        history: List[Message],
        user_input: Optional[str],
        path: Optional[_CallPath] = None,
    ) -> List[Message]:
        """Build the LLM message list, always including the path's mandatory rules.

        path None is the path a call would take.
        """
        resolved_input = self._resolve_user_input(history, user_input)
        return self._prepared_builder(path).build_message_list(history, resolved_input)

    def render_system_prompt(self) -> str:
        """The complete system prompt this planner sends the model.

        Renders the prepared builder with the mandatory format instructions
        of the path a call would take merged and the tool catalog
        attached: everything the model sees except the conversation appended
        at plan time. Read-only; shares the prepared-prompt cache with plan.
        """
        return self._prepared_builder().build_system_prompt_string()

    def apply_prompt_configuration(self, content: PromptContent) -> None:
        """Apply loadable prompt content and invalidate the prepared-prompt cache.

        The builder takes the prompt fields (PromptContent.apply_to); this
        planner takes content's constrained_decoding as its keyword when the
        content records one. A switch the content leaves None is not
        recorded there, and the planner keeps its own (an exported document
        always records it).

        Raises:
            ConfigurationError: When the switch is not one the planner
                keyword takes.
        """
        _check_switch(content.constrained_decoding)
        content.apply_to(self.prompt_builder)
        if content.constrained_decoding is not None:
            self._constrained_decoding = content.constrained_decoding
        self.invalidate_prompt_cache()

    def capture_prompt_configuration(self) -> PromptCapture:
        """Capture the structured prompt surface this planner would send the model.

        system_prompt is rendered with the time line off, so it is stable;
        temporal_context records the switch the prepared builder resolves,
        and temporal_context_time the configured pin, never a clock reading.
        content carries the planner's constrained_decoding keyword (None
        follows the setting); constrained_decoding records the value it
        resolves to. reply_format records the configured reply format,
        whatever path the capture is taken on, while the instructions and
        the system prompt follow the path a call would take.
        """
        from fairlib.core.config import resolve_setting

        path = self._call_path()
        prepared = self._prepared_builder(path)
        stable_system_prompt = prepared.build_system_prompt_string(
            temporal_context=False
        )
        pinned = resolve_setting(None, "prompts", "temporal_context_time")
        instructions = (
            self._constrained_instructions()
            if path.constrained
            else self._mandatory_instructions()
        )
        content = PromptContent.from_builder(self.prompt_builder).model_copy(
            update={"constrained_decoding": self._constrained_decoding}
        )
        return PromptCapture(
            content=content,
            mandatory_instructions=[instruction.text for instruction in instructions],
            tool_instructions=prepared.render_tool_catalog(),
            system_prompt=stable_system_prompt,
            reply_format=self.reply_format,
            stream_enabled=self._stream,
            temporal_context=resolve_setting(
                prepared.temporal_context, "prompts", "temporal_context"
            )
            is True,
            temporal_context_time=None if pinned is None else pinned.isoformat(),
            constrained_decoding=self._constrained_decoding_on(),
        )

    # Plan entry points.

    def plan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Synchronous wrapper around aplan.

        messages is the full conversation history, named to match the
        AbstractPlanner contract. Inside a running event loop the wrapper
        cannot block, so it raises ConfigurationError directing the caller
        to aplan.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aplan(messages, user_input, **kwargs))
        raise ConfigurationError(
            "plan() cannot be called from inside a running event loop; "
            "await aplan() instead."
        )

    async def aplan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Build the prompt, invoke the LLM, and parse the response.

        messages is the full conversation history. Two kwargs are read:
        step, the agent loop step, which is stamped onto stream events
        when streaming is enabled, and generation_options, the call's
        provider-neutral generation options (max_tokens, temperature, ...)
        forwarded to the model as keyword arguments. The call's path is
        decided first (_call_path): a constrained call also carries the
        action schema as response_schema and no boundary stop, a text call
        adds the boundary stop (_with_boundary_stop); a streamed call states
        its reply_format on the start event. A parse failure carries the
        usage of the call that produced the text, so a caller can tell a
        truncated turn from a malformed one. A step the parser reads is
        returned carrying that usage, so the agent can judge a tool call
        whose model call reports done_reason LENGTH.
        """
        step_number = kwargs.get("step")
        path = self._call_path(step=step_number, announce=True)
        prepared = self._prepare_and_build_messages(messages, user_input, path)
        run_options = checked_generation_options(kwargs.get("generation_options"))
        options: Dict[str, Any]
        if path.constrained:
            # The boundary stop is a text-path device: on a constrained call
            # the schema ends the reply.
            options = {**run_options, "response_schema": copy.deepcopy(path.schema)}
        else:
            options = self._with_boundary_stop(run_options)
        usage: Optional[Usage]
        if self._stream:
            # Deltas are emitted as ModelStream events on the bound bus; the
            # accumulated text takes the same parse path below.
            streamed = await consume_model_stream(
                self.llm,
                prepared,
                events=self._event_bus,
                source=StreamSource.PLANNER,
                step=step_number,
                generation_options=options,
                reply_format=self._wire_format(path),
            )
            content: object = streamed.text
            usage = streamed.usage
        else:
            response_message = await self.llm.ainvoke(prepared, **options)
            content = response_message.content
            usage = reply_usage(response_message)
        # A missing or non-string completion is refused before any reader
        # runs, whatever the reply format and the count.
        if not isinstance(content, str):
            raise PlannerParseError(
                f"{type(self).__name__}: the model returned no usable text "
                "content to parse.",
                raw_output=repr(content),
                usage=usage,
            )
        try:
            step = self._parse_reply(content, path)
        except PlannerParseError as exc:
            if exc.usage is None:
                exc.usage = usage
            raise
        # The step carries the usage of the call that produced it, so the
        # turn stored in memory (format_turn_for_memory) keeps the record and
        # the agent judges a step the output budget cut off; and the reply
        # text, so a refusal of the step quotes what the model wrote.
        if usage is None:
            return dataclasses.replace(step, raw_text=content)
        return dataclasses.replace(step, usage=usage, raw_text=content)

    # The call path: constrained or text.

    def _constrained_decoding_on(self) -> bool:
        """Whether a call may be constrained: the keyword, else planner.constrained_decoding."""
        explicit = getattr(self, "_constrained_decoding", None)
        if explicit is not None:
            return explicit
        from fairlib.core.config import resolve_setting

        return (
            resolve_setting(None, "planner", "constrained_decoding", required=True)
            is True
        )

    def _call_path(
        self, *, step: Optional[int] = None, announce: bool = False
    ) -> _CallPath:
        """The path a call takes, read from the switches and the model's capability record.

        A call is constrained when the switch is on, the model declares
        response_schema, and its response_schema_refusal gives no reason
        for the action schema. When the model declares the option and
        gives a reason, the call takes the text path, and with announce
        ConstrainedDecodingDeclinedEvent fires on the bound bus (a warning
        log line when none is bound). A model that does not declare the option takes
        the text path with no event.

        Raises:
            ConfigurationError: When the model's refusal check raises
                something that is not a fairlib error, or the action schema
                cannot be built from the catalog (action_json_schema).
        """
        llm = getattr(self, "_llm", None)
        if llm is None or not self._constrained_decoding_on():
            return _CallPath(False, None)
        if not declares_response_schema(llm):
            return _CallPath(False, None)
        schema = self._action_schema()
        reason = self._schema_refusal(llm, schema)
        if reason is None:
            return _CallPath(True, schema)
        if announce:
            self._announce_decline(llm, reason, step)
        return _CallPath(False, None)

    def _action_schema(self) -> Dict[str, Any]:
        """The action schema over the attached catalog (action_json_schema), cached per catalog.

        A batch planner (more than one action per turn) gets the batch
        form, bounded by its count.

        Raises:
            ConfigurationError: As action_json_schema.
        """
        snapshot = self._catalog_snapshot()
        cached = getattr(self, "_schema_cache", None)
        if cached is not None and self._same_snapshot(cached[0], snapshot):
            return cached[1]
        tools = {
            name: tool.input_schema
            for name, tool in self.tool_registry.get_all_tools().items()
        }
        schema = action_json_schema(
            tools, max_actions=self._max_actions_per_turn if self._batch else None
        )
        self._schema_cache = (snapshot, schema)
        return schema

    @staticmethod
    def _schema_refusal(
        llm: AbstractChatModel, schema: Dict[str, Any]
    ) -> Optional[str]:
        """The model's reason it cannot carry schema (response_schema_refusal), bounded, or None.

        The model reads a copy, so the cached schema is never changed. A
        reason that is not a str is reported by its type.

        Raises:
            ConfigurationError: When the refusal check raises something that
                is not a fairlib error.
        """
        try:
            reason = llm.response_schema_refusal(copy.deepcopy(schema))
        except Exception as exc:  # noqa: BLE001 - a refusal method is adapter code
            if exact_isinstance(exc, FairlibError):
                raise
            raise ConfigurationError(
                f"{type_name(llm)} could not judge the planner's action schema: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from exc
        if reason is None:
            return None
        if not exact_isinstance(reason, str):
            return f"its refusal check returned {type_name(reason)}"
        return bounded(exact_str(reason), _DECLINE_REASON_CHARS)

    def _announce_decline(
        self, llm: AbstractChatModel, reason: str, step: Optional[int]
    ) -> None:
        """Fire ConstrainedDecodingDeclinedEvent for a call the model cannot constrain."""
        bus = getattr(self, "_event_bus", None)
        if bus is None:
            logger.warning(
                "%s: the model declines the action schema, so the call takes "
                "the text path: %s",
                type(self).__name__,
                reason,
            )
            return
        model_name, provider = resolve_model_identity(lambda: llm.describe_config())
        bus.emit(
            ConstrainedDecodingDeclinedEvent(
                model_name=model_name, provider=provider, reason=reason, step=step
            )
        )

    def _wire_format(self, path: _CallPath) -> ReplyFormat:
        """The wire format a call on path asks for, stated on its stream start event.

        A constrained call asks for the JSON action object; a text-path call
        for the configured reply format.
        """
        if path.constrained:
            return ReplyFormat.JSON_ACTION
        return self.reply_format

    # Reading a reply.

    def _parse_reply(
        self, response_text: str, path: _CallPath
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Read a reply on the path its call took."""
        if path.constrained:
            return self._parse_json_action(response_text)
        return self._parse_response(response_text)

    def _reply_shape(self, fmt: ReplyFormat) -> str:
        """The whole reply in fmt, as a refusal states it, with bracket placeholders."""
        if fmt is ReplyFormat.KEY_VALUE:
            return KEY_VALUE_REPLY_SHAPE
        if self._batch:
            return (
                '{"thought": "[your reasoning]", "actions": [{"tool_name": '
                '"[tool name]", "tool_input": [the tool_input of its Example call]}]}'
            )
        return (
            '{"thought": "[your reasoning]", "action": {"tool_name": '
            '"[tool name]", "tool_input": [the tool_input of its Example call]}}'
        )

    def _refuse_unencodable(self, value: str, field: str, response_text: str) -> None:
        """Refuse a thought or tool name holding a lone surrogate, before it is stored.

        A stored turn carrying it would make a provider call that encodes
        the history as UTF-8 fail, so the reply is refused as a parse error
        that names the field and quotes nothing from the reply.

        Raises:
            PlannerParseError: When UTF-8 cannot encode value.
        """
        if not _utf8_encodable(value):
            raise PlannerParseError(
                f"{type(self).__name__}: {_unpaired_surrogate_note(field)}",
                raw_output=response_text,
            )

    def _refused_reply(self, reason: str, response_text: str) -> PlannerParseError:
        """The JSON reader's parse error for a reply that is not the action object, stating its shape."""
        shape = self._reply_shape(ReplyFormat.JSON_ACTION)
        return PlannerParseError(
            f"{type(self).__name__}: {reason} The reply is exactly one JSON "
            f"object of this shape, and nothing else: {shape}",
            raw_output=response_text,
        )

    def _parse_json_action(
        self, response_text: str
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Read a reply that is exactly the action object action_json_schema describes.

        The reply is read by read_json_strict, so nothing is repaired: a
        fence, a preamble, trailing text, an invalid escape, a raw control
        character, a repeated key, NaN or a number that overflows is
        refused. The object holds exactly thought (a string) and action (or,
        above one action per turn, actions: one to max_actions_per_turn
        tool actions, or the final_answer action alone); each action holds
        exactly tool_name and tool_input, tool_input is one JSON object, and
        a final_answer's is {"text": "..."}. The tool's own input is the
        executor's to validate.

        Raises:
            PlannerParseError: On any deviation, stating the expected shape.
        """
        if not exact_isinstance(response_text, str):
            raise PlannerParseError(
                f"{type(self).__name__}: the completion was not text.",
                raw_output=repr(response_text),
            )
        text = exact_str(response_text)
        try:
            data = read_json_strict(text)
        except PlannerParseError as exc:
            raise self._refused_reply(
                f"the reply is not one JSON object: {exception_text(exc)}"
                f"{self._unclosed_object_note(text, 'The reply')}",
                text,
            ) from exc
        batch = self._batch
        key = "actions" if batch else "action"
        if not exact_isinstance(data, dict):
            raise self._refused_reply(
                f"the reply is JSON {type_name(data)}, not an object.", text
            )
        extra = [name for name in data if name not in ("thought", key)]
        if extra or "thought" not in data or key not in data:
            raise self._refused_reply(
                f"the object holds the keys {_quoted_keys(data)}; it holds "
                f"exactly 'thought' and '{key}'.",
                text,
            )
        thought = data["thought"]
        if not exact_isinstance(thought, str):
            raise self._refused_reply("'thought' is not a string.", text)
        self._refuse_unencodable(thought, "the 'thought'", text)
        if not batch:
            read = self._json_action(data[key], text, ReplyFormat.JSON_ACTION)
            # The reads are this planner's own values, so isinstance narrows them.
            if isinstance(read, str):
                return FinalAnswer(text=read)
            return ToolCallBatch(thought=Thought(text=thought), actions=(read,))
        elements = data[key]
        ceiling = self._max_actions_per_turn
        if not exact_isinstance(elements, list) or not 1 <= len(elements) <= ceiling:
            raise self._refused_reply(
                f"'actions' is not an array of 1 to {ceiling} actions.", text
            )
        reads = [
            self._json_action(element, text, ReplyFormat.JSON_ACTION)
            for element in elements
        ]
        answers = [read for read in reads if isinstance(read, str)]
        if answers:
            if len(reads) != 1:
                raise self._refused_reply(
                    "'final_answer' must be the only action in the turn; it "
                    "cannot be batched with tool calls.",
                    text,
                )
            return FinalAnswer(text=answers[0])
        actions = tuple(read for read in reads if isinstance(read, Action))
        return ToolCallBatch(thought=Thought(text=thought), actions=actions)

    def _json_action(
        self, element: object, response_text: str, fmt: ReplyFormat
    ) -> Union[str, Action]:
        """One action object of a strict read: the final answer's text, or the tool call.

        fmt is the format of the reader that read the reply; a refusal of
        the action's input shows the tool's Example call in it.

        Raises:
            PlannerParseError: When element is not an object of exactly
                tool_name and tool_input, tool_name is not a non-empty
                string, tool_input is missing or null (_missing_tool_input),
                or tool_input is not one JSON object ({"text": "..."} for
                final_answer, its text one UTF-8 can encode), or a tool's
                tool_input holds a lone surrogate in a key or a string
                (strict_json_data), named by its key path and quoted from
                nowhere, so every step a reader returns is JSON data.
        """
        if not exact_isinstance(element, dict):
            raise self._refused_reply("an action is not an object.", response_text)
        extra = [name for name in element if name not in ("tool_name", "tool_input")]
        if extra:
            raise self._refused_reply(
                f"an action holds the keys {_quoted_keys(element)}; it holds "
                "exactly 'tool_name' and 'tool_input'.",
                response_text,
            )
        tool_name = element.get("tool_name")
        if not exact_isinstance(tool_name, str) or not exact_str(tool_name):
            raise self._refused_reply(
                "an action's 'tool_name' is not a non-empty string.", response_text
            )
        name = exact_str(tool_name)
        self._refuse_unencodable(name, "an action's 'tool_name'", response_text)
        tool_input = element.get("tool_input")
        if tool_input is None:
            raise self._missing_tool_input(name, response_text, fmt)
        if names_final_answer(name):
            text = _final_answer_object_text(tool_input)
            if text is None:
                raise PlannerParseError(
                    f"{type(self).__name__}: the final_answer action's tool_input "
                    "is one JSON object holding only the answer's text. "
                    f"{self._input_hint(name, fmt)}",
                    raw_output=response_text,
                )
            if not _utf8_encodable(text):
                # The answer could not reach the user, so the refusal names
                # the cause and quotes nothing from the reply.
                note = _unpaired_surrogate_note("the final_answer action's text")
                raise PlannerParseError(
                    f"{type(self).__name__}: {note} {self._input_hint(name, fmt)}",
                    raw_output=response_text,
                )
            return text
        if not exact_isinstance(tool_input, dict):
            raise PlannerParseError(
                f"{type(self).__name__}: the tool_input of "
                f"{_quoted_name(name)} is JSON {type_name(tool_input)}; it is "
                f"one JSON object. {self._input_hint(name, fmt)}",
                raw_output=response_text,
            )
        # read_json_strict has refused everything else strict_json_data
        # refuses, so what it can still find here is a lone surrogate.
        try:
            checked = strict_json_data(
                tool_input, what=f"the tool_input of {_quoted_name(name)}"
            )
        except ConfigurationError as exc:
            raise PlannerParseError(
                f"{type(self).__name__}: {exception_text(exc)} In a JSON "
                f"string, {_SURROGATE_REMEDY} {self._input_hint(name, fmt)}",
                raw_output=response_text,
            ) from exc
        return Action(tool_name=name, tool_input=checked)

    def _parse_key_value(self, response_text: str) -> Union[ToolCallBatch, FinalAnswer]:
        """Read a key-value text-path reply: the key-value block, or the JSON action object.

        A reply that opens with "{" is read as the JSON action object
        (_parse_json_action), the shape this planner stores a turn the
        key-value block cannot carry in. Otherwise it is the key-value
        block, and the text after tool_input: through the end of the
        response is exactly one JSON object, read by read_json_strict (a
        final answer's is {"text": "..."}); bare text, field text, a fence
        or text after the object is refused.

        Raises:
            PlannerParseError: When the reply is neither shape, or its
                tool_input is not one JSON object.
        """
        planner_name = type(self).__name__
        if not isinstance(response_text, str):
            raise PlannerParseError(
                f"{planner_name}: the completion was not text.",
                raw_output=repr(response_text),
            )
        if response_text.lstrip().startswith("{"):
            return self._parse_json_action(response_text)
        match = match_key_value_reply(response_text)
        if match is None:
            missing = missing_key_value_labels(response_text)
            raise PlannerParseError(
                key_value_shape_error_text(
                    planner_name, missing, self._reply_shape(ReplyFormat.KEY_VALUE)
                ),
                raw_output=response_text,
                missing_labels=missing,
            )
        tool_name = match.tool_name.strip()
        if not tool_name:
            raise PlannerParseError(
                f"{planner_name}: parsed action block was missing a "
                "tool_name. Every Action must specify a non-empty "
                "'tool_name'.",
                raw_output=response_text,
            )
        remainder = match.tool_input_remainder().strip()
        try:
            tool_input = read_json_strict(remainder)
        except PlannerParseError as exc:
            raise PlannerParseError(
                f"{planner_name}: the tool_input of {_quoted_name(tool_name)} is not one "
                f"JSON object with nothing after it: {exception_text(exc)}"
                f"{self._unclosed_object_note(remainder, 'The tool_input')} "
                f"{self._input_hint(tool_name, ReplyFormat.KEY_VALUE)}",
                raw_output=response_text,
            ) from exc
        read = self._json_action(
            {"tool_name": tool_name, "tool_input": tool_input},
            response_text,
            ReplyFormat.KEY_VALUE,
        )
        if isinstance(read, str):
            return FinalAnswer(text=read)
        thought = match.thought.strip()
        self._refuse_unencodable(thought, "the Thought", response_text)
        return ToolCallBatch(thought=Thought(text=thought), actions=(read,))

    @staticmethod
    def _unclosed_object_note(text: str, subject: str) -> str:
        """A sentence counting the braces text opens and closes when it leaves an object open, else "".

        Braces inside a JSON string are not counted. The sentence states
        the two counts only, so it quotes nothing the model wrote.
        """
        opens = closes = 0
        in_string = escaped = False
        for char in text:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                opens += 1
            elif char == "}":
                closes += 1
        if opens <= closes:
            return ""
        return (
            f" {subject} opens {opens} '{{' and closes {closes} '}}', so an "
            "object is left open; close every object it opens."
        )

    def _input_hint(self, tool_name: str, fmt: ReplyFormat) -> str:
        """The input fields and the whole Example call of tool_name in fmt, as a refusal shows them.

        fmt is the format of the reader that refused the reply, so the
        call shown is one that reader accepts; the hint is the one the
        catalog renders through the same composer. A name that is not in
        the catalog is quoted, bounded, and never placed in an example.
        """
        if tool_name == FINAL_ANSWER_TOOL:
            schema: Optional[type] = FinalAnswerInput
        else:
            schema = self._tool_schema(tool_name)
        if schema is None:
            return f"{_quoted_name(tool_name)} is not a tool in the catalog."
        hint = render_schema_hint(
            schema, tool_name=tool_name, example_call=self._example_call(fmt)
        )
        return f"The input of {_quoted_name(tool_name)}:\n{hint}"

    def _missing_tool_input(
        self, tool_name: str, response_text: str, fmt: ReplyFormat
    ) -> PlannerParseError:
        """The parse error for an action whose tool_input is missing or null, naming the input it takes in fmt."""
        return PlannerParseError(
            f"{type(self).__name__}: the action for {_quoted_name(tool_name)} "
            "has no tool_input; tool_input is the tool's input as one JSON "
            f"object. {self._input_hint(tool_name, fmt)}",
            raw_output=response_text,
        )

    # Shared helpers.

    def _tool_schema(self, tool_name: str) -> Optional[type]:
        """The registered tool's input schema, or None when the tool is not registered."""
        tool = self.tool_registry.get_all_tools().get(tool_name)
        if tool is None:
            return None
        return tool.input_schema

    # The stored turn and the observation.

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        """Serialize a plan step in the shape the reader of its path accepts.

        Stored history then reinforces the format the model is expected to
        emit. The JSON form holds "thought" and "action" at one action per
        turn and "thought" and "actions" above it, written on one line. A
        KEY_VALUE planner on the text path stores the key-value block, the
        final_answer case included, so a raw-prose assistant message never
        teaches the model to drop the format; a turn the block cannot carry
        (a tool input that is not one object, a thought that is not equal
        to its strip or holds a line the reader takes for a format label, a
        tool name that tool_name_refusal refuses, or a thought or name
        holding a lone surrogate) is stored in the JSON form, and so is every turn when a call would
        be constrained, the shape that call's schema forces. The thought is
        stored as given.

        A final answer is stored as its {"text": "..."} input
        (final_answer_tool_input) written by json.dumps, so it reparses to
        the same text; a text holding a lone surrogate is stored as its
        escape, which the reader refuses, and the run that approved it
        still returns it. A tool batch's tool_input is checked as JSON data
        (strict_json_data) before it is written, and no value is converted
        to text.

        Raises:
            ConfigurationError: When a FinalAnswer's text is not a str, a
                tool batch holds more actions than max_actions_per_turn, or
                a tool batch's thought text is not a str or its tool_input
                is not JSON data (a value JSON cannot write, a non-finite
                float, a key that is not a str, a lone surrogate), naming
                the tool and the key path.
        """
        planner_name = type(self).__name__
        key_value = (
            self.reply_format is ReplyFormat.KEY_VALUE
            and not self._call_path().constrained
        )
        if isinstance(step, FinalAnswer):
            text = step.text
            if not isinstance(text, str):
                raise ConfigurationError(
                    f"{planner_name}: the final_answer step's text is "
                    f"{type_name(text)}, not a str, so the turn cannot be stored."
                )
            final_input = final_answer_tool_input(exact_str(text))
            if key_value:
                return Message(
                    role="assistant",
                    usage=step.usage,
                    content=key_value_turn_text(
                        "(final answer)", FINAL_ANSWER_TOOL, json.dumps(final_input)
                    ),
                )
            return self._dump_turn(
                "(final answer)",
                [{"tool_name": FINAL_ANSWER_TOOL, "tool_input": final_input}],
                step.usage,
            )
        count = self._max_actions_per_turn
        if len(step.actions) > count:
            raise ConfigurationError(
                f"{planner_name}: the turn holds {len(step.actions)} tool calls "
                f"and this planner's max_actions_per_turn is {count}, so the "
                "turn cannot be stored."
            )
        actions = step.actions
        names = ", ".join(_quoted_name(action.tool_name) for action in actions)
        thought = step.thought.text
        if not isinstance(thought, str):
            raise ConfigurationError(
                f"{planner_name}: the thought of the turn calling {names} is "
                f"{type_name(thought)}, not a str, so the turn cannot be stored."
            )
        thought = exact_str(thought)
        stored = []
        for action in actions:
            try:
                tool_input = strict_json_data(
                    action.tool_input,
                    what=f"the tool_input of {_quoted_name(action.tool_name)}",
                )
            except ConfigurationError as exc:
                raise ConfigurationError(
                    f"{planner_name}: the turn cannot be stored: {exception_text(exc)}"
                ) from exc
            stored.append({"tool_name": action.tool_name, "tool_input": tool_input})
        first = stored[0]
        if (
            key_value
            and exact_isinstance(first["tool_input"], dict)
            and key_value_thought_carries(thought)
            and _utf8_encodable(thought)
            and tool_name_refusal(first["tool_name"]) is None
        ):
            return Message(
                role="assistant",
                usage=step.usage,
                content=key_value_turn_text(
                    thought, first["tool_name"], json.dumps(first["tool_input"])
                ),
            )
        return self._dump_turn(thought, stored, step.usage)

    def _dump_turn(
        self, thought: str, actions: List[Dict[str, Any]], usage: Optional[Usage]
    ) -> Message:
        """Serialize a turn in the JSON form of this planner's count, on one line.

        actions holds one entry at one action per turn ("action") and up to
        the count above it ("actions"). usage is the record of the model
        call that produced the step; the stored turn carries it so the
        session trace does.
        """
        payload: Dict[str, Any] = {"thought": thought}
        if self._batch:
            payload["actions"] = actions
        else:
            payload["action"] = actions[0]
        return Message(role="assistant", content=json.dumps(payload), usage=usage)

    def format_observation_for_memory(
        self, tool_name: str, observation: str, call_id: Optional[str] = None
    ) -> Message:
        """Render one tool result; above one action per turn it is tagged with its tool.

        At one action per turn the result takes the interface's shape. A
        batch tags each observation with its tool after the "Observation: "
        label, so N results pair to N calls; the metadata marker rides along
        because memory recognizes observations by it, and the turn is a user
        turn in position, like the interface's.
        """
        if not self._batch:
            return super().format_observation_for_memory(
                tool_name, observation, call_id
            )
        # tool_call_id belongs only on role="tool" messages, so it is not
        # carried here. The tag is bounded because a name the registry did
        # not resolve is model text; a registered name is never that long.
        tag = bounded(tool_name, MAX_QUOTED_KEY_CHARS)
        return Message(
            role="user",
            content=f"{OBSERVATION_PREFIX}[{tag}] {observation}",
            metadata={OBSERVATION_MARKER_KEY: True},
        )


def _quoted_name(name: str) -> str:
    """A tool name a reply wrote, quoted and bounded for a refusal."""
    return repr(bounded(name, MAX_QUOTED_KEY_CHARS))


def _quoted_keys(data: Mapping[str, Any]) -> str:
    """The keys of an object a reply wrote, quoted and bounded for a refusal."""
    keys = [_quoted_name(exact_str(key)) for key in list(data)[:8]]
    more = len(data) - len(keys)
    listed = ", ".join(keys) if keys else "none"
    return listed + (f" and {more} more" if more > 0 else "")


def _json_example_call(tool_name: str, input_text: str) -> str:
    """A catalog entry's Example call in the JSON action format.

    The name is written by json.dumps, so a name holding a quote, a
    backslash or a non-ASCII character reads back exactly; input_text is
    the entry's tool_input text as given, never rendered again here.
    """
    return (
        'Example call: {"tool_name": '
        + json.dumps(tool_name)
        + ', "tool_input": '
        + input_text
        + "}"
    )
