# fairlib.modules.planning/base_text_planner.py
"""Shared shell for the text planners.

ReActPlanner, SimpleReActPlanner, and MultiActionReActPlanner all drive the
same loop: merge the mandatory format instructions their parser depends on
into the prompt builder, attach the tool catalog, build the message list,
invoke the LLM, and parse the response or raise PlannerParseError. This
base owns that loop; a subclass supplies only the hooks that differ.

"Text" names the transport: these planners obtain structure by parsing text
completions under a format contract. A native tool-calling planner has no
contract to merge and no text to parse, so it does not subclass this base.

fairlib ships no prompt content. A planner contributes the mandatory format
instructions (in code, not overridable) and the live tool catalog rendered
from the registry. Role, workflow guidance, and worked examples are
application content supplied through the prompt_builder parameter or
property.

Hooks a subclass provides:
    _mandatory_instructions: the format rules the parser depends on, each
        named, so no application entry can take one of those names.
    _parse_response: text -> FinalAnswer or ToolCallBatch, raising
        PlannerParseError on any deviation.
    _example_turns: optional; splits a worked example into the response
        turns it demonstrates. The default takes the JSON objects that
        start a line.
    _attach_catalog: optional; the default renders the tool registry plus
        the final_answer instruction.
    _continuation_prompt: optional; the user turn sent after an
        observation when the loop continues with no new user input. The
        default states no outcome of its own; override it to reword.
    _resolve_user_input: optional; transforms the incoming user input
        before the build.

Every example in the builder must parse through the planner's own parser.
The check runs when the prompt is prepared and raises ConfigurationError
naming the example, so an example that teaches a shape the parser rejects
fails once, loudly, instead of costing a retry on every call.

The prepared builder is cached per (source builder, catalog snapshot) so a
long run does not re-render every tool schema per step. Re-assigning
prompt_builder or tool_registry, or a catalog entry change, invalidates it;
in-place edits are not detected and need invalidate_prompt_cache().

Each call takes one of two paths, decided per call. On the constrained path
the model declares response_schema and can express the planner's action
schema (action_json_schema over the catalog), so the call carries that
schema, adds no action-boundary stop, and the reply is read as exactly one
JSON object (read_json_strict) and checked against the action shape. Any
other call takes the text path, read under planner.tool_input_mode: strict
reads every JSON value with read_json_strict and refuses a tool_input that is
not one JSON object; lenient keeps the readers that repair (key-value field
text, bare text, the repairing JSON decoder). The switches
(planner.constrained_decoding, planner.tool_input_mode, or the planner's
keywords) are read on every call; stream and the sanitizer switch are read
when the planner is built.

Stored JSON turns are serialized on one line (json.dumps with its default
separators), so a deep tool input costs its own size in memory and history
renders in the shape the parser expects.
"""

import abc
import asyncio
import copy
import dataclasses
import json
import re
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Set, Tuple, Union

from fairlib.core.errors import ConfigurationError, FairlibError, PlannerParseError
from fairlib.core.events import (
    ConstrainedDecodingDeclinedEvent,
    ReplyFormat,
    StreamSource,
    ToolInputRepairedEvent,
)
from fairlib.core.generation_options import (
    checked_generation_options,
    current_generation_options,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel, declares_response_schema
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import (
    MAX_QUOTED_KEY_CHARS,
    MIXED_ESCAPES_MESSAGE,
    EscapeMix,
    JsonPath,
    json_string_literal_text,
    read_first_json_value,
    read_json_strict,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
    Usage,
)
from fairlib.core.model_invocation import reply_usage, resolve_model_identity
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.core.prompts.items import ToolCatalogEntry, entry_name
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.prompts.schema_render import render_schema_example, render_schema_hint
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_input_schema import (
    FinalAnswerInput,
    action_json_schema,
    input_schema_keys,
)
from fairlib.modules.planning.example_turns import json_example_turns
from fairlib.modules.planning.json_recovery import event_text
from fairlib.modules.planning.kv_repair import read_field_pairs
from fairlib.modules.planning.parse_helpers import (
    provider_from_llm,
    sanitizer_enabled_from_settings,
)

logger = get_logger(__name__)

PlanStep = Union[FinalAnswer, ToolCallBatch]

# Catalog snapshot: (entry name, entry object) pairs sorted by name. The
# cache holds the entry objects strongly and compares them by identity, so a
# replaced tool whose address is recycled cannot produce a false hit.
_CatalogSnapshot = Tuple[Tuple[str, object], ...]
# Prompt-cache entry: (source builder, catalog snapshot, prepared builder).
_PreparedCache = Tuple[PromptBuilder, _CatalogSnapshot, PromptBuilder]
# Action-schema cache entry: (catalog snapshot, action schema).
_SchemaCache = Tuple[_CatalogSnapshot, Dict[str, Any]]

# The values planner.tool_input_mode and the tool_input_mode keyword take.
_TOOL_INPUT_MODES = ("lenient", "strict")

# Bound on a model's decline reason carried by ConstrainedDecodingDeclinedEvent.
_DECLINE_REASON_CHARS = 500


class _CallPath(NamedTuple):
    """How one planner call is made and read.

    constrained is True when the call carries the action schema; schema is
    that schema (None on the text path). mode is the tool-input mode the
    text path reads under ("lenient" or "strict").
    """

    constrained: bool
    schema: Optional[Dict[str, Any]]
    mode: str


def _check_switches(constrained_decoding: object, tool_input_mode: object) -> None:
    """Refuse a constrained_decoding that is not None or a bool, or a tool_input_mode outside the modes.

    Raises:
        ConfigurationError: Naming the switch and the type it got.
    """
    if constrained_decoding is not None and type(constrained_decoding) is not bool:
        raise ConfigurationError(
            f"constrained_decoding must be None, True or False, got "
            f"{type_name(constrained_decoding)}."
        )
    if tool_input_mode is not None and (
        type(tool_input_mode) is not str or tool_input_mode not in _TOOL_INPUT_MODES
    ):
        raise ConfigurationError(
            "tool_input_mode must be None, 'lenient' or 'strict', got "
            f"{type_name(tool_input_mode)}."
        )


def final_answer_text(tool_input: object, response_text: Optional[str] = None) -> str:
    """The lenient reading of the tool_input a parser read for final_answer.

    The taught shape is the object {"text": "..."}; one whose only key is
    text holding a string is that text. A string is the answer as written,
    with two exceptions. A string that is exactly one {"text": "..."} object
    (surrounding whitespace aside; the taught object, written as text or
    string-encoded) is that text; a string that opens with that object and
    goes on is refused, since which of the two the model meant is not known,
    and so is one that opens that object and never closes it (a reply cut
    off inside the answer). A string that is exactly one complete JSON
    string literal is the JSON rendering of text, and the answer is its
    decoded text value (json_string_literal_text states the rule). Any other
    value came from a JSON parse (another object, a list, a number) and is
    kept as the JSON text it was, never as a Python repr. The strict and
    constrained reads take only the object (_json_action).

    Args:
        tool_input: The final_answer tool_input as the parser read it.
        response_text: The whole reply, carried as a refusal's raw_output;
            None carries the string itself.

    Raises:
        PlannerParseError: When a string opens with a {"text": ...} object
            and more text follows it, or opens one that does not parse.
    """
    text = _final_answer_object_text(tool_input)
    if text is not None:
        return text
    if exact_isinstance(tool_input, str):
        text = exact_str(tool_input)
        raw_output = text if response_text is None else response_text
        object_text = _string_text_object(text, raw_output)
        if object_text is not None:
            return object_text
        decoded = json_string_literal_text(text)
        return text if decoded is None else decoded
    return json.dumps(tool_input, ensure_ascii=False, default=str)


def _final_answer_object_text(tool_input: object) -> Optional[str]:
    """The text of a {"text": "..."} object (its only key, holding a string), else None."""
    if not exact_isinstance(tool_input, dict) or len(tool_input) != 1:
        return None
    text = dict.get(tool_input, "text")
    if not exact_isinstance(text, str):
        return None
    return exact_str(text)


def final_answer_tool_input(text: str) -> Dict[str, str]:
    """The tool_input that stores a final answer: {"text": text}, read back by final_answer_text."""
    return {"text": text}


# A string whose first key is text: the opening of the taught final-answer object.
_OPENS_TEXT_OBJECT = re.compile(r'\{\s*"text"\s*:')


def _string_text_object(text: str, raw_output: str) -> Optional[str]:
    """The text of a string that is exactly one {"text": "..."} object, else None.

    Raises:
        PlannerParseError: When text opens with a {"text": ...} object and
            more text follows it, or opens one that does not parse.
    """
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        value, retained, _ = read_first_json_value(stripped)
    except PlannerParseError as exc:
        if _OPENS_TEXT_OBJECT.match(stripped):
            raise PlannerParseError(
                'The final answer\'s tool_input opens a {"text": ...} object '
                "that is not complete JSON; send the whole answer as the "
                "text of that one object: tool_input: "
                f"{render_schema_example(FinalAnswerInput)}",
                raw_output=raw_output,
            ) from exc
        return None
    object_text = _final_answer_object_text(value)
    if object_text is None:
        return None
    if retained == stripped:
        return object_text
    raise PlannerParseError(
        'The final answer\'s tool_input is one {"text": ...} object '
        "followed by more text; send the whole answer as the text of "
        "that one object: tool_input: "
        f"{render_schema_example(FinalAnswerInput)}",
        raw_output=raw_output,
    )


# ReActPlanner's one statement that the reply is the JSON object alone, its
# first and last characters named; json_format_instructions opens with it (so
# SimpleReActPlanner's constrained call states it too) and no other rule
# restates it.
JSON_ONLY_RULE = (
    "Your entire response is exactly one JSON object: its first character is "
    "'{' and its last character is '}', with nothing before or after it (no "
    "introduction, no explanation, no markdown fence)."
)


def json_format_instructions() -> List[FormatInstruction]:
    """The one-JSON-object action format: ReActPlanner's rules, and SimpleReActPlanner's on a constrained call."""
    return [
        FormatInstruction(
            f"{JSON_ONLY_RULE}\n"
            "This JSON object MUST have exactly two top-level keys: 'thought' and 'action'.\n\n"
            "1.  'thought': A string explaining your reasoning for the current step.\n"
            "2.  'action': An object containing the tool you will use, with two keys:\n"
            "    -   'tool_name': The string name of the tool to use, exactly as the tool list names it; 'final_answer' ends the task.\n"
            "    -   'tool_input': exactly the input that tool's entry in the tool "
            "list shows (its 'Example call' object with your values).",
            name="response_format",
        ),
        FormatInstruction(
            "- ALWAYS use double quotes for all keys and string values.",
            name="json_rules",
        ),
    ]


# The stop sequence a text planner's own call adds when the model declares
# stop: the label that starts a tool's observation, so a reply ends before a
# model writes an observation of its own.
_ACTION_BOUNDARY_STOP = "\nObservation:"

# The user turn a continuation step sends; see BaseTextPlanner._continuation_prompt.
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


class BaseTextPlanner(AbstractPlanner):
    """The shared shell every fairlib text planner subclasses.

    Owns construction, the builder and registry properties, the mandatory-
    instruction merge, catalog attachment, plan/aplan, the parse preamble,
    and the prompt cache. Subclasses supply the parser, format rules, and
    memory formats.
    """

    # Subclasses that cannot function without a registry set this True; the
    # tool_registry setter then rejects None.
    _registry_required = False

    # Per-turn tool-call ceiling when the planner owns one (MultiAction).
    # None means the planner does not enforce a ceiling; the agent still does.
    _max_actions_per_turn: Optional[int] = None

    # The summary on the final_answer catalog line; its call shape follows it.
    _final_answer_summary = (
        "Use this tool to provide the final answer when the task is complete."
    )

    # The wire format a text-path call asks for, stated on the planner's
    # stream start event; None states none. A constrained call states
    # JSON_ACTION whatever the planner.
    _text_reply_format: Optional[ReplyFormat] = None

    @property
    def max_actions_per_turn(self) -> Optional[int]:
        """Read-only per-turn tool-call ceiling when this planner enforces one."""
        return self._max_actions_per_turn

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: Optional[AbstractToolRegistry] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        *,
        sanitizer_enabled: Optional[bool] = None,
        provider: Optional[str] = None,
        stream: Optional[bool] = None,
        constrained_decoding: Optional[bool] = None,
        tool_input_mode: Optional[str] = None,
    ):
        """Shared construction for the text-planner family.

        stream controls whether aplan consumes the model via astream and
        emits ModelStream events on the bound bus; None falls back to the
        streaming.enabled config setting. It governs only the planner's
        own completions, not SimpleAgent's validator-rewrite call. The
        plan result is identical either way.

        constrained_decoding and tool_input_mode beat the settings
        planner.constrained_decoding and planner.tool_input_mode when given;
        None follows the setting. The two are read on every call, while
        stream and sanitizer_enabled are read here, once.

        Raises:
            ConfigurationError: When constrained_decoding is not None or a
                bool, or tool_input_mode is not None, "lenient" or "strict".
        """
        # Resolve the streaming flag from the centralized config;
        # required=True turns a missing value into a typed ConfigurationError.
        from fairlib.core.config import resolve_setting

        _check_switches(constrained_decoding, tool_input_mode)
        self._constrained_decoding = constrained_decoding
        self._tool_input_mode = tool_input_mode
        self._llm = llm
        # The cache slots exist before tool_registry is assigned because the
        # setter clears them.
        self._prepared_cache: Optional[Dict[Tuple[bool, str], _PreparedCache]] = None
        self._schema_cache: Optional[_SchemaCache] = None
        self.tool_registry = tool_registry
        self._user_prompt_builder = prompt_builder
        self._sanitizer_enabled = sanitizer_enabled_from_settings(sanitizer_enabled)
        self._provider = provider if provider is not None else provider_from_llm(llm)
        self._stream = bool(
            resolve_setting(stream, "streaming", "enabled", required=True)
        )
        self._event_bus: Optional[AbstractEventBus] = None
        # The default builder is empty: fairlib ships no prompt content.
        self._default_builder = PromptBuilder()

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

    # Hooks a subclass supplies.

    @abc.abstractmethod
    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules this planner's parser depends on.

        Must be constant for the planner's lifetime: the prepared prompt is
        cached and this hook's output is not part of the cache key.
        """

    @abc.abstractmethod
    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the LLM text under this planner's contract.

        Returns a ToolCallBatch (one shared Thought and N actions; a
        single-action turn is a batch of one) or a FinalAnswer, and raises
        PlannerParseError on any deviation.
        """

    def _example_turns(self, text: str) -> List[str]:
        """The response turns a worked example demonstrates, in this planner's format.

        The default finds the JSON objects that start a line; an object
        later on a line, such as an observation's payload, is not a turn.
        """
        return json_example_turns(text)

    def validate_examples(self) -> None:
        """Check that every example in the prompt parses through this planner.

        Each example is split into the response turns it demonstrates, and
        every turn goes through the text-path parser under the tool-input
        mode in effect.
        Planning runs this check itself when it prepares the prompt; call
        it directly to check a builder before any model call.

        Raises:
            ConfigurationError: When an example demonstrates no response
                turn in this planner's format, or one of its turns does not
                parse.
        """
        self._check_examples(self.prompt_builder, self._resolved_tool_input_mode())

    def _constrained_instructions(self) -> List[FormatInstruction]:
        """The format rules a constrained call's prompt carries.

        The default is the text path's rules (_mandatory_instructions): a
        planner whose text format is already the action schema's JSON shape
        teaches the same text on both paths. A planner with another text
        format overrides it. Must be constant for the planner's lifetime,
        as _mandatory_instructions.
        """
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

    def _check_examples(self, builder: PromptBuilder, mode: str = "lenient") -> None:
        """Parse every turn of every example in builder, or refuse the builder.

        Each turn is read by the text path under mode, whichever path a
        call then takes: an example is application content, and on a
        constrained call the schema decides the reply's shape.
        """
        # The parse runs on a copy with no bus bound, so checking an example
        # emits none of the recovery events a live response would.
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
                    probe._parse_text(turn, mode)
                except PlannerParseError as exc:
                    raise ConfigurationError(
                        f"{planner_name}: turn {number} of {label} does not "
                        f"parse: {exception_text(exc)}"
                    ) from exc

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        """The catalog entry advertising the final_answer sentinel, or None.

        The entry is rendered from FinalAnswerInput like any tool's, so it
        shows the text field and the Example call {"text": "[text]"}. Every
        planner's prepared prompt must advertise the sentinel somewhere, or
        the model never emits it and the loop runs to max_steps. None is
        legal only for a planner whose mandatory instructions advertise it
        inline.
        """
        return ToolCatalogEntry(
            FINAL_ANSWER_TOOL, self._final_answer_summary, FinalAnswerInput
        )

    def _attach_catalog(self, builder: PromptBuilder) -> None:
        """Attach what this planner can call to the prepared builder."""
        if self.tool_registry is not None:
            # A planner that may issue several calls per turn shows the
            # schedule the executor applies; nothing can batch under a
            # ceiling of one.
            builder.add_tool_registry(
                self.tool_registry,
                show_scheduling=(self.max_actions_per_turn or 1) > 1,
            )
        final_instruction = self._final_answer_instruction()
        if final_instruction is not None:
            builder.tool_instructions.append(final_instruction)

    def _catalog_snapshot(self) -> _CatalogSnapshot:
        """The attachable catalog as (name, entry object) pairs, name-sorted.

        Registering, removing, or replacing a tool under the same name
        changes the snapshot and invalidates the prompt cache. Mutating a
        tool in place is not detected; call invalidate_prompt_cache().
        """
        if self.tool_registry is None:
            return ()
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
    def tool_registry(self) -> Optional[AbstractToolRegistry]:
        """The attached tool registry, if any.

        Assignment invalidates the prepared-prompt cache so a swapped
        registry never serves a stale catalog.
        """
        return self._tool_registry

    @tool_registry.setter
    def tool_registry(self, value: Optional[AbstractToolRegistry]):
        if value is None and self._registry_required:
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
        instructions, checks the examples under the path's tool-input mode,
        and renders every catalog entry's schema to text, so it runs once
        per (builder, catalog, path) rather than on every plan call. The
        prepared builder is only read after preparation, so reuse across
        calls is safe. path None is the path a call would take now.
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
        key = (path.constrained, path.mode)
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
        self._check_examples(source, path.mode)
        local_builder = source.clone()
        instructions = (
            self._constrained_instructions()
            if path.constrained
            else self._mandatory_instructions()
        )
        local_builder.format_instructions = (
            instructions + local_builder.format_instructions
        )
        self._attach_catalog(local_builder)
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

        path None is the path a call would take now.
        """
        resolved_input = self._resolve_user_input(history, user_input)
        return self._prepared_builder(path).build_message_list(history, resolved_input)

    def render_system_prompt(self) -> str:
        """The complete system prompt this planner sends the model.

        Renders the prepared builder with the mandatory format instructions
        of the path a call would take now merged and the tool catalog
        attached: everything the model sees except the conversation appended
        at plan time. Read-only; shares the prepared-prompt cache with plan.
        """
        return self._prepared_builder().build_system_prompt_string()

    def apply_prompt_configuration(self, content: PromptContent) -> None:
        """Apply loadable prompt content and invalidate the prepared-prompt cache.

        The builder takes the prompt fields (PromptContent.apply_to); this
        planner takes each of content's constrained_decoding and
        tool_input_mode that the content records as its keyword. A switch the
        content leaves None is not recorded there, and the planner keeps its
        own (an exported document always records both).

        Raises:
            ConfigurationError: When a switch is not one the planner keyword
                takes.
        """
        _check_switches(content.constrained_decoding, content.tool_input_mode)
        content.apply_to(self.prompt_builder)
        if content.constrained_decoding is not None:
            self._constrained_decoding = content.constrained_decoding
        if content.tool_input_mode is not None:
            self._tool_input_mode = content.tool_input_mode
        self.invalidate_prompt_cache()

    def capture_prompt_configuration(self) -> PromptCapture:
        """Capture the structured prompt surface this planner would send the model.

        system_prompt is rendered with the time line off, so it is stable;
        temporal_context records the switch the prepared builder resolves,
        and temporal_context_time the configured pin, never a clock reading.
        content carries the planner's constrained_decoding and
        tool_input_mode keywords (None follows the settings);
        constrained_decoding and tool_input_mode record the values they
        resolve to.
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
            update={
                "constrained_decoding": self._constrained_decoding,
                "tool_input_mode": self._tool_input_mode,
            }
        )
        return PromptCapture(
            content=content,
            mandatory_instructions=[instruction.text for instruction in instructions],
            tool_instructions=prepared.render_tool_catalog(),
            system_prompt=stable_system_prompt,
            planner_class=type(self).__name__,
            provider=self._provider,
            sanitizer_enabled=self._sanitizer_enabled,
            stream_enabled=self._stream,
            max_actions_per_turn=self.max_actions_per_turn,
            temporal_context=resolve_setting(
                prepared.temporal_context, "prompts", "temporal_context"
            )
            is True,
            temporal_context_time=None if pinned is None else pinned.isoformat(),
            constrained_decoding=self._constrained_decoding_on(),
            tool_input_mode=self._resolved_tool_input_mode(),
        )

    # Plan entry points.

    def plan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> PlanStep:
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
    ) -> PlanStep:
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
                reply_format=self._reply_format(path),
            )
            content: object = streamed.text
            usage = streamed.usage
        else:
            response_message = await self.llm.ainvoke(prepared, **options)
            content = response_message.content
            usage = reply_usage(response_message)
        # Every planner rejects a missing or non-string completion
        # identically, before its parser runs.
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
        if not path.constrained and path.mode == "lenient":
            step = self._read_tool_input_fields(step)
        # The step carries the usage of the call that produced it, so the
        # turn stored in memory (format_turn_for_memory) keeps the record and
        # the agent judges a step the output budget cut off; and the reply
        # text, so a refusal of the step quotes what the model wrote.
        if usage is None:
            return dataclasses.replace(step, raw_text=content)
        return dataclasses.replace(step, usage=usage, raw_text=content)

    # The call path: constrained or text, and the tool-input mode.

    def _resolved_tool_input_mode(self) -> str:
        """The tool-input mode a call reads under: the keyword, else planner.tool_input_mode."""
        explicit = getattr(self, "_tool_input_mode", None)
        if explicit is not None:
            return explicit
        from fairlib.core.config import resolve_setting

        return resolve_setting(None, "planner", "tool_input_mode", required=True)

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
        """The path a call takes now, read from the switches and the model's capability record.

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
        mode = self._resolved_tool_input_mode()
        llm = getattr(self, "_llm", None)
        if llm is None or not self._constrained_decoding_on():
            return _CallPath(False, None, mode)
        if not declares_response_schema(llm):
            return _CallPath(False, None, mode)
        schema = self._action_schema()
        reason = self._schema_refusal(llm, schema)
        if reason is None:
            return _CallPath(True, schema, mode)
        if announce:
            self._announce_decline(llm, reason, step)
        return _CallPath(False, None, mode)

    def _action_schema(self) -> Dict[str, Any]:
        """The action schema over the attached catalog (action_json_schema), cached per catalog.

        A batch planner (max_actions_per_turn set) gets the batch form.

        Raises:
            ConfigurationError: As action_json_schema.
        """
        snapshot = self._catalog_snapshot()
        cached = getattr(self, "_schema_cache", None)
        if cached is not None and self._same_snapshot(cached[0], snapshot):
            return cached[1]
        registry = self.tool_registry
        tools = (
            {}
            if registry is None
            else {
                name: tool.input_schema
                for name, tool in registry.get_all_tools().items()
            }
        )
        schema = action_json_schema(tools, max_actions=self.max_actions_per_turn)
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

    def _reply_format(self, path: _CallPath) -> Optional[ReplyFormat]:
        """The wire format a call on path asks for, stated on its stream start event."""
        if path.constrained:
            return ReplyFormat.JSON_ACTION
        return self._text_reply_format

    # Reading a reply.

    def _parse_reply(self, response_text: str, path: _CallPath) -> PlanStep:
        """Read a reply on the path its call took."""
        if path.constrained:
            return self._parse_json_action(response_text)
        return self._parse_text(response_text, path.mode)

    def _parse_text(self, response_text: str, mode: str) -> PlanStep:
        """Read a text-path reply under mode: _parse_strict or _parse_response (lenient)."""
        if mode == "strict":
            return self._parse_strict(response_text)
        return self._parse_response(response_text)

    def _parse_strict(self, response_text: str) -> PlanStep:
        """Read a text-path reply under the strict tool-input mode.

        The default reads the reply as the action schema's JSON object
        (_parse_json_action); a planner whose text format is another shape
        overrides it.
        """
        return self._parse_json_action(response_text)

    def _reply_shape(self) -> str:
        """The action object's shape, as a refusal states it."""
        if self.max_actions_per_turn is not None:
            return (
                '{"thought": "[your reasoning]", "actions": [{"tool_name": '
                '"[tool name]", "tool_input": [its Example call object]}]}'
            )
        return (
            '{"thought": "[your reasoning]", "action": {"tool_name": '
            '"[tool name]", "tool_input": [its Example call object]}}'
        )

    def _refused_reply(self, reason: str, response_text: str) -> PlannerParseError:
        """The parse error for a reply that is not the action object, stating its shape."""
        return PlannerParseError(
            f"{type(self).__name__}: {reason} The reply is exactly one JSON "
            f"object of this shape, and nothing else: {self._reply_shape()}",
            raw_output=response_text,
        )

    def _parse_json_action(self, response_text: str) -> PlanStep:
        """Read a reply that is exactly the action object action_json_schema describes.

        The reply is read by read_json_strict, so nothing is repaired: a
        fence, a preamble, trailing text, an invalid escape, a raw control
        character, a repeated key, NaN or a number that overflows is
        refused. The object holds exactly thought (a string) and action (or
        actions for a batch planner: one to max_actions_per_turn tool
        actions, or the final_answer action alone); each action holds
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
                f"the reply is not one JSON object: {exception_text(exc)}", text
            ) from exc
        batch = self.max_actions_per_turn is not None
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
        if not batch:
            read = self._json_action(data[key], text)
            # The reads are this planner's own values, so isinstance narrows them.
            if isinstance(read, str):
                return FinalAnswer(text=read)
            return ToolCallBatch(thought=Thought(text=thought), actions=(read,))
        elements = data[key]
        ceiling = self.max_actions_per_turn or 1
        if not exact_isinstance(elements, list) or not 1 <= len(elements) <= ceiling:
            raise self._refused_reply(
                f"'actions' is not an array of 1 to {ceiling} actions.", text
            )
        reads = [self._json_action(element, text) for element in elements]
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

    def _json_action(self, element: object, response_text: str) -> Union[str, Action]:
        """One action object of a strict read: the final answer's text, or the tool call.

        Raises:
            PlannerParseError: When element is not an object of exactly
                tool_name and tool_input, tool_name is not a non-empty
                string, tool_input is missing or null (_missing_tool_input),
                or tool_input is not one JSON object ({"text": "..."} for
                final_answer).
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
        tool_input = element.get("tool_input")
        if tool_input is None:
            raise self._missing_tool_input(name, response_text)
        if name == FINAL_ANSWER_TOOL:
            text = _final_answer_object_text(tool_input)
            if text is None:
                raise PlannerParseError(
                    f"{type(self).__name__}: the final_answer action's tool_input "
                    "is one JSON object holding only the answer's text. "
                    f"{self._input_hint(name)}",
                    raw_output=response_text,
                )
            return text
        if not exact_isinstance(tool_input, dict):
            raise PlannerParseError(
                f"{type(self).__name__}: the tool_input of "
                f"{_quoted_name(name)} is JSON {type_name(tool_input)}; it is "
                f"one JSON object. {self._input_hint(name)}",
                raw_output=response_text,
            )
        return Action(tool_name=name, tool_input=tool_input)

    def _input_hint(self, tool_name: str) -> str:
        """The input fields and Example call of tool_name, as a refusal shows them."""
        if tool_name == FINAL_ANSWER_TOOL:
            schema: Optional[type] = FinalAnswerInput
        else:
            schema = self._tool_schema(tool_name)
        if schema is None:
            return f"{_quoted_name(tool_name)} is not a tool in the catalog."
        return f"The input of {_quoted_name(tool_name)}:\n{render_schema_hint(schema)}"

    def _missing_tool_input(
        self, tool_name: str, response_text: str
    ) -> PlannerParseError:
        """The parse error for an action whose tool_input is missing or null, naming the input it takes."""
        return PlannerParseError(
            f"{type(self).__name__}: the action for {_quoted_name(tool_name)} "
            "has no tool_input; tool_input is the tool's input as one JSON "
            f"object. {self._input_hint(tool_name)}",
            raw_output=response_text,
        )

    def _lenient_tool_input(self, tool_name: str, response_text: str) -> Dict[str, Any]:
        """The lenient reading of a missing or null tool_input: {} for a tool with no input fields.

        Raises:
            PlannerParseError: For any other tool, final_answer included
                (_missing_tool_input).
        """
        schema = (
            None
            if self._is_final_answer_name(tool_name)
            else self._tool_schema(tool_name)
        )
        if schema is not None and not input_schema_keys(schema):
            return {}
        raise self._missing_tool_input(tool_name, response_text)

    # Shared helpers.

    def _read_tool_input_fields(self, step: PlanStep) -> PlanStep:
        """Read each action's field=value tool_input text into a dict of the tool's fields.

        Applies to every action of a batch whose tool_input is a string and
        whose tool is registered (final_answer never is). Text the reader
        declines (free text, a payload schema, an undeclared field name)
        stays as written, and the executor decides on it. Each read emits
        ToolInputRepairedEvent on the bound bus.
        """
        if not isinstance(step, ToolCallBatch) or self.tool_registry is None:
            return step
        tools = self.tool_registry.get_all_tools()
        actions = []
        changed = False
        for action in step.actions:
            tool = tools.get(action.tool_name)
            if (
                tool is None
                or not isinstance(action.tool_input, str)
                or self._is_final_answer_name(action.tool_name)
            ):
                actions.append(action)
                continue
            read = read_field_pairs(action.tool_input, tool.input_schema)
            if read is None:
                actions.append(action)
                continue
            if self._event_bus is not None:
                self._event_bus.emit(
                    ToolInputRepairedEvent(
                        provider=self._provider,
                        tool_name=action.tool_name,
                        original_text=event_text(action.tool_input),
                        repaired_text=event_text(
                            json.dumps(read, sort_keys=True, default=str)
                        ),
                    )
                )
            actions.append(dataclasses.replace(action, tool_input=read))
            changed = True
        if not changed:
            return step
        return dataclasses.replace(step, actions=tuple(actions))

    def _tool_schema(self, tool_name: str) -> Optional[type]:
        """The registered tool's input schema, or None.

        None when no registry is bound or the tool is not registered.
        """
        # The parsers call this; a planner built without __init__ (as some
        # parser tests do) has no registry slot.
        registry = getattr(self, "_tool_registry", None)
        if registry is None:
            return None
        tool = registry.get_all_tools().get(tool_name)
        if tool is None:
            return None
        return tool.input_schema

    def _tool_field_names(self, tool_name: str) -> frozenset[str]:
        """The wire key of each of the registered tool's fields (input_schema_keys).

        Empty when no registry is bound or the tool is not registered.
        """
        schema = self._tool_schema(tool_name)
        if schema is None:
            return frozenset()
        return frozenset(input_schema_keys(schema))

    def _refuse_mixed_tool_input(
        self, escapes: EscapeMix, path: JsonPath, response_text: str
    ) -> None:
        """Refuse a tool call whose tool_input mixes literal backslashes with decoded escapes.

        The lenient JSON read keeps \\d literal but decodes \\b in "\\d+\\b",
        so the tool would receive a value the model did not write. path is
        where the tool_input sits in the decoded response; a final answer is
        never checked and keeps the lenient read.
        """
        if escapes.mixed_within(path):
            raise PlannerParseError(
                f"{type(self).__name__}: the tool_input is refused. "
                f"{MIXED_ESCAPES_MESSAGE}",
                raw_output=response_text,
            )

    def _is_final_answer_name(self, tool_name: str) -> bool:
        """Sentinel match: case-insensitive and whitespace-tolerant.

        A model emitting 'Final_Answer' finishes cleanly instead of
        dispatching a tool that does not exist.
        """
        return tool_name.strip().lower() == FINAL_ANSWER_TOOL

    @staticmethod
    def _dump_turn(payload: dict, usage: Optional[Usage] = None) -> Message:
        """Serialize a turn payload in the shared stored-turn JSON shape, on one line.

        usage is the record of the model call that produced the step; the
        stored turn carries it so the session trace does.
        """
        return Message(role="assistant", content=json.dumps(payload), usage=usage)


def _quoted_name(name: str) -> str:
    """A tool name a reply wrote, quoted and bounded for a refusal."""
    return repr(bounded(name, MAX_QUOTED_KEY_CHARS))


def _quoted_keys(data: Mapping[str, Any]) -> str:
    """The keys of an object a reply wrote, quoted and bounded for a refusal."""
    keys = [_quoted_name(exact_str(key)) for key in list(data)[:8]]
    more = len(data) - len(keys)
    listed = ", ".join(keys) if keys else "none"
    return listed + (f" and {more} more" if more > 0 else "")
