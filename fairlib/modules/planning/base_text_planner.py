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

Stored turns are serialized with json.dumps(indent=4) so history renders in
the shape the parser expects and keeps reinforcing the response format.
"""

import abc
import asyncio
import copy
import dataclasses
import json
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.events import StreamSource, ToolInputRepairedEvent
from fairlib.core.generation_options import (
    checked_generation_options,
    current_generation_options,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.json_utils import (
    MIXED_ESCAPES_MESSAGE,
    EscapeMix,
    JsonPath,
    json_string_literal_text,
)
from fairlib.core.limits import exact_isinstance, exact_str, exception_text
from fairlib.core.log import get_logger
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    FinalAnswer,
    Message,
    ToolCallBatch,
    Usage,
)
from fairlib.core.model_invocation import reply_usage
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.core.prompts.items import entry_name
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.prompts.schema_render import render_text_input_hint
from fairlib.core.streaming import consume_model_stream
from fairlib.core.tool_input_schema import input_schema_keys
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

# The call shape of the final_answer sentinel. The catalog entry and every
# planner's format instruction state it from these two definitions, so the
# model reads one shape wherever it looks and never a JSON object to fill.
FINAL_ANSWER_SHAPE = "the complete answer for the user as plain text, not a JSON object"
FINAL_ANSWER_INPUT_RULE = (
    f"For '{FINAL_ANSWER_TOOL}', tool_input is {FINAL_ANSWER_SHAPE}."
)


def final_answer_text(tool_input: object) -> str:
    """The final answer's text from the tool_input a parser read for final_answer.

    A string is the answer as written, except a string that is exactly one
    complete JSON string literal (surrounding whitespace aside): that is the
    JSON rendering of text, and the answer is its decoded text value
    (json_string_literal_text states the rule). Any other value came from a
    JSON parse (an object, a list, a number) and is kept as the JSON text it
    was, never as a Python repr.
    """
    if exact_isinstance(tool_input, str):
        text = exact_str(tool_input)
        decoded = json_string_literal_text(text)
        return text if decoded is None else decoded
    return json.dumps(tool_input, ensure_ascii=False, default=str)


def final_answer_tool_input(text: str) -> str:
    """The tool_input that stores a final answer so final_answer_text reads it back.

    Text that is itself one JSON string literal is stored as its JSON
    rendering, since final_answer_text decodes one literal layer; any other
    text is stored as written.
    """
    if json_string_literal_text(text) is not None:
        return json.dumps(text, ensure_ascii=False)
    return text


class _FinalAnswerEntry(ToolInstruction):
    """The final_answer catalog entry: the summary line, then its plain-text call shape.

    Every other catalog entry shows its input fields and a JSON example
    call; this one states that its tool_input is plain text, in the same
    hint grammar, so the model does not answer with an object.
    """

    def render(self) -> str:
        return (
            f"- {self.name}: {self.description}\n"
            f"{render_text_input_hint(FINAL_ANSWER_SHAPE)}"
        )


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
    ):
        """Shared construction for the text-planner family.

        stream controls whether aplan consumes the model via astream and
        emits ModelStream events on the bound bus; None falls back to the
        streaming.enabled config setting. It governs only the planner's
        own completions, not SimpleAgent's validator-rewrite call. The
        plan result is identical either way.
        """
        # Resolve the streaming flag from the centralized config;
        # required=True turns a missing value into a typed ConfigurationError.
        from fairlib.core.config import resolve_setting

        self._llm = llm
        # The cache slot exists before tool_registry is assigned because the
        # setter clears it.
        self._prepared_cache: Optional[_PreparedCache] = None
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
        every turn goes through the parser a live response goes through.
        Planning runs this check itself when it prepares the prompt; call
        it directly to check a builder before any model call.

        Raises:
            ConfigurationError: When an example demonstrates no response
                turn in this planner's format, or one of its turns does not
                parse.
        """
        self._check_examples(self.prompt_builder)

    def _mandatory_names(self) -> frozenset:
        """The names of the mandatory format instructions, reserved to the planner."""
        return frozenset(
            instruction.name
            for instruction in self._mandatory_instructions()
            if instruction.name is not None
        )

    def _check_examples(self, builder: PromptBuilder) -> None:
        """Parse every turn of every example in builder, or refuse the builder."""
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
                    probe._parse_response(turn)
                except PlannerParseError as exc:
                    raise ConfigurationError(
                        f"{planner_name}: turn {number} of {label} does not "
                        f"parse: {exception_text(exc)}"
                    ) from exc

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        """The catalog line advertising the final_answer sentinel, or None.

        Every planner's prepared prompt must advertise the sentinel
        somewhere, or the model never emits it and the loop runs to
        max_steps. None is legal only for a planner whose mandatory
        instructions advertise it inline.
        """
        return _FinalAnswerEntry(FINAL_ANSWER_TOOL, self._final_answer_summary)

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

    def invalidate_prompt_cache(self) -> None:
        """Force the next plan call to rebuild the prepared prompt.

        Needed after an in-place edit to the prompt builder or to a tool,
        which the cache cannot see. A ToolCatalogEntry renders its text at
        construction, so editing one in place needs a replacement entry,
        not invalidation.
        """
        self._prepared_cache = None

    def _cache_is_fresh(
        self, source: PromptBuilder, snapshot: _CatalogSnapshot
    ) -> bool:
        """Whether the cached prepared builder still matches its inputs.

        Names compare by value; the builder and every catalog entry compare
        by identity, never __eq__.
        """
        if self._prepared_cache is None:
            return False
        cached_source, cached_snapshot, _ = self._prepared_cache
        if cached_source is not source or len(cached_snapshot) != len(snapshot):
            return False
        return all(
            cached_name == name and cached_entry is entry
            for (cached_name, cached_entry), (name, entry) in zip(
                cached_snapshot, snapshot
            )
        )

    def _prepared_builder(self) -> PromptBuilder:
        """The merged, catalog-attached builder, prepared once and cached.

        Preparation clones the source builder, merges the mandatory
        instructions, and renders every catalog entry's schema to text, so
        it runs once per (builder, catalog) pair rather than on every plan
        call. The prepared builder is only read after preparation, so reuse
        across calls is safe.
        """
        source = self.prompt_builder
        if source.tool_instructions:
            raise ConfigurationError(
                "Hand-written tool_instructions on the prompt builder are not "
                "supported; tool descriptions are generated from the registry."
            )
        snapshot = self._catalog_snapshot()
        # Bind once and read from the local so a concurrent invalidation
        # between the freshness check and the subscript cannot hit a None
        # cache.
        cached = self._prepared_cache
        if cached is not None and self._cache_is_fresh(source, snapshot):
            return cached[2]

        source.check_names(reserved=self._mandatory_names())
        self._check_examples(source)
        local_builder = source.clone()
        local_builder.format_instructions = (
            self._mandatory_instructions() + local_builder.format_instructions
        )
        self._attach_catalog(local_builder)
        self._prepared_cache = (source, snapshot, local_builder)
        return local_builder

    def _prepare_and_build_messages(
        self, history: List[Message], user_input: Optional[str]
    ) -> List[Message]:
        """Build the LLM message list, always including the mandatory rules."""
        resolved_input = self._resolve_user_input(history, user_input)
        return self._prepared_builder().build_message_list(history, resolved_input)

    def render_system_prompt(self) -> str:
        """The complete system prompt this planner sends the model.

        Renders the prepared builder with the mandatory format instructions
        merged and the tool catalog attached: everything the model sees
        except the conversation appended at plan time. Read-only; shares
        the prepared-prompt cache with plan.
        """
        return self._prepared_builder().build_system_prompt_string()

    def apply_prompt_configuration(self, content: PromptContent) -> None:
        """Apply loadable prompt content and invalidate the prepared-prompt cache."""
        content.apply_to(self.prompt_builder)
        self.invalidate_prompt_cache()

    def capture_prompt_configuration(self) -> PromptCapture:
        """Capture the structured prompt surface this planner would send the model.

        system_prompt is rendered with the time line off, so it is stable;
        temporal_context records the switch the prepared builder resolves,
        and temporal_context_time the configured pin, never a clock reading.
        """
        from fairlib.core.config import resolve_setting

        prepared = self._prepared_builder()
        stable_system_prompt = prepared.build_system_prompt_string(
            temporal_context=False
        )
        pinned = resolve_setting(None, "prompts", "temporal_context_time")
        return PromptCapture(
            content=PromptContent.from_builder(self.prompt_builder),
            mandatory_instructions=[
                instruction.text for instruction in self._mandatory_instructions()
            ],
            tool_instructions=prepared.render_tool_catalog(),
            system_prompt=stable_system_prompt,
            planner_class=type(self).__name__,
            provider=self._provider,
            sanitizer_enabled=self._sanitizer_enabled,
            stream_enabled=self._stream,
            max_actions_per_turn=self.max_actions_per_turn,
            temporal_context=bool(
                resolve_setting(
                    prepared.temporal_context, "prompts", "temporal_context"
                )
            ),
            temporal_context_time=None if pinned is None else pinned.isoformat(),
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
        forwarded to the model as keyword arguments. A parse failure
        carries the usage of the call that produced the text, so a caller
        can tell a truncated turn from a malformed one. A step the parser
        reads is returned carrying that usage, so the agent can judge a
        tool call whose model call reports done_reason LENGTH.
        """
        prepared = self._prepare_and_build_messages(messages, user_input)
        options: Dict[str, Any] = self._with_boundary_stop(
            checked_generation_options(kwargs.get("generation_options"))
        )
        usage: Optional[Usage]
        if self._stream:
            # Deltas are emitted as ModelStream events on the bound bus; the
            # accumulated text takes the same parse path below.
            streamed = await consume_model_stream(
                self.llm,
                prepared,
                events=self._event_bus,
                source=StreamSource.PLANNER,
                step=kwargs.get("step"),
                generation_options=options,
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
            step = self._parse_response(content)
        except PlannerParseError as exc:
            if exc.usage is None:
                exc.usage = usage
            raise
        step = self._read_tool_input_fields(step)
        if usage is None:
            return step
        # The step carries the usage of the call that produced it, so the
        # turn stored in memory (format_turn_for_memory) keeps the record and
        # the agent refuses a tool call the output budget cut off.
        return dataclasses.replace(step, usage=usage)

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
        """Serialize a turn payload in the shared stored-turn JSON shape.

        usage is the record of the model call that produced the step; the
        stored turn carries it so the session trace does.
        """
        return Message(
            role="assistant", content=json.dumps(payload, indent=4), usage=usage
        )
