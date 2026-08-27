# fairlib.modules.planning/base_text_planner.py
"""Shared shell for the text planners.

Every text planner in fairlib (ReActPlanner, SimpleReActPlanner,
MultiActionReActPlanner) drives the same loop: keep a default
prompt builder, merge the mandatory format instructions its parser depends on,
attach a catalog of callable things, build the message list, invoke the LLM,
and parse the response or raise the typed error the agent retry path routes
on. This class owns that shell once; the planners supply only what genuinely
differs, through the hooks below.

"Text" names the transport, and it is the axis that scopes this base: these
planners obtain structure by PARSING TEXT COMPLETIONS under a mandatory
format contract. A future native tool-calling planner (the provider returns
structured calls; see the keyed tool_result work) will still be ReAct-shaped
and produce the same PlanStep union, but it has no format contract to merge
and no text to parse - it will not subclass this base.

The hooks are the template-method seam for PLANNER AUTHORS: a subclass
overrides them, and only the base calls them. Application code consuming a
planner never touches an underscore hook - its surface is the constructor,
prompt_builder, tool_registry, invalidate_prompt_cache, and plan/aplan.

fairlib ships NO prompt content. A planner contributes exactly two things to
the prompt: its mandatory format instructions (the parser contract, in code,
un-overridable) and the live tool or worker catalog (rendered from the
registry). Everything else - role, workflow guidance, worked examples,
worker descriptions - is application content, supplied through the
prompt_builder constructor parameter or property. Capable models operate on
the mandatory contract alone; small local models typically need the
application to provide a role and one or two worked examples of the desired
behavior (prompt content couples to MODELS, not to fairlib versions, which
is why the framework does not author it).

Hooks a subclass provides:
    _mandatory_instructions    the format rules the parser depends on. An
                               instance method so a planner may parameterize
                               them (the multi-action planner states its
                               per-turn ceiling here).
    _parse_response            text -> FinalAnswer | ToolCallBatch (a
                               single-action turn is a batch of one),
                               raising PlannerParseError on any deviation.
    _attach_catalog            optional: what the planner can call. The
                               default implementation renders the tool
                               registry plus the final_answer instruction.
    _resolve_user_input      optional: transform the incoming user input
                               before the build (SimpleReActPlanner
                               synthesizes a continuation prompt when the
                               input is None mid-session - the loop's
                               continuation signal).

Prompt cache: the merged, catalog-attached builder is prepared once and
reused across plan calls, keyed on the active builder object and the catalog
snapshot, so a 60-step run does not deep-copy the builder and re-render
every tool's Pydantic schema per step. The cache invalidates when
prompt_builder or tool_registry is re-assigned or when the catalog
snapshot changes: a tool or worker added, removed, or replaced under the
same name (the snapshot holds the entry objects and compares by identity).
Mutating a builder returned by prompt_builder - default or user-supplied -
or a tool or worker object IN PLACE after wiring is not detected; re-assign
prompt_builder / the registry, or
call invalidate_prompt_cache(), to pick the change up (exception: a
ToolCatalogEntry renders its construction-time text - replace the entry,
invalidation cannot refresh it)
(the agent factory's load_prompts_into_agent does the latter). The date-context
section stays fresh: PromptBuilder renders it at build_message_list time,
which the base calls per plan.

Stored-turn indent policy (documented once, here): the JSON turn serializers
use json.dumps(indent=4) deliberately - stored turns render in the shape the
parser expects, so history keeps reinforcing the response format (and stays
consistent with the pretty-printed examples applications typically supply).
The whitespace token cost is the accepted price.
"""

import abc
import asyncio
import json
import logging
from typing import List, Optional, Tuple, Union

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.events import StreamSource
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    FinalAnswer,
    Message,
    ToolCallBatch,
)
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.core.prompts.models import PromptCapture, PromptContent
from fairlib.core.streaming import consume_model_stream
from fairlib.modules.planning.parse_helpers import (
    provider_from_llm,
    sanitizer_enabled_from_settings,
)

logger = logging.getLogger(__name__)

PlanStep = Union[FinalAnswer, ToolCallBatch]

# Catalog snapshot: (entry name, entry object) pairs sorted by name. The
# cache entry holds these references STRONGLY and compares them by identity:
# an id()-based fingerprint gave false cache hits when a replaced tool was
# garbage-collected and its address reused by the same-named replacement
# (exactly what an MCP re-discovery produces - it clears the registry before
# re-registering).
_CatalogSnapshot = Tuple[Tuple[str, object], ...]
# Prompt-cache entry: (source builder, catalog snapshot, prepared builder).
_PreparedCache = Tuple[PromptBuilder, _CatalogSnapshot, PromptBuilder]


class BaseTextPlanner(AbstractPlanner):
    """The shared class shell every fairlib text planner subclasses.

    Concrete planners keep their own parsers, prompts, and memory formats;
    this base owns construction, the builder property, the mandatory-
    instruction merge, catalog attachment, the plan/aplan shim, the parse
    preamble, and the prompt cache.
    """

    # Subclasses that cannot function without a registry set this True; the
    # tool_registry setter then rejects None at construction and on any
    # later re-assignment.
    _registry_required = False

    # Per-turn tool-call ceiling when the planner owns one (MultiAction).
    # None means the planner does not enforce a ceiling; the agent still does.
    _max_actions_per_turn: Optional[int] = None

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

        stream: whether aplan consumes the model via astream and emits
        ModelStream events on the bound bus. None (the default) falls
        back to the streaming.enabled config setting. This flag governs
        only the planner's own turn completions; SimpleAgent's separate
        stream flag governs the validator-rewrite call, so enabling one
        does not enable the other (the shared config default enables
        both). The plan result is identical either way.
        """
        # Fall back to the centralized config so the streaming policy lives
        # in the Pydantic schema, not in ad-hoc call sites. The flag is
        # bool()'d, so required=True turns a missing value into a typed
        # ConfigurationError rather than letting None mean False silently.
        from fairlib.core.config import resolve_setting

        self.llm = llm
        # Cache slot first: the tool_registry assignment below routes
        # through the invalidating setter.
        self._prepared_cache: Optional[_PreparedCache] = None
        self.tool_registry = tool_registry
        self._user_prompt_builder = prompt_builder
        self._sanitizer_enabled = sanitizer_enabled_from_settings(sanitizer_enabled)
        self._provider = provider if provider is not None else provider_from_llm(llm)
        self._stream = bool(
            resolve_setting(stream, "streaming", "enabled", required=True)
        )
        self._event_bus: Optional[AbstractEventBus] = None
        # fairlib ships no prompt content: the default builder is EMPTY, and
        # the prepared prompt is mandatory rules + catalog until the
        # application supplies content through prompt_builder.
        self._default_builder = PromptBuilder()

    def bind_event_bus(self, bus: AbstractEventBus) -> None:
        """Emit DegenerateOutputTrimmedEvent on the bus when trim recovery succeeds."""
        self._event_bus = bus

    # Hooks a subclass supplies.

    @abc.abstractmethod
    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules this planner's parser depends on.

        Must be constant for the planner's lifetime: the prepared prompt is
        cached and this hook's output is not part of the cache key. A
        planner that parameterizes the rules freezes the parameter at
        construction (the multi-action per-turn ceiling does).
        """

    @abc.abstractmethod
    def _parse_response(self, response_text: str) -> Union[FinalAnswer, ToolCallBatch]:
        """Parse the LLM text under this planner's contract.

        ToolCallBatch holds one shared Thought for the turn's whole ordered
        action set (the model reasons once, ReAct-style, then issues N
        independent calls; a single-action turn is a batch of one).
        FinalAnswer ends the loop. Annotated with the expanded union (not
        the PlanStep alias) so overrides may declare covariantly narrowed
        returns and conformance tooling can compare the member sets.
        """

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        """The catalog line advertising the final_answer sentinel, or None.

        INVARIANT: every planner's prepared prompt must advertise the
        final_answer sentinel SOMEWHERE - without it the model never emits
        the sentinel and the agent loop runs to max_steps. None here is
        legal only for a planner whose mandatory instructions advertise it
        inline instead. The invariant is pinned for every shipped planner
        by tests/modules/planning/test_final_answer_advertised.py.
        """
        return ToolInstruction(
            FINAL_ANSWER_TOOL,
            "Use this tool to provide the final answer when the task is complete.",
        )

    def _attach_catalog(self, builder: PromptBuilder) -> None:
        """Attach what this planner can call to the prepared builder."""
        if self.tool_registry is not None:
            builder.add_tool_registry(self.tool_registry)
        final_instruction = self._final_answer_instruction()
        if final_instruction is not None:
            builder.tool_instructions.append(final_instruction)

    def _catalog_snapshot(self) -> _CatalogSnapshot:
        """The attachable catalog as (name, entry object) pairs, name-sorted.

        For registry-backed planners the entries are the tool instances, so
        registering, removing, or REPLACING a tool - same name, new object,
        as a composite-registry shadow or an MCP refresh produces -
        invalidates the prompt cache (the cache compares entries by
        identity and keeps them alive, so a recycled id can never alias).
        Mutating a tool's attributes in place on the same object is not
        detected - call invalidate_prompt_cache() to force a rebuild.
        """
        if self.tool_registry is None:
            return ()
        return tuple(
            sorted(
                self.tool_registry.get_all_tools().items(),
                key=lambda pair: pair[0],
            )
        )

    def _resolve_user_input(
        self, history: List[Message], user_input: Optional[str]
    ) -> Optional[str]:
        """Resolve the input the prompt is built with. Default: as-is.

        The hook for planners whose prompt needs a synthesized input in some
        turn shapes. Concretely: mid-session, SimpleAgent drives follow-up
        steps with user_input None - the unambiguous continuation signal
        (the real driver is the observation already in history);
        SimpleReActPlanner overrides this to substitute a continuation
        prompt ("review the original request, finish or take the next
        step") because small models stall on a turn with no user message.
        Planners for strong models leave it as-is.
        """
        return user_input

    # Builder machinery and the prompt cache.

    @property
    def prompt_builder(self) -> PromptBuilder:
        """The planner's prompt content: the source builder, for customization.

        The read side of the customization surface. An implementor reads it
        to inspect the current content, passes it to save_builder to export
        a prompt file as an editing scaffold, or mutates it for programmatic
        tweaks such as appending an Example at runtime.

        Mandatory format instructions are still merged at build time so the
        parser keeps working whatever the builder carries. After mutating a
        builder in place, re-assign this property or call
        invalidate_prompt_cache() - the prepared-prompt cache cannot see
        in-place edits.
        """
        if self._user_prompt_builder is not None:
            return self._user_prompt_builder
        return self._default_builder

    @prompt_builder.setter
    def prompt_builder(self, value: PromptBuilder):
        """Swap the planner's prompt content at runtime.

        The supported surface for every load-new-prompts flow: assigning a
        builder loaded from a prompt file (core.prompts.load_builder), an
        optimized configuration coming back from fair_prompt_optimizer
        (the agent factory's load_prompts_into_agent drives this), an A/B prompt
        variant mid-experiment, or a per-model overlay. Assignment
        invalidates the prepared-prompt cache, so the next plan call
        rebuilds from the new content - no reconstruction, same parser
        (mandatory rules are merged on every build).
        demos/demo_agent_config_export_load.py shows the full save / edit /
        hot-swap loop.
        """
        self._user_prompt_builder = value
        self._prepared_cache = None

    @property
    def tool_registry(self) -> Optional[AbstractToolRegistry]:
        """The attached tool registry, if any.

        Assignment invalidates the prepared-prompt cache, mirroring the
        prompt_builder setter, so swapping registries never serves a stale
        catalog.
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

        The supported hook for pushing IN-PLACE edits through to the model:
        a mutated prompt_builder (the agent factory's load_prompts_into_agent
        calls this after hot-reloading prompts, and per-turn dynamic
        PromptItem updates need it too), or a tool or worker whose
        attributes changed on the same object. One carve-out: a
        ToolCatalogEntry pre-renders its text at construction, so editing
        one in place shows the old text even after invalidation - replace
        the entry with a new one instead. Why the cache exists at all, and
        why reuse is safe, is documented on _prepared_builder.
        """
        self._prepared_cache = None

    def _cache_is_fresh(
        self, source: PromptBuilder, snapshot: _CatalogSnapshot
    ) -> bool:
        """Whether the cached prepared builder still matches its inputs.

        Names compare by value; the builder and every catalog entry compare
        by IDENTITY (never __eq__, which value-typed tools may override).
        The cache holds strong references to everything it compares, so a
        freed object's recycled address can never produce a false hit.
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

        Why the cache exists: preparation clones the source builder, merges
        the mandatory instructions, and renders every catalog entry's
        Pydantic schema to text. Uncached, that whole pipeline reruns on
        EVERY plan call - per step, per agent - though its inputs almost
        never change within a run; a 60-step session pays it 60 times for
        one distinct prompt. Cached, it runs once per (builder, catalog)
        pair, and _prepared_cache holds that pair as the key plus the
        prepared result (see _cache_is_fresh for the identity rules).

        The prepared builder is only ever READ after preparation (its
        build_message_list renders from it without mutating), so reuse
        across plan calls is safe; anything that changes what it should
        contain (builder re-assignment, a catalog snapshot change, an
        explicit invalidate_prompt_cache call) makes a fresh one.
        """
        source = self.prompt_builder
        if source.tool_instructions:
            raise ConfigurationError(
                "Hand-written tool_instructions on the prompt builder are not "
                "supported; tool descriptions are generated from the registry."
            )
        snapshot = self._catalog_snapshot()
        # Bind once and read from the local: a concurrent invalidation from
        # another thread between the freshness check and the subscript would
        # otherwise hit a None cache. Same-loop concurrent aplan calls are
        # safe either way (no await between check and read).
        cached = self._prepared_cache
        if cached is not None and self._cache_is_fresh(source, snapshot):
            return cached[2]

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
        """The complete system prompt this planner sends the model, rendered.

        The transparency view of the content-vs-contract split: the builder
        holds only the application's content, so reading it does not show
        the whole prompt - this does. It renders the prepared builder with
        the mandatory format instructions merged and the tool or worker
        catalog attached: everything the model sees except the conversation
        (history and user input) appended at plan time. Read-only; uses the
        same prepared-prompt cache as plan. The byte-pinned reference
        renders live under tests/modules/planning/snapshots/.
        """
        return self._prepared_builder().build_system_prompt_string()

    def apply_prompt_configuration(self, content: PromptContent) -> None:
        """Apply loadable prompt content and invalidate the prepared-prompt cache."""
        content.apply_to(self.prompt_builder)
        self.invalidate_prompt_cache()

    def capture_prompt_configuration(self) -> PromptCapture:
        """Capture the structured prompt surface this planner would send the model."""
        prepared = self._prepared_builder()
        date_line = prepared.get_date_context_line()
        system_without_date = prepared.build_system_prompt_string(
            include_date_context=False
        )
        return PromptCapture(
            content=PromptContent.from_builder(self.prompt_builder),
            mandatory_instructions=[
                instruction.text for instruction in self._mandatory_instructions()
            ],
            tool_instructions=prepared.render_tool_catalog(),
            system_prompt=system_without_date,
            date_context=date_line,
            planner_class=type(self).__name__,
            provider=self._provider,
            sanitizer_enabled=self._sanitizer_enabled,
            stream_enabled=self._stream,
            max_actions_per_turn=self.max_actions_per_turn,
        )

    # Plan entry points.

    def plan(
        self, messages: List[Message], user_input: Optional[str] = None, **kwargs
    ) -> PlanStep:
        """Synchronous wrapper around aplan.

        The parameter is named messages to match the AbstractPlanner
        contract (it is the full conversation history the planner reads).
        Callable only from synchronous code: inside a running event loop
        the sync wrapper cannot block, so it raises a typed
        ConfigurationError directing the caller to aplan.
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

        messages is the full conversation history (named to match the
        AbstractPlanner contract). kwargs is accepted for interface
        conformance; the text-planner family reads one optional entry,
        step (the agent loop step), which is stamped onto stream events
        when streaming is enabled and otherwise ignored.
        """
        prepared = self._prepare_and_build_messages(messages, user_input)
        if self._stream:
            # Streaming consumption of the same call: deltas are emitted
            # as ModelStream events on the bound bus and the accumulated
            # text takes the identical guard + parse path below.
            content: object = await consume_model_stream(
                self.llm,
                prepared,
                events=self._event_bus,
                source=StreamSource.PLANNER,
                step=kwargs.get("step"),
            )
        else:
            response_message = await self.llm.ainvoke(prepared)
            content = response_message.content
        # Parse preamble, owned here so every planner rejects a missing or
        # non-string completion identically, before its parser runs.
        if not isinstance(content, str):
            raise PlannerParseError(
                f"{type(self).__name__}: the model returned no usable text "
                "content to parse.",
                raw_output=repr(content),
            )
        return self._parse_response(content)

    # Shared helpers.

    def _is_final_answer_name(self, tool_name: str) -> bool:
        """THE sentinel-match policy: case-insensitive, whitespace-tolerant.

        One documented behavior for every planner: a model emitting
        'Final_Answer' finishes cleanly instead of dispatching a tool that
        does not exist.
        """
        return tool_name.strip().lower() == FINAL_ANSWER_TOOL

    @staticmethod
    def _dump_turn(payload: dict) -> Message:
        """Serialize a turn payload in the shared stored-turn JSON shape.

        indent=4 is deliberate; see the module docstring for the policy.
        """
        return Message(role="assistant", content=json.dumps(payload, indent=4))
