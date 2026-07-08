# fairlib.modules.planning/base_react_planner.py
"""Shared shell for the text planners.

Every text planner in fairlib (ReActPlanner, SimpleReActPlanner,
MultiActionReActPlanner, ManagerPlanner) drives the same loop: keep a default
prompt builder, merge the mandatory format instructions its parser depends on,
attach a catalog of callable things, build the message list, invoke the LLM,
and parse the response or raise the typed error the agent retry path routes
on. This class owns that shell once; the planners supply only what genuinely
differs, through the hooks below.

The hooks are the template-method seam for PLANNER AUTHORS: a subclass
overrides them, and only the base calls them. Application code consuming a
planner never touches an underscore hook - its surface is the constructor,
prompt_builder, tool_registry, invalidate_prompt_cache, and plan/aplan.
Default prompt CONTENT is data, not code: each planner's
_build_default_builder loads its file from prompts/ via load_shipped_builder
(see prompts/README.md); only parser-coupled mandatory rules live in code.

Hooks a subclass provides:
    _build_default_builder     the planner's default PromptBuilder content
                               (WITHOUT the mandatory instructions - the base
                               merges those on every build).
    _mandatory_instructions    the format rules the parser depends on. An
                               instance method so a planner may parameterize
                               them (the multi-action planner states its
                               per-turn ceiling here).
    _parse_response            text -> FinalAnswer | (Thought, Action) |
                               ToolCallBatch, raising PlannerParseError on
                               any deviation.
    _attach_catalog            optional: what the planner can call. The
                               default implementation renders the tool
                               registry plus the final_answer instruction;
                               ManagerPlanner overrides it to render its
                               worker catalog.
    _effective_user_input      optional: transform the incoming user input
                               before the build (SimpleReActPlanner
                               synthesizes a continuation prompt for an
                               empty input mid-session).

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
use json.dumps(indent=4) deliberately - stored turns mirror the
pretty-printed few-shot examples so history keeps reinforcing the output
format the parser expects. The whitespace token cost is the accepted price;
changing it means changing the examples in the default builders with it.
"""

import abc
import asyncio
import json
import logging
from importlib import resources
from pathlib import PurePosixPath, PureWindowsPath
from typing import List, Optional, Tuple, Union

from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.interfaces.tools import AbstractToolRegistry
from fairlib.core.message import (
    FINAL_ANSWER_TOOL,
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.core.prompts import FormatInstruction, PromptBuilder, ToolInstruction
from fairlib.core.prompts.store import parse_prompts_text

logger = logging.getLogger(__name__)


def load_shipped_builder(filename: str, package: str = __package__) -> PromptBuilder:
    """Build a PromptBuilder from a prompt file shipped inside a package.

    The default prompt content for every fairlib text planner lives as data
    under fairlib/modules/planning/prompts/, one JSON file per planner in the
    prompt-store format (fairlib.core.prompts.store), not as string literals
    in Python. Each planner's _build_default_builder loads its file through
    this function. A downstream planner subclass reuses the same pattern for
    its own package by passing package=__package__ and shipping a prompts/
    directory of its own. To customize a planner's prompts, construct a
    PromptBuilder and pass it at construction - see prompts/README.md.

    Raises:
        ConfigurationError: when filename is not a bare filename (path
            separators and traversal segments are rejected - joinpath would
            happily resolve them outside the package), or when the file is
            not valid JSON or its shape does not match the store format
            (same contract as load_builder; a corrupted install reports as
            a typed failure naming the file).
        FileNotFoundError: when the package ships no such file.
    """
    if (
        not filename
        or filename in (".", "..")
        or PurePosixPath(filename).name != filename
        or PureWindowsPath(filename).name != filename
    ):
        raise ConfigurationError(
            f"Shipped prompt filename {filename!r} must be a bare filename "
            "inside the package's prompts/ directory; path separators and "
            "traversal segments are not allowed."
        )
    text = (
        resources.files(package).joinpath("prompts").joinpath(filename)
        .read_text(encoding="utf-8")
    )
    return parse_prompts_text(text, f"shipped prompt file {filename!r}")

PlanStep = Union[FinalAnswer, Tuple[Thought, Action], ToolCallBatch]

# Catalog snapshot: (entry name, entry object) pairs sorted by name. The
# cache entry holds these references STRONGLY and compares them by identity:
# an id()-based fingerprint gave false cache hits when a replaced tool was
# garbage-collected and its address reused by the same-named replacement
# (exactly what an MCP re-discovery produces - it clears the registry before
# re-registering).
_CatalogSnapshot = Tuple[Tuple[str, object], ...]
# Prompt-cache entry: (source builder, catalog snapshot, prepared builder).
_PreparedCache = Tuple[PromptBuilder, _CatalogSnapshot, PromptBuilder]


class BaseReActPlanner(AbstractPlanner):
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

    def __init__(
        self,
        llm: AbstractChatModel,
        tool_registry: Optional[AbstractToolRegistry] = None,
        prompt_builder: Optional[PromptBuilder] = None,
    ):
        self.llm = llm
        # Cache slot first: the tool_registry assignment below routes
        # through the invalidating setter.
        self._prepared_cache: Optional[_PreparedCache] = None
        self.tool_registry = tool_registry
        self._user_prompt_builder = prompt_builder
        self._default_builder = self._build_default_builder()

    # Hooks a subclass supplies.

    @abc.abstractmethod
    def _build_default_builder(self) -> PromptBuilder:
        """The planner's default prompt content, WITHOUT mandatory rules."""

    @abc.abstractmethod
    def _mandatory_instructions(self) -> List[FormatInstruction]:
        """The format rules this planner's parser depends on.

        Must be constant for the planner's lifetime: the prepared prompt is
        cached and this hook's output is not part of the cache key. A
        planner that parameterizes the rules freezes the parameter at
        construction (the multi-action per-turn ceiling does).
        """

    @abc.abstractmethod
    def _parse_response(
        self, response_text: str
    ) -> Union[FinalAnswer, Tuple[Thought, Action], ToolCallBatch]:
        """Parse the LLM text under this planner's contract.

        Every arm of the union carries the turn's reasoning: the tuple pairs
        a Thought with its Action, and ToolCallBatch holds one shared
        Thought for its whole ordered action set (the model reasons once,
        ReAct-style, then issues N independent calls). FinalAnswer ends the
        loop. Annotated with the expanded union (not the PlanStep alias) so
        overrides may declare covariantly narrowed returns and conformance
        tooling can compare the member sets.
        """

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        """The catalog line advertising the final_answer sentinel, or None.

        INVARIANT: every planner's prepared prompt must advertise the
        final_answer sentinel SOMEWHERE - without it the model never emits
        the sentinel and the agent loop runs to max_steps. None here is
        legal only for a planner whose mandatory instructions advertise it
        inline instead (ManagerPlanner does exactly that). The invariant is
        pinned for every shipped planner by
        tests/modules/planning/test_final_answer_advertised.py.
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

    def _effective_user_input(self, history: List[Message], user_input: str) -> str:
        """Transform the incoming user input before the build. Default: as-is.

        The hook for planners whose prompt needs a synthesized input in some
        turn shapes. Concretely: mid-session, SimpleAgent drives follow-up
        steps with an EMPTY user_input (the real signal is the observation
        already in history); SimpleReActPlanner overrides this to substitute
        a continuation prompt ("review the original request, finish or take
        the next step") because small models stall on an empty user turn.
        Planners for strong models leave it as-is.
        """
        return user_input

    # Builder machinery and the prompt cache.

    @property
    def prompt_builder(self) -> PromptBuilder:
        """The planner's prompt content: the source builder, for customization.

        The read side of the customization surface. An implementor reads it
        to inspect the current content, passes it to save_builder to export
        a prompt file as an editing scaffold (the prompts/README.md
        workflow), or mutates it for programmatic tweaks such as appending
        an Example at runtime.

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
        snapshot = self._catalog_snapshot()
        if self._cache_is_fresh(source, snapshot):
            return self._prepared_cache[2]

        local_builder = source.clone()
        local_builder.format_instructions = (
            self._mandatory_instructions() + local_builder.format_instructions
        )
        self._attach_catalog(local_builder)
        self._prepared_cache = (source, snapshot, local_builder)
        return local_builder

    def _prepare_and_build_messages(
        self, history: List[Message], user_input: str
    ) -> List[Message]:
        """Build the LLM message list, always including the mandatory rules."""
        effective_input = self._effective_user_input(history, user_input)
        return self._prepared_builder().build_message_list(history, effective_input)

    def render_system_prompt(self) -> str:
        """The complete system prompt this planner sends the model, rendered.

        The transparency view of the code-vs-data prompt split: prompt files
        hold only the freely editable content, so reading one does not show
        the whole prompt - this does. It renders the prepared builder with
        the mandatory format instructions merged and the tool or worker
        catalog attached: everything the model sees except the conversation
        (history and user input) appended at plan time. Read-only; uses the
        same prepared-prompt cache as plan. The byte-pinned reference
        renders live under tests/modules/planning/snapshots/.
        """
        return self._prepared_builder().build_system_prompt_string()

    # Plan entry points.

    def plan(self, history: List[Message], user_input: str) -> PlanStep:
        """Synchronous wrapper around aplan."""
        return asyncio.run(self.aplan(history, user_input))

    async def aplan(self, history: List[Message], user_input: str) -> PlanStep:
        """Build the prompt, invoke the LLM, and parse the response."""
        messages = self._prepare_and_build_messages(history, user_input)
        response_message = await self.llm.ainvoke(messages)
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
