# fairlib.modules.planning/base_react_planner.py
"""Shared shell for the text planners.

Every text planner in fairlib (ReActPlanner, SimpleReActPlanner,
MultiActionReActPlanner, ManagerPlanner) drives the same loop: keep a default
prompt builder, merge the mandatory format instructions its parser depends on,
attach a catalog of callable things, build the message list, invoke the LLM,
and parse the response or raise the typed error the agent retry path routes
on. Before this base existed each planner carried its own copy of that shell,
and the copies had already drifted; this class owns the shell once, and the
planners supply only what genuinely differs, through the hooks below.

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
fingerprint, so a 60-step run does not deep-copy the builder and re-render
every tool's Pydantic schema per step. The cache invalidates when
prompt_builder or tool_registry is re-assigned or when the catalog
fingerprint changes: a tool or worker added, removed, or replaced under the
same name (entries are fingerprinted by name and object identity). Mutating
a user-supplied builder - or a tool or worker object - IN PLACE after
wiring is not detected - re-assign prompt_builder or the registry to pick
the change up. The date-context section
stays fresh: PromptBuilder renders it at build_message_list time, which the
base calls per plan.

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
from typing import List, Optional, Tuple, Union

from fairlib.core.errors import PlannerParseError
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

logger = logging.getLogger(__name__)

PlanStep = Union[FinalAnswer, Tuple[Thought, Action], ToolCallBatch]

# Catalog fingerprint: sorted (entry name, entry object id) pairs.
_CatalogFingerprint = Tuple[Tuple[str, int], ...]
# Prompt-cache entry: ((builder id, catalog fingerprint), prepared builder).
_PreparedCache = Tuple[Tuple[int, _CatalogFingerprint], PromptBuilder]


class BaseReActPlanner(AbstractPlanner):
    """The shared class shell every fairlib text planner subclasses.

    Concrete planners keep their own parsers, prompts, and memory formats;
    this base owns construction, the builder property, the mandatory-
    instruction merge, catalog attachment, the plan/aplan shim, the parse
    preamble, and the prompt cache.
    """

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

        Annotated with the expanded union (not the PlanStep alias) so
        overrides may declare covariantly narrowed returns and conformance
        tooling can compare the member sets.
        """

    def _final_answer_instruction(self) -> Optional[ToolInstruction]:
        """The catalog line advertising the final_answer sentinel, or None."""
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

    def _catalog_fingerprint(self) -> _CatalogFingerprint:
        """A cheap value that changes when the attachable catalog changes.

        For registry-backed planners the fingerprint pairs each tool name
        with the tool instance's identity, so registering, removing, or
        REPLACING a tool - same name, new object, as a composite-registry
        shadow or an MCP refresh produces - invalidates the prompt cache.
        Mutating a tool's attributes in place on the same object is not
        detected - re-assign tool_registry (or prompt_builder) to force a
        rebuild.
        """
        if self.tool_registry is None:
            return ()
        return tuple(
            sorted(
                (name, id(tool))
                for name, tool in self.tool_registry.get_all_tools().items()
            )
        )

    def _effective_user_input(self, history: List[Message], user_input: str) -> str:
        """Transform the incoming user input before the build. Default: as-is."""
        return user_input

    # Builder machinery and the prompt cache.

    @property
    def prompt_builder(self) -> PromptBuilder:
        """The prompt builder, for customization.

        Mandatory format instructions are still merged at build time so the
        parser keeps working whatever the builder carries. Re-assign this
        property after mutating a builder in place - assignment is what
        invalidates the prepared-prompt cache.
        """
        if self._user_prompt_builder is not None:
            return self._user_prompt_builder
        return self._default_builder

    @prompt_builder.setter
    def prompt_builder(self, value: PromptBuilder):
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
        self._tool_registry = value
        self._prepared_cache = None

    def _prepared_builder(self) -> PromptBuilder:
        """The merged, catalog-attached builder, prepared once and cached.

        The prepared builder is only ever READ after preparation (its
        build_message_list renders from it without mutating), so reuse
        across plan calls is safe; anything that changes what it should
        contain (builder re-assignment, catalog fingerprint change) makes
        a fresh one.
        """
        source = self.prompt_builder
        key = (id(source), self._catalog_fingerprint())
        if self._prepared_cache is not None and self._prepared_cache[0] == key:
            return self._prepared_cache[1]

        local_builder = source.clone()
        local_builder.format_instructions = (
            self._mandatory_instructions() + local_builder.format_instructions
        )
        self._attach_catalog(local_builder)
        self._prepared_cache = (key, local_builder)
        return local_builder

    def _prepare_and_build_messages(
        self, history: List[Message], user_input: str
    ) -> List[Message]:
        """Build the LLM message list, always including the mandatory rules."""
        effective_input = self._effective_user_input(history, user_input)
        return self._prepared_builder().build_message_list(history, effective_input)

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
        does not exist. (Historically SimpleReActPlanner matched
        case-insensitively while the others matched exactly; this base
        standardizes on the forgiving behavior.)
        """
        return tool_name.strip().lower() == FINAL_ANSWER_TOOL

    @staticmethod
    def _dump_turn(payload: dict) -> Message:
        """Serialize a turn payload in the shared stored-turn JSON shape.

        indent=4 is deliberate; see the module docstring for the policy.
        """
        return Message(role="assistant", content=json.dumps(payload, indent=4))
