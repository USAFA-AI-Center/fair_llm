# <NOT_REVIEWED>
# fairlib/modules/action/tools/rag_tool.py
"""Retrieval-augmented generation (RAG) query tool.

RAGQueryTool gives an agent a search over a knowledge base (a vector store
behind an AbstractRetriever). It takes a natural language query, retrieves
the most similar passages, hands them to its grounder, which writes the
observation's block and gives each passage a marker, and reports the markers on
its bus, so a CitationVerifier can check the answer afterwards. The numbering is
run-scoped: a passage the run retrieved before reads with the marker it was
first given, so the same search reads the same, and a new passage takes the next
marker. on_run_start, which the executor awaits under each new run id, restarts
it at the first source.
"""

import threading
from typing import Any, Mapping, Optional, Union, cast

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import (
    ConfigurationError,
    FairlibError,
    ToolInvocationError,
)
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import GroundingAppliedEvent
from fairlib.core.grounding import GroundedContext, GroundedSource
from fairlib.core.interfaces.grounding import GroundedContextBuilder
from fairlib.core.limits import (
    bounded,
    exact_int,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.sandbox import JsonValue
from fairlib.core.text_hygiene import strip_invisible_text
from fairlib.core.types import (
    Document,
    SideEffect,
    TextResult,
    ToolCallContext,
    ToolOutput,
    ToolRunContext,
)
from fairlib.modules.memory.grounding import numbered_sources

# Configure a logger for this specific module
logger = get_logger(__name__)

# What names a passage within a run: its text and its metadata items.
_PassageKey = tuple[str, tuple[tuple[str, str, Union[str, int, float, None]], ...]]
_SCALAR_TYPES = (str, int, float, bool, type(None))


def _passage_key(document: Document) -> Optional[_PassageKey]:
    """The name of a retrieved passage within a run, or None when it has none.

    A store answers a passage's text and the metadata that names its source,
    and no id of its own, so two hits with equal text and equal metadata are
    one passage, and equal text from another source is another. Metadata
    holding anything but str keys and str, int, float, bool or None values
    names nothing, and that hit is numbered as a new passage.
    """
    metadata = document.metadata
    if type(metadata) is not dict:
        return None
    items: list[tuple[str, str, Union[str, int, float, None]]] = []
    for key, value in metadata.items():
        if type(key) is not str or type(value) not in _SCALAR_TYPES:
            return None
        items.append((key, type(value).__name__, value))
    items.sort(key=lambda item: item[0])
    return (document.page_content, tuple(items))


def _numbered_runs(numbered: dict[int, Document]) -> list[tuple[int, list[Document]]]:
    """The documents in marker order, split where the numbering skips a number."""
    runs: list[tuple[int, list[Document]]] = []
    for index in sorted(numbered):
        if runs and index == runs[-1][0] + len(runs[-1][1]):
            runs[-1][1].append(numbered[index])
        else:
            runs.append((index, [numbered[index]]))
    return runs


class RAGQueryInput(BaseModel):
    """The claim or topic to look up in the knowledge base."""

    query: str = Field(
        description="A natural language query or claim to look up in the knowledge base."
    )


class RAGQueryTool(AbstractTool):
    """Query a RAG knowledge base for relevant passages or to verify a claim."""

    # The name the agent will use to call this tool.
    name = "search_knowledge_base"
    # The description helps the agent's planner understand when to use this tool.
    description = (
        "Searches the knowledge base to verify claims or find information "
        "relevant to a topic. Each returned passage carries a marker; your "
        "final answer cites each fact it takes from a passage with that "
        "passage's marker, and invents no marker."
    )
    input_schema = RAGQueryInput
    output_schema = TextResult
    # Retrieval only reads the vector store; the run marker state is lock
    # guarded so parallel READ_ONLY batches cannot assign a marker twice.
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        retriever: AbstractRetriever,
        top_k: int = 2,
        *,
        grounder: GroundedContextBuilder = numbered_sources,
        event_bus: Optional[AgentEventBus] = None,
    ) -> None:
        """
        Args:
            retriever: The retriever that queries the vector store.
            top_k: The number of results to return.
            grounder: The builder that gives hits their markers and writes the
                block the model reads.
            event_bus: The bus each retrieval's GroundingAppliedEvent is emitted
                on, whichever builder answered. With None, nothing is reported.

        Raises:
            ConfigurationError: When grounder is not callable.
        """
        if not callable(grounder):
            raise ConfigurationError(
                f"RAGQueryTool's grounder is a GroundedContextBuilder, an async "
                f"callable; got a {type_name(grounder)}."
            )
        self.retriever = retriever
        self.top_k = top_k
        self.grounder = grounder
        self._event_bus = event_bus
        self._session_sources: list[GroundedSource] = []
        self._next_index = 1
        self._passage_indexes: dict[_PassageKey, int] = {}
        self._marker_indexes: dict[str, int] = {}
        self._session_lock = threading.Lock()
        self._generation = 0

    @property
    def grounded_context(self) -> Optional[GroundedContext]:
        """The sources this run retrieved, for post-generation CitationVerifier checks.

        It stays readable after the run until the next run starts. prompt_block
        is always empty here; the per-retrieval cite-only blocks live in the
        Observation strings each acall returns.
        """
        if not self._session_sources:
            return None
        return GroundedContext(
            sources=tuple(self._session_sources),
            prompt_block="",
        )

    async def on_run_start(self, context: ToolRunContext) -> None:
        """Forget the previous run's sources and markers, so this run starts at [S1].

        An agent's session log still holds the markers earlier runs wrote,
        so an answer is verified against grounded_context read after its own
        run, and an agent asking unrelated questions resets its session
        (await agent.session_log.reset()) between them so an old [S1] cannot
        be cited.
        """
        with self._session_lock:
            self._generation += 1
            self._session_sources.clear()
            self._passage_indexes.clear()
            self._marker_indexes.clear()
            self._next_index = 1

    async def run_state(self) -> JsonValue:
        """The run's numbering and sources as JSON, so a resumed run numbers as this one goes on to.

        A source whose metadata is not JSON makes the state not JSON, so a
        pause that reads it cannot be saved.
        """
        with self._session_lock:
            state = {
                "next": self._next_index,
                "passages": [
                    [text, [list(item) for item in items], index]
                    for (text, items), index in self._passage_indexes.items()
                ],
                "markers": dict(self._marker_indexes),
                "sources": [
                    {
                        "marker": source.marker,
                        "content": source.content,
                        "metadata": dict(source.metadata),
                        "locator": source.locator,
                        "extra_locators": list(source.extra_locators),
                    }
                    for source in self._session_sources
                ],
            }
        return cast(JsonValue, state)

    async def restore_run_state(self, state: JsonValue) -> None:
        """Take back the numbering and sources run_state returned.

        Raises:
            ConfigurationError: When state is not what run_state writes, naming
                this tool.
        """
        try:
            held = cast(Mapping[str, Any], state)
            next_index = exact_int(held["next"], "next", minimum=1)
            passages = {
                (text, tuple(tuple(item) for item in items)): exact_int(index, "index")
                for text, items, index in held["passages"]
            }
            markers = {
                exact_str(marker): exact_int(index, "index")
                for marker, index in held["markers"].items()
            }
            sources = [
                GroundedSource(
                    **{**entry, "extra_locators": tuple(entry["extra_locators"])}
                )
                for entry in held["sources"]
            ]
        except Exception as exc:  # a stored state is data, refused by name
            raise ConfigurationError(
                f"Tool '{self.name}' takes back only a state its run_state wrote: "
                f"{exception_type_name(exc)}: {exception_text(exc)}"
            ) from None
        with self._session_lock:
            self._generation += 1
            self._next_index = next_index
            self._passage_indexes = passages
            self._marker_indexes = markers
            self._session_sources = sources

    def _clean_body(self, text: str) -> str:
        """Clean a retrieved passage body before the grounder frames it.

        Retrieved content is untrusted; a poisoned document can carry a
        zero-width payload, which strip_invisible_text removes when
        text_hygiene.strip_invisible is on. The body is first bounded to
        limits.observation.max_result_chars (when set) so the scan never
        runs over more of a whole-file passage than the observation could
        carry; the executor applies the real observation bound afterwards.
        """
        return strip_invisible_text(
            bounded(text or "", limit("limits", "observation", "max_result_chars"))
        )

    async def acall(
        self, tool_input: RAGQueryInput, context: ToolCallContext
    ) -> ToolOutput:
        """
        Run the RAG query against the knowledge base.

        Args:
            tool_input: The query carrying the natural language claim to verify.

        Returns:
            A TextResult containing the grounder's block, or a message
            indicating that no relevant information was found.

        Raises:
            ToolInvocationError: when the retriever or the grounder fails, through
                ToolInvocationError.wrap, so a typed model failure inside
                retrieval keeps its kind and retryability; when a hit is not a
                Document; and when the grounder answers anything but a
                GroundedContext with one source per document.
        """
        query = tool_input.query
        logger.info("Querying knowledge base for: '%s'", query)
        try:
            results = await self.retriever.aretrieve(query=query, top_k=self.top_k)
        except Exception as exc:
            failure = ToolInvocationError.wrap(self.name, exc)
            logger.info(
                "RAG retrieval failed (%s): %s: %s",
                failure.kind.value,
                exception_type_name(exc),
                exception_text(exc),
                exc_info=not exact_isinstance(exc, FairlibError),
            )
            raise failure from exc

        if not results:
            return TextResult(
                result="No relevant information was found in the knowledge base for this query."
            )

        # Clean each hit's body (invisible-strip + length cap) before it is
        # numbered and framed by the grounder, so a poisoned document cannot
        # smuggle an invisible payload or an unbounded chunk into the grounded
        # observation. Metadata (including any source locator) is preserved.
        cleaned: list[Document] = []
        for hit in results:
            if not exact_isinstance(hit, Document):
                raise ToolInvocationError(
                    f"Tool '{self.name}': a retriever answers Documents; "
                    f"got a {type_name(hit)}.",
                    tool_name=self.name,
                )
            cleaned.append(
                Document(
                    page_content=self._clean_body(hit.page_content or ""),
                    metadata=hit.metadata,
                )
            )
        grounded = await self._numbered(cleaned)
        self._emit(grounded)
        return TextResult(
            result="The following information was found:\n" + grounded.prompt_block
        )

    async def _numbered(self, documents: list[Document]) -> GroundedContext:
        """Ground documents at run numbers: a passage seen before keeps its number.

        The numbers are reserved before the build: ToolExecutor may run READ_ONLY tools
        in parallel on this shared instance, and a builder can suspend. A passage keeps
        the number it was first given even when that build raised, and a passage
        repeated within one retrieval is shown once. The grounder takes one start_index,
        so the documents are grounded in marker order, one build per unbroken run of
        numbers, and the blocks are joined. A marker the grounder gives a passage stays
        that passage's for the run: the same marker on another passage, or another
        marker on a held passage, is refused before anything of the retrieval is kept. A
        build that a run start or a restore overtakes keeps nothing of its retrieval,
        since its numbers belong to the run before.
        """
        numbered: dict[int, Document] = {}
        with self._session_lock:
            generation = self._generation
            for document in documents:
                key = _passage_key(document)
                index = None if key is None else self._passage_indexes.get(key)
                if index is None:
                    index = self._next_index
                    self._next_index += 1
                    if key is not None:
                        self._passage_indexes[key] = index
                numbered.setdefault(index, document)
        sources: list[GroundedSource] = []
        indexes: list[int] = []
        blocks: list[str] = []
        for start, run in _numbered_runs(numbered):
            grounded = await self._grounded(run, start)
            sources.extend(grounded.sources)
            indexes.extend(range(start, start + len(run)))
            blocks.append(grounded.prompt_block)
        context = GroundedContext(
            sources=tuple(sources), prompt_block="\n".join(blocks)
        )
        with self._session_lock:
            if generation != self._generation:
                return context
            added: dict[str, tuple[int, GroundedSource]] = {}
            kept = {index: marker for marker, index in self._marker_indexes.items()}
            for source, index in zip(sources, indexes):
                held = self._marker_indexes.get(source.marker)
                if held is None and source.marker in added:
                    held = added[source.marker][0]
                if held is None and index not in kept:
                    added[source.marker] = (index, source)
                elif held != index:
                    raise self._marker_taken(source.marker)
            for marker, (index, source) in added.items():
                self._marker_indexes[marker] = index
                self._session_sources.append(source)
        return context

    def _marker_taken(self, marker: str) -> ToolInvocationError:
        """The refusal of a marker that names another passage or renames a held one."""
        try:
            grounder = exact_str(self.grounder.__qualname__)
        except Exception:  # a callable without a name reads as its type
            grounder = type_name(self.grounder)
        return ToolInvocationError(
            f"Tool '{self.name}': the grounder {grounder} gave the marker "
            f"{exact_str(marker)!r} to a passage other than the one this run "
            f"holds under it, or to a passage this run holds under another "
            f"marker; a marker names one passage of a run, and a passage keeps "
            f"its marker.",
            tool_name=self.name,
        )

    async def _grounded(self, documents: list[Document], start: int) -> GroundedContext:
        """The grounder's answer from start, or a typed failure naming this tool."""
        try:
            context = await self.grounder(documents, start)
        except Exception as exc:
            raise ToolInvocationError.wrap(self.name, exc) from exc
        if not exact_isinstance(context, GroundedContext):
            raise ToolInvocationError(
                f"Tool '{self.name}': a grounder answers a GroundedContext; "
                f"got a {type_name(context)}.",
                tool_name=self.name,
            )
        if len(context.sources) != len(documents):
            raise ToolInvocationError(
                f"Tool '{self.name}': a grounder answers one source per document; "
                f"got {len(context.sources)} for {len(documents)}.",
                tool_name=self.name,
            )
        return context

    def _emit(self, context: GroundedContext) -> None:
        """Report what the grounder assigned; a failure to report is logged, not raised."""
        if self._event_bus is None:
            return
        try:
            self._event_bus.emit(
                GroundingAppliedEvent(
                    source_count=len(context.sources),
                    markers=tuple(source.marker for source in context.sources),
                )
            )
        except Exception:
            logger.exception("Failed to emit GroundingAppliedEvent.")
