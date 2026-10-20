# <NOT_REVIEWED>
# fairlib/modules/action/tools/rag_tool.py
"""Retrieval-augmented generation (RAG) query tool.

RAGQueryTool gives an agent a search over a knowledge base (a vector store
behind an AbstractRetriever). It takes a natural language query, retrieves
the most similar passages, numbers them [S1], [S2], ... in the observation,
and asks the model to cite only those markers so a CitationVerifier can
check the answer afterwards. The numbering is run-scoped: on_run_start,
which SimpleAgent calls at the start of every run, restarts it at [S1].
"""

import threading
from typing import Optional

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import FairlibError, ToolInvocationError
from fairlib.core.grounding import GroundedContext, GroundedSource, documents_from_hits
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.grounding import AbstractGroundedContextBuilder
from fairlib.core.interfaces.tools import (
    SideEffect,
    TextResult,
    ToolOutput,
    ToolRunContext,
)
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    limit,
)
from fairlib.core.log import get_logger
from fairlib.core.text_hygiene import strip_invisible_text
from fairlib.core.types import Document
from fairlib.modules.memory.grounding import GroundedContextBuilder

# Configure a logger for this specific module
logger = get_logger(__name__)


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
        "relevant to a topic. Returned passages are numbered [S1], [S2], ...; "
        "cite only those markers and do not invent sources."
    )
    input_schema = RAGQueryInput
    output_schema = TextResult
    # Retrieval only reads the vector store; the run marker state is lock
    # guarded so parallel READ_ONLY batches cannot assign duplicate [S#].
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        retriever: AbstractRetriever,
        top_k: int = 2,
        *,
        grounder: AbstractGroundedContextBuilder | None = None,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        """
        Args:
            retriever: The retriever that queries the vector store.
            top_k: The number of results to return.
            grounder: Optional builder that numbers hits and adds a cite-only
                instruction. Defaults to GroundedContextBuilder.
            event_bus: Optional bus forwarded to the default grounder.
        """
        self.retriever = retriever
        self.top_k = top_k
        self.grounder = grounder or GroundedContextBuilder(event_bus=event_bus)
        self._session_sources: list[GroundedSource] = []
        self._next_index = 1
        # A threading.Lock rather than asyncio.Lock: marker assignment has no
        # await points, and an asyncio.Lock would bind to one event loop.
        self._session_lock = threading.Lock()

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

    def on_run_start(self, context: ToolRunContext) -> None:
        """Clear the sources of the previous run, so this run's first retrieval is [S1].

        A stateful agent's memory still holds the markers earlier runs
        wrote, so an answer is verified against grounded_context read after
        its own run, and an agent asking unrelated questions is built
        stateless (or with a fresh memory) so an old [S1] cannot be cited.
        """
        with self._session_lock:
            self._session_sources.clear()
            self._next_index = 1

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

    async def acall(self, tool_input: RAGQueryInput) -> ToolOutput:
        """
        Run the RAG query against the knowledge base.

        Args:
            tool_input: The query carrying the natural language claim to verify.

        Returns:
            A TextResult containing the retrieved information numbered [S1]..,
            or a message indicating that no relevant information was found.

        Raises:
            ToolInvocationError: when the retriever fails, through
                ToolInvocationError.wrap, so a typed model failure inside
                retrieval keeps its kind and retryability.
        """
        query = tool_input.query
        logger.info("Querying knowledge base for: '%s'", query)
        try:
            results = await self.retriever.aretrieve(query=query, top_k=self.top_k)
        except Exception as exc:
            failure = ToolInvocationError.wrap(self.name, exc)
            logger.warning(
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
        cleaned = [
            Document(
                page_content=self._clean_body(doc.page_content or ""),
                metadata=doc.metadata,
            )
            for doc in documents_from_hits(results)
        ]
        # Serialize marker assignment: ToolExecutor may run READ_ONLY tools in
        # parallel on this shared instance.
        with self._session_lock:
            context = self.grounder.build(cleaned, start_index=self._next_index)
            self._session_sources.extend(context.sources)
            self._next_index += len(context.sources)
            prompt_block = context.prompt_block
        return TextResult(
            result="The following information was found:\n" + prompt_block
        )
