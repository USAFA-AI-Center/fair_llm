# fairlib/modules/action/tools/rag_tool.py
"""Retrieval-augmented generation (RAG) query tool.

RAGQueryTool gives an agent a search over a knowledge base (a vector store
behind an AbstractRetriever). It takes a natural language query, retrieves
the most similar passages, numbers them [S1], [S2], ... in the observation,
and asks the model to cite only those markers so a CitationVerifier can
check the answer afterwards.
"""

import threading
from typing import Optional

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import ToolInvocationError
from fairlib.core.grounding import GroundedContext, GroundedSource, documents_from_hits
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.grounding import AbstractGroundedContextBuilder
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.text_hygiene import strip_invisible_text
from fairlib.core.types import Document
from fairlib.modules.memory.grounding import GroundedContextBuilder
from fairlib.core.log import get_logger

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
    # Retrieval reads from the vector store. Session marker state is guarded by
    # a threading.Lock so parallel READ_ONLY batches cannot assign duplicate [S#].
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
        Initializes the tool with a retriever instance. The retriever is the
        component that directly communicates with the vector store.

        Args:
            retriever: Any object implementing the AbstractRetriever interface.
            top_k: The number of results from the vector store to return.
            grounder: Optional builder that numbers hits and adds a cite-only
                instruction. Defaults to GroundedContextBuilder.
            event_bus: Optional bus forwarded to the default grounder.
        """
        self.retriever = retriever
        self.top_k = top_k
        self.grounder = grounder or GroundedContextBuilder(event_bus=event_bus)
        self._session_sources: list[GroundedSource] = []
        self._next_index = 1
        # threading.Lock: marker assignment has no await points, and an
        # asyncio.Lock would bind to one loop and deadlock if the same
        # tool instance is used from another event loop.
        self._session_lock = threading.Lock()

    @property
    def grounded_context(self) -> Optional[GroundedContext]:
        """Accumulated sources for post-generation CitationVerifier checks.

        Verification-only: prompt_block is always empty. Per-retrieval
        cite-only blocks live in the Observation strings returned by each
        acall. Callers that need a prompt should use those observations
        (or rebuild from sources), not this property's prompt_block.
        """
        if not self._session_sources:
            return None
        return GroundedContext(
            sources=tuple(self._session_sources),
            prompt_block="",
        )

    def reset_grounding(self) -> None:
        """Clear accumulated sources so the next retrieve starts at [S1].

        Call at the start of each agent run (or task). The tool instance is
        typically long-lived in a ToolRegistry; without a reset, markers from
        a previous run remain in grounded_context.
        """
        self._session_sources.clear()
        self._next_index = 1

    def _clean_body(self, text: str) -> str:
        """Strip invisible characters from a retrieved passage body.

        Retrieved content is untrusted; a poisoned document can carry a
        zero-width payload. Applied before the grounder numbers and frames
        the passage. Length is bounded by the executor's observation cap.
        """
        return strip_invisible_text(text or "")

    async def acall(self, tool_input: RAGQueryInput) -> ToolOutput:
        """
        Executes the RAG query against the knowledge base.

        Args:
            tool_input: The query carrying the natural language claim to verify.

        Returns:
            A TextResult containing the retrieved information numbered [S1]..,
            or a message indicating that no relevant information was found.

        Raises:
            ToolInvocationError: when the retriever fails.
        """
        query = tool_input.query
        logger.info("Querying knowledge base for: '%s'", query)
        try:
            results = self.retriever.retrieve(query=query, top_k=self.top_k)
        except Exception as e:
            logger.error("RAG retrieval error: %s", str(e), exc_info=True)
            raise ToolInvocationError(
                "Could not query the knowledge base due to an internal error.",
                tool_name=self.name,
                raw_output=str(e),
            ) from e

        if not results:
            return TextResult(
                result="Observation: No relevant information was found in the knowledge base for this query."
            )

        # Clean each hit's body (invisible-strip + length cap) before it is
        # numbered and framed by the grounder, so a poisoned document cannot
        # smuggle an invisible payload or an unbounded chunk into the grounded
        # observation. Metadata (including any source locator) is preserved.
        cleaned = [
            Document(page_content=self._clean_body(doc.page_content or ""), metadata=doc.metadata)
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
            result="Observation: The following information was found:\n" + prompt_block
        )
