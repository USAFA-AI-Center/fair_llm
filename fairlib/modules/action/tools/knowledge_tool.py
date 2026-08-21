# fairlib.modules.action/tools/knowledge_tool.py
"""
Knowledge base query tool (RAG).

This module provides a specialized tool that allows an agent to perform
Retrieval-Augmented Generation (RAG) queries against a pre-built knowledge
base (vector store).

KnowledgeBaseQueryTool takes a natural language query (for example, a claim
from a student's essay) and uses a retriever to find the most semantically
similar text chunks from the course materials. It then numbers those hits as
[S1], [S2], ... in the Observation and asks the model to cite only those
markers, so a post-generation CitationVerifier can check the citations.

This tool is the key component that enables the FactChecker agent.
"""

import logging
import threading
from typing import Optional

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import ToolInvocationError
from fairlib.core.grounding import GroundedContext, GroundedSource, documents_from_hits
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.grounding import AbstractGroundedContextBuilder
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.text_hygiene import log_safe, strip_invisible_text
from fairlib.core.types import Document
from fairlib.modules.memory.grounding import GroundedContextBuilder

# Configure a logger for this specific module
logger = logging.getLogger(__name__)

# Default ceiling on each retrieved passage body rendered into the
# observation. A Document's page_content has no length ceiling anywhere in
# fairlib (a whole-file ingest is stored verbatim), so without this a single
# retrieved chunk could inject an unbounded string into the prompt, the same
# context-exhaustion vector the MCP and web tools cap. Bounding per body keeps
# the total bounded by top_k times this cap. Tunable via the constructor.
_DEFAULT_MAX_RESULT_CHARS = 50_000


class KnowledgeQueryInput(BaseModel):
    """The claim or topic to look up in the knowledge base."""

    query: str = Field(
        description="A natural language query or claim to verify against course materials."
    )


class KnowledgeBaseQueryTool(AbstractTool):
    """
    A tool that allows an agent to query a RAG knowledge base to find
    relevant context or verify claims.
    """

    # The name the agent will use to call this tool.
    name = "course_knowledge_query"
    # The description helps the agent's planner understand when to use this tool.
    description = (
        "Queries course materials to verify claims or find information relevant "
        "to a topic. Returned passages are numbered [S1], [S2], ...; cite only "
        "those markers and do not invent sources."
    )
    input_schema = KnowledgeQueryInput
    output_schema = TextResult
    # Retrieval reads from the vector store. Session marker state is guarded by
    # a threading.Lock so parallel READ_ONLY batches cannot assign duplicate [S#].
    side_effect = SideEffect.READ_ONLY

    def __init__(
        self,
        retriever: AbstractRetriever,
        top_k: int = 2,
        max_result_chars: int = _DEFAULT_MAX_RESULT_CHARS,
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
            max_result_chars: Ceiling on each retrieved passage body rendered
                into the observation, so one oversized chunk cannot flood the
                prompt.
            grounder: Optional builder that numbers hits and adds a cite-only
                instruction. Defaults to GroundedContextBuilder.
            event_bus: Optional bus forwarded to the default grounder.
        """
        self.retriever = retriever
        self.top_k = top_k
        self.max_result_chars = max_result_chars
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
        """Invisible-strip a retrieved passage body and bound its length.

        Retrieved content is untrusted: a poisoned document can carry a
        zero-width payload or an unbounded chunk. The input is sliced to the
        cap before stripping so the scan cost is bounded by the cap, not by
        the length of an unbounded (whole-file) Document; strip_invisible_text
        carries no length bound of its own. A body over the cap is marked
        truncated. Applied before the content is numbered and framed by the
        grounder, so the grounded observation cannot carry a smuggled
        invisible payload or flood the prompt.
        """
        raw = text or ""
        truncated = len(raw) > self.max_result_chars
        body = strip_invisible_text(raw[: self.max_result_chars])
        if truncated:
            body += "\n... [passage truncated]"
        return body

    async def acall(self, tool_input: KnowledgeQueryInput) -> ToolOutput:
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
        # The query is the model's own tool-call argument and can itself echo
        # an injection payload from a prior retrieved document, so it is
        # log_safe'd before the log sink like any other untrusted text.
        logger.info("Querying knowledge base for: '%s'", log_safe(query, max_chars=300))
        try:
            results = self.retriever.retrieve(query=query, top_k=self.top_k)
        except Exception as e:
            logger.error("RAG retrieval error: %s", log_safe(str(e)), exc_info=True)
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
