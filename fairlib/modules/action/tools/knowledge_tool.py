# fairlib.modules.action/tools/knowledge_tool.py
"""
Knowledge base query tool (RAG).

This module provides a specialized tool that allows an agent to perform
Retrieval-Augmented Generation (RAG) queries against a pre-built knowledge
base (vector store).

KnowledgeBaseQueryTool takes a natural language query (for example, a claim
from a student's essay) and uses a retriever to find the most semantically
similar text chunks from the course materials. It then formats these findings
into a clear Observation for the calling agent to use in its reasoning process.

This tool is the key component that enables the FactChecker agent.
"""
import logging

from pydantic import BaseModel, Field

from fairlib import AbstractRetriever, AbstractTool
from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.text_hygiene import collapse_untrusted_text
from fairlib.core.types import Document

# Configure a logger for this specific module
logger = logging.getLogger(__name__)

# Source labels ride inside a single observation line; anything longer
# than this is a pathological filename, not a citation.
_MAX_SOURCE_LABEL_CHARS = 200


class KnowledgeQueryInput(BaseModel):
    """The claim or topic to look up in the knowledge base."""
    query: str = Field(description="A natural language query or claim to verify against course materials.")


class KnowledgeBaseQueryTool(AbstractTool):
    """
    A tool that allows an agent to query a RAG knowledge base to find
    relevant context or verify claims.
    """
    # The name the agent will use to call this tool.
    name = "course_knowledge_query"
    # The description helps the agent's planner understand when to use this tool.
    description = "Queries course materials to verify claims or find information relevant to a topic."
    input_schema = KnowledgeQueryInput
    output_schema = TextResult
    # Retrieval reads from the vector store and mutates nothing.
    side_effect = SideEffect.READ_ONLY

    def __init__(self, retriever: AbstractRetriever, top_k: int = 2):
        """
        Initializes the tool with a retriever instance. The retriever is the
        component that directly communicates with the vector store.

        Args:
            retriever: Any object implementing the AbstractRetriever interface.

            top_k: The number of results from the vector store to return.
        """
        self.retriever = retriever
        self.top_k = top_k
    
    async def acall(self, tool_input: KnowledgeQueryInput) -> ToolOutput:
        """
        Executes the RAG query against the knowledge base.

        Args:
            tool_input: The query carrying the natural language claim to verify.

        Returns:
            A TextResult containing the retrieved information, or a message
            indicating that no relevant information was found.

        Raises:
            ToolInvocationError: when the retriever fails.
        """
        query = tool_input.query
        logger.info(f"Querying knowledge base for: '{query}'")
        try:
            results = self.retriever.retrieve(query=query, top_k=self.top_k)
        except Exception as e:
            logger.error(f"RAG retrieval error: {e}", exc_info=True)
            raise ToolInvocationError(
                "Could not query the knowledge base due to an internal error.",
                tool_name=self.name,
                raw_output=str(e),
            ) from e

        if not results:
            return TextResult(
                result="Observation: No relevant information was found in the knowledge base for this query."
            )

        # Normalize results to strings for consistent formatting. A chunk
        # that knows where it came from says so: retrieval without the
        # source label makes any citation the model produces unverifiable.
        normalized_chunks = []
        for item in results:
            if isinstance(item, str):
                normalized_chunks.append(item)
            elif isinstance(item, Document):
                source = (item.metadata or {}).get("source")
                content = item.page_content or ""
                if source:
                    # The label comes from ingested filenames - untrusted
                    # input on its way into a prompt. Collapsed to one
                    # bounded, visible line; a single-line filename can
                    # still read as text, so the label is framed as data,
                    # never trusted as an instruction.
                    label = collapse_untrusted_text(str(source), _MAX_SOURCE_LABEL_CHARS)
                    normalized_chunks.append(f"[source: {label}]\n{content}")
                else:
                    normalized_chunks.append(content)
            else:
                normalized_chunks.append(str(item))

        formatted_results = "\n---\n".join(normalized_chunks)
        return TextResult(result=f"Observation: The following information was found:\n{formatted_results}")
