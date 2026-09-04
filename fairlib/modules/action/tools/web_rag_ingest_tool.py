"""Tool wrapper for live web-to-RAG ingestion."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.modules.memory.web_ingest import WebIngestionReport, WebRAGIngestor


class WebRAGIngestInput(BaseModel):
    """Input for indexing live web content into the knowledge base."""

    query: str = Field(description="Search query used to discover web sources.")
    search_type: str = Field(
        default="general",
        description="Type of search (general, news, financial, academic, etc.).",
    )


class WebRAGIngestTool(AbstractTool):
    """
    Searches the live web, retrieves full source content, chunks it,
    and adds it to the configured RAG knowledge base.
    """

    name = "web_rag_ingest"
    description = (
        "Searches the live web, retrieves full source content, chunks it, "
        "and adds it to the configured RAG knowledge base."
    )
    input_schema = WebRAGIngestInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True
    required_capability = "network"

    def __init__(self, ingestor: WebRAGIngestor) -> None:
        self.ingestor = ingestor
        self.network_egress = ingestor.searcher.network_egress

    async def acall(self, tool_input: WebRAGIngestInput) -> ToolOutput:
        report: WebIngestionReport = await self.ingestor.aingest(
            tool_input.query,
            search_type=tool_input.search_type,
        )
        # Partial success: some sources indexed despite per-URL failures.
        if report.indexed_sources > 0:
            return TextResult(result=report.model_dump_json(indent=2))
        if report.failures:
            raise ToolInvocationError(
                "; ".join(report.failures),
                tool_name=self.name,
            )
        raise ToolInvocationError(
            "No sources indexed",
            tool_name=self.name,
        )
