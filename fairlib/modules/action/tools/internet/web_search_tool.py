"""Exa search through the upstream mcporter CLI."""

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib.core.errors import ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)

from ._cli import run_cli
from ._content import InternetInput, external_content


class WebSearchInput(InternetInput):
    query: str = Field(min_length=2, max_length=1000)
    max_results: int = Field(default=5, ge=1, le=10)


class WebSearchTool(AbstractTool):
    name = "search_web"
    description = "Search current public web sources. Read important source URLs with read_web_page."
    input_schema: type[BaseModel] = WebSearchInput
    output_schema: type[ToolOutput] = TextResult
    side_effect = SideEffect.EXTERNAL_READ
    required_capability: str | None = "internet.search"
    reaches_network = True
    network_egress: Sequence[tuple[str, int]] | object | None = (("mcp.exa.ai", 443),)

    async def acall(self, tool_input: WebSearchInput) -> ToolOutput:
        output = await run_cli(
            self.name,
            "mcporter",
            "--config",
            str(Path(__file__).with_name("exa.json")),
            "call",
            "exa.web_search_exa",
            "--args",
            json.dumps(
                {"query": tool_input.query, "numResults": tool_input.max_results}
            ),
            "--output",
            "json",
            "--no-oauth",
        )
        try:
            envelope = json.loads(output)
        except ValueError:
            envelope = None  # Some mcporter versions render text content directly.
        if isinstance(envelope, dict) and envelope.get("isError") is True:
            raise ToolInvocationError(
                "search_web: Exa reported a tool failure; check backend availability.",
                tool_name=self.name,
                retryable=False,
            )
        return external_content(output, source="https://mcp.exa.ai/mcp (Exa search)")
