"""Agent tool for bounded deep web research."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from fairlib.core.errors import DegradedResponse, ToolInvocationError
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
from fairlib.modules.research.models import DeepResearchReport


class DeepResearchInput(BaseModel):
    query: str = Field(description="Research question to investigate on the live web.")
    max_iterations: int | None = Field(
        default=None,
        ge=1,
        description="Optional override for research loop iterations.",
    )
    freshness_required: bool = Field(
        default=False, description="Prefer recent sources when true."
    )


class DeepResearchTool(AbstractTool):
    """Run federated deep-web research and index results into the knowledge base."""

    name = "deep_research"
    description = (
        "Plans and executes bounded deep-web research: federated search, content "
        "acquisition, hybrid retrieval, evidence grading, and grounded synthesis."
    )
    input_schema = DeepResearchInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    reaches_network = True
    required_capability = "network"

    def __init__(
        self,
        orchestrator: DeepResearchOrchestrator,
        *,
        network_egress: tuple[tuple[str, int], ...],
    ) -> None:
        self.orchestrator = orchestrator
        self.network_egress = network_egress

    async def acall(self, tool_input: DeepResearchInput) -> ToolOutput:
        report: DeepResearchReport = await self.orchestrator.run(
            tool_input.query,
            freshness_required=tool_input.freshness_required,
            max_iterations=tool_input.max_iterations,
        )
        if report.stop_reason == "PROVIDER_FAILURE" and report.evidence_items == 0:
            raise ToolInvocationError(
                f"Deep research failed: {report.stop_reason}",
                tool_name=self.name,
            )
        if report.stop_reason == "BUDGET_EXHAUSTED" and report.evidence_items == 0:
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.RESOURCE_EXHAUSTED,
                "Deep research stopped: budget exhausted before synthesis.",
                provider="deep_research",
            )
        if report.stop_reason == "NO_NEW_EVIDENCE" and report.evidence_items == 0:
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.MALFORMED_RESPONSE,
                "Deep research found no evidence for the query.",
                provider="deep_research",
            )
        if (
            report.stop_reason == "SYNTHESIS_EMPTY"
            and not (report.answer or "").strip()
        ):
            raise DegradedResponse.for_kind(
                DegradedResponse.Kind.MALFORMED_RESPONSE,
                "Deep research synthesis returned empty content.",
                provider="deep_research",
            )
        # do not expose draft.raw_answer to the agent observation.
        return TextResult(
            result=json.dumps(
                report.model_dump(mode="json", exclude={"draft"}),
                indent=2,
                ensure_ascii=True,
            )
        )
