"""Research-layer pin for failed retrieve reaching the gap verifier."""

from __future__ import annotations

import pytest

from fairlib.core.event_bus import AgentEventBus
from fairlib.core.interfaces.action_verifier import VerificationContext
from fairlib.modules.agent.screening import ToolCallScreeningOutcome
from fairlib.modules.agent.verification import verify_observation
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.gap_verifier import ResearchGapActionVerifier
from fairlib.modules.research.query_planner import ResearchPlan


@pytest.mark.asyncio
async def test_gap_verifier_records_failed_retrieve():
    seen = []

    class _RecordingGap(ResearchGapActionVerifier):
        async def averify(self, context: VerificationContext):
            seen.append(context.succeeded)
            return await super().averify(context)

    ctx = ResearchContext(
        plan=ResearchPlan(
            original_query="q",
            search_queries=["q"],
            required_evidence=["e"],
        ),
        phase="gap_check",
    )
    outcome = ToolCallScreeningOutcome(
        tool_name="research_retrieve_evidence",
        observation="retrieve boom",
        succeeded=False,
        tool_input={},
    )
    obs, failed = await verify_observation(
        events=AgentEventBus(),
        action_verifier=_RecordingGap(ctx, max_iterations=4),
        step=1,
        outcome=outcome,
    )
    assert seen == [False]
    assert failed is False
    assert obs == "retrieve boom"
    assert ctx.stop_reason == "PROVIDER_FAILURE"
    assert ctx.phase == "finalize"
