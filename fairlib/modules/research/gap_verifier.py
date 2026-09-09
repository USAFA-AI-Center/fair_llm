"""Gap-analysis action verifier for deep research agent loop."""

from __future__ import annotations

from fairlib.core.events import (
    ResearchBudgetExhaustedEvent,
    ResearchGapDetectedEvent,
    ResearchIterationStartedEvent,
    ResearchProviderFailureEvent,
)
from fairlib.core.interfaces.action_verifier import (
    AbstractActionVerifier,
    VerificationContext,
    VerificationResult,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.limits import bounded, scrub_provider_text
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer


class ResearchGapActionVerifier(AbstractActionVerifier):
    """After evidence retrieval, decide whether another search iteration is needed."""

    def __init__(
        self,
        context: ResearchContext,
        gap_analyzer: ResearchGapAnalyzer | None = None,
        *,
        max_iterations: int = 4,
        event_bus: AbstractEventBus | None = None,
    ) -> None:
        self.context = context
        self.gap_analyzer = gap_analyzer or ResearchGapAnalyzer()
        self.max_iterations = max_iterations
        self._event_bus = event_bus

    async def averify(self, context: VerificationContext) -> VerificationResult:
        if context.tool_name != "research_retrieve_evidence":
            return VerificationResult.approve()
        if not context.succeeded:
            # Failed retrieve must not finalize under a continue marker.
            if self.context.stop_reason != "BUDGET_EXHAUSTED":
                self.context.stop_reason = "PROVIDER_FAILURE"
                if self._event_bus is not None:
                    self._event_bus.emit(
                        ResearchProviderFailureEvent(
                            tool_name="research_retrieve_evidence",
                            detail=bounded(
                                scrub_provider_text(context.observation), 200
                            ),
                        )
                    )
            self.context.phase = "finalize"
            return VerificationResult.approve()
        ctx = self.context
        plan = ctx.plan
        if plan is None:
            return VerificationResult.approve()
        gap = self.gap_analyzer.analyze(
            plan,
            ctx.evidence,
            previous_queries=ctx.search_queries_run,
            previous_coverage=ctx.coverage,
        )
        ctx.coverage = gap.coverage
        ctx.unsupported_questions = list(gap.unsupported_questions)
        ctx.weak_questions = list(gap.weak_questions)
        if self._event_bus is not None and (
            gap.unsupported_questions or gap.weak_questions or gap.new_queries
        ):
            self._event_bus.emit(
                ResearchGapDetectedEvent(
                    unsupported_count=len(gap.unsupported_questions),
                    coverage=float(gap.coverage),
                )
            )
        ctx.evidence_matrix = gap.evidence_matrix
        # A prior acquire/search budget stop is final: retrieve once, then finish.
        if ctx.stop_reason == "BUDGET_EXHAUSTED":
            ctx.phase = "finalize"
            return VerificationResult.approve()
        if gap.evidence_sufficient:
            ctx.stop_reason = gap.stop_reason or "COMPLETED"
            ctx.phase = "finalize"
            return VerificationResult.approve()
        if ctx.iteration >= self.max_iterations:
            if ctx.stop_reason != "BUDGET_EXHAUSTED":
                ctx.stop_reason = "BUDGET_EXHAUSTED"
                if self._event_bus is not None:
                    self._event_bus.emit(
                        ResearchBudgetExhaustedEvent(stop_reason=ctx.stop_reason)
                    )
            ctx.phase = "finalize"
            return VerificationResult.approve()
        # analyzer may set NO_NEW_EVIDENCE (marginal gain) while still
        # emitting new_queries - honor the terminal stop before continuing.
        if gap.stop_reason == "NO_NEW_EVIDENCE":
            ctx.stop_reason = "NO_NEW_EVIDENCE"
            ctx.phase = "finalize"
            return VerificationResult.approve()
        if gap.new_queries:
            ctx.iteration += 1
            followups = [q for q in gap.new_queries if q not in ctx.search_queries_run]
            # Prepend gap follow-ups so they run before leftover plan queries.
            remaining = [q for q in ctx.pending_search_queries if q not in followups]
            ctx.pending_search_queries = followups + remaining
            ctx.phase = "search"
            # Never clear stop_reason to None; report construction requires str.
            ctx.stop_reason = gap.stop_reason or "NEED_MORE_EVIDENCE"
            if self._event_bus is not None:
                self._event_bus.emit(
                    ResearchIterationStartedEvent(
                        query=ctx.original_query
                        or (plan.original_query if plan else ""),
                        iteration=ctx.iteration,
                    )
                )
            return VerificationResult.reject(
                feedback=f"Need more evidence; follow-up queries: {gap.new_queries}"
            )
        ctx.stop_reason = gap.stop_reason or "NO_NEW_EVIDENCE"
        ctx.phase = "finalize"
        return VerificationResult.approve()
