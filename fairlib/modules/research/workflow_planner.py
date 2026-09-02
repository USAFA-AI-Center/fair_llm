"""Deterministic workflow planner for deep research via SimpleAgent."""

from __future__ import annotations

from typing import List, Optional, Union

from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)
from fairlib.modules.research.context import ResearchContext
from fairlib.modules.research.query_planner import ResearchQueryPlanner
from fairlib.modules.research.research_tools import (
    ResearchAcquireInput,
    ResearchRetrieveInput,
    ResearchSearchInput,
)
from fairlib.modules.research.source_scoring import domain_from_url


class ResearchWorkflowPlanner(AbstractPlanner):
    """Drive research tools through a bounded state machine (no LLM planning)."""

    def __init__(
        self,
        context: ResearchContext,
        query_planner: ResearchQueryPlanner,
        *,
        max_search_queries: int = 12,
        max_sources: int = 40,
        max_total_pages: int = 100,
        max_network_requests: int = 100,
        max_results_per_domain: int = 3,
    ) -> None:
        self.context = context
        self.query_planner = query_planner
        self.max_search_queries = max_search_queries
        self.max_sources = max_sources
        self.max_total_pages = max_total_pages
        self.max_network_requests = max_network_requests
        self.max_results_per_domain = max_results_per_domain

    async def aplan(
        self,
        messages: List[Message],
        user_input: Optional[str] = None,
        **kwargs,
    ) -> Union[ToolCallBatch, FinalAnswer]:
        ctx = self.context
        if user_input is not None:
            ctx.original_query = user_input
            ctx.plan = await self.query_planner.plan(
                user_input, freshness_required=ctx.freshness_required
            )
            ctx.pending_search_queries = list(ctx.plan.search_queries)
            ctx.phase = "search"
            ctx.iteration = 1
            return self._next_step()

        if ctx.phase == "finalize":
            return FinalAnswer(text=ctx.answer)
        return self._next_step()

    def plan(
        self,
        messages: List[Message],
        user_input: Optional[str] = None,
        **kwargs,
    ) -> Union[ToolCallBatch, FinalAnswer]:
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self.aplan(messages, user_input, **kwargs)
        )

    def _budget_exhausted(self) -> bool:
        ctx = self.context
        exhausted = False
        if len(ctx.search_queries_run) >= self.max_search_queries:
            ctx.stop_reason = "BUDGET_EXHAUSTED"
            exhausted = True
        elif ctx.network_requests >= self.max_network_requests:
            ctx.stop_reason = "BUDGET_EXHAUSTED"
            exhausted = True
        elif ctx.pages_acquired >= self.max_total_pages:
            ctx.stop_reason = "BUDGET_EXHAUSTED"
            exhausted = True
        if exhausted:
            bus = getattr(self, "_event_bus", None)
            if bus is not None:
                from fairlib.core.events import ResearchBudgetExhaustedEvent

                bus.emit(ResearchBudgetExhaustedEvent(stop_reason="BUDGET_EXHAUSTED"))
            return True
        return False

    def _next_step(self) -> Union[ToolCallBatch, FinalAnswer]:
        ctx = self.context
        if self._budget_exhausted():
            ctx.phase = "finalize"
            return FinalAnswer(text=ctx.answer or "Budget exhausted.")

        if ctx.phase == "search":
            if not ctx.pending_search_queries:
                ctx.phase = "retrieve"
                return self._next_step()
            query = ctx.pending_search_queries.pop(0)
            if query in ctx.search_queries_run:
                return self._next_step()
            return ToolCallBatch(
                thought=Thought(text=f"Search: {query}"),
                actions=(
                    Action(
                        tool_name="research_federated_search",
                        tool_input=ResearchSearchInput(query=query),
                    ),
                ),
            )

        if ctx.phase == "acquire":
            while ctx.acquire_index < len(ctx.pending_acquire):
                if len(ctx.acquired_sources) >= self.max_sources:
                    ctx.phase = "retrieve"
                    return self._next_step()
                item = ctx.pending_acquire[ctx.acquire_index]
                ctx.acquire_index += 1
                domain = domain_from_url(item.url)
                if ctx.domain_counts.get(domain, 0) >= self.max_results_per_domain:
                    continue
                return ToolCallBatch(
                    thought=Thought(text=f"Acquire: {item.url}"),
                    actions=(
                        Action(
                            tool_name="research_acquire_ingest",
                            tool_input=ResearchAcquireInput(
                                url=item.url,
                                raw_content=item.raw_content,
                                title=item.title,
                                author=item.author,
                                date_published=item.date_published,
                                source_provider=item.source_provider,
                                search_query=ctx.last_search_query,
                                quality=item.quality,
                            ),
                        ),
                    ),
                )
            ctx.phase = "retrieve"
            return self._next_step()

        if ctx.phase == "retrieve":
            ctx.phase = "gap_check"
            return ToolCallBatch(
                thought=Thought(text="Retrieve evidence"),
                actions=(
                    Action(
                        tool_name="research_retrieve_evidence",
                        tool_input=ResearchRetrieveInput(query=ctx.original_query),
                    ),
                ),
            )

        if ctx.phase == "gap_check":
            ctx.phase = "finalize"
            return FinalAnswer(text=ctx.answer or "Research step complete.")

        if ctx.phase == "finalize":
            return FinalAnswer(text=ctx.answer)

        return FinalAnswer(text="No research steps remaining.")

    def format_turn_for_memory(
        self, step: Union[ToolCallBatch, FinalAnswer]
    ) -> Message:
        if isinstance(step, FinalAnswer):
            return Message(role="assistant", content=step.text)
        tools = ", ".join(a.tool_name for a in step.actions)
        return Message(
            role="assistant", content=f"Thought: {step.thought.text}\nTools: {tools}"
        )
