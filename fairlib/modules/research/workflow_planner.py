"""Deterministic workflow planner for deep research via SimpleAgent."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Union
from uuid import uuid4

from fairlib.core.interfaces.planner import AbstractPlanner
from fairlib.core.limits import scrub_provider_text
from fairlib.core.message import (
    Action,
    FinalAnswer,
    Message,
    Thought,
    ToolCallBatch,
)

if TYPE_CHECKING:
    from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.modules.memory.web_ingest import canonicalize_url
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
        self._event_bus: Optional["AbstractEventBus"] = None

    def bind_event_bus(self, bus: "AbstractEventBus") -> None:
        """Store the bus used for budget-exhausted research events."""
        self._event_bus = bus

    def _begin_query(self, user_input: str, plan) -> ToolCallBatch | FinalAnswer:
        ctx = self.context
        freshness = ctx.freshness_required
        ctx.reset()
        ctx.freshness_required = freshness
        ctx.run_id = uuid4().hex
        ctx.original_query = user_input
        ctx.plan = plan
        ctx.pending_search_queries = list(plan.search_queries)
        ctx.phase = "search"
        ctx.iteration = 1
        if self._event_bus is not None:
            from fairlib.core.events import ResearchIterationStartedEvent

            self._event_bus.emit(
                ResearchIterationStartedEvent(
                    query=user_input,
                    iteration=1,
                )
            )
        return self._next_step()

    async def aplan(
        self,
        messages: List[Message],
        user_input: Optional[str] = None,
        **kwargs,
    ) -> Union[ToolCallBatch, FinalAnswer]:
        del messages, kwargs
        ctx = self.context
        if user_input is not None:
            plan = await self.query_planner.plan(
                user_input, freshness_required=ctx.freshness_required
            )
            return self._begin_query(user_input, plan)

        if ctx.phase == "finalize":
            return FinalAnswer(text=ctx.answer)
        return self._next_step()

    def plan(
        self,
        messages: List[Message],
        user_input: Optional[str] = None,
        **kwargs,
    ) -> Union[ToolCallBatch, FinalAnswer]:
        """Sync planning; LLM-backed query planning requires aplan."""
        del messages, kwargs
        ctx = self.context
        if user_input is not None:
            plan = self.query_planner.plan_sync(
                user_input, freshness_required=ctx.freshness_required
            )
            return self._begin_query(user_input, plan)

        if ctx.phase == "finalize":
            return FinalAnswer(text=ctx.answer)
        return self._next_step()

    def _emit_budget_exhausted(self) -> None:
        ctx = self.context
        if ctx.stop_reason == "BUDGET_EXHAUSTED":
            return
        ctx.stop_reason = "BUDGET_EXHAUSTED"
        bus = self._event_bus
        if bus is not None:
            from fairlib.core.events import ResearchBudgetExhaustedEvent

            bus.emit(ResearchBudgetExhaustedEvent(stop_reason="BUDGET_EXHAUSTED"))

    def _search_query_budget_hit(self) -> bool:
        return len(self.context.search_queries_run) >= self.max_search_queries

    def _acquire_caps_hit(self) -> bool:
        ctx = self.context
        return (
            len(ctx.acquired_sources) >= self.max_sources
            or ctx.network_requests >= self.max_network_requests
            or ctx.pages_acquired >= self.max_total_pages
        )

    def _advance_after_acquire_batch(self) -> Union[ToolCallBatch, FinalAnswer]:
        """More pending searches first; otherwise retrieve."""
        ctx = self.context
        if self._acquire_caps_hit():
            self._emit_budget_exhausted()
            ctx.phase = "retrieve"
            return self._next_step()
        if ctx.pending_search_queries and not self._search_query_budget_hit():
            ctx.phase = "search"
            return self._next_step()
        ctx.phase = "retrieve"
        return self._next_step()

    def _next_step(self) -> Union[ToolCallBatch, FinalAnswer]:
        ctx = self.context

        if ctx.phase == "search":
            if self._search_query_budget_hit() or self._acquire_caps_hit():
                self._emit_budget_exhausted()
                # Retrieve once if pages are indexed but evidence not yet pulled;
                # if we already retrieved (gap asked for more), finalize.
                if not ctx.evidence and (ctx.acquired_sources or ctx.pages_acquired):
                    ctx.phase = "retrieve"
                    return self._next_step()
                ctx.phase = "finalize"
                return FinalAnswer(text=ctx.answer or "Budget exhausted.")
            if not ctx.pending_search_queries:
                if (
                    ctx.acquire_index < len(ctx.pending_acquire)
                    and not self._acquire_caps_hit()
                ):
                    ctx.phase = "acquire"
                    return self._next_step()
                ctx.phase = "retrieve"
                return self._next_step()
            while ctx.pending_search_queries:
                if ctx.pending_search_queries[0] in ctx.search_queries_run:
                    ctx.pending_search_queries.pop(0)
                    continue
                break
            if not ctx.pending_search_queries:
                return self._next_step()
            query = ctx.pending_search_queries.pop(0)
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
                # Page/network/source caps fall through to retrieve,
                # or to the next pending search when budget still allows.
                if self._acquire_caps_hit():
                    return self._advance_after_acquire_batch()
                item = ctx.pending_acquire[ctx.acquire_index]
                ctx.acquire_index += 1
                domain = domain_from_url(item.url)
                if ctx.domain_counts.get(domain, 0) >= self.max_results_per_domain:
                    continue
                # Thought: scrub for agent-visible text. Acquire input: canonicalize
                # so userinfo/secret query keys are gone but the URL stays parseable
                # (scrub yields https://[REDACTED]@... which fails validate_url_syntax).
                thought_url = scrub_provider_text(item.url)
                fetch_url = canonicalize_url(item.url)
                return ToolCallBatch(
                    thought=Thought(text=f"Acquire: {thought_url}"),
                    actions=(
                        Action(
                            tool_name="research_acquire_ingest",
                            tool_input=ResearchAcquireInput(
                                url=fetch_url,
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
            return self._advance_after_acquire_batch()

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
            if not ctx.stop_reason:
                ctx.stop_reason = "NO_NEW_EVIDENCE"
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
