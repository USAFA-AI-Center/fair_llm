"""Research query decomposition."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message


class ResearchPlan(BaseModel):
    original_query: str
    sub_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    freshness_required: bool = False
    preferred_source_types: list[str] = Field(default_factory=list)


class ResearchQueryPlanner:
    """Decompose a research question into typed sub-questions and search queries."""

    def __init__(self, llm: AbstractChatModel | None = None) -> None:
        self.llm = llm

    async def plan(
        self, query: str, *, freshness_required: bool = False
    ) -> ResearchPlan:
        if self.llm is not None:
            return await self._plan_with_llm(
                query, freshness_required=freshness_required
            )
        return self._plan_heuristic(query, freshness_required=freshness_required)

    def _plan_heuristic(self, query: str, *, freshness_required: bool) -> ResearchPlan:
        base = query.strip()
        sub_questions = [
            f"What is known about: {base}?",
            f"What recent developments exist for: {base}?",
            f"What limitations or open questions remain for: {base}?",
        ]
        search_queries = [
            base,
            f"{base} latest research",
            f"{base} evaluation benchmarks",
        ]
        return ResearchPlan(
            original_query=base,
            sub_questions=sub_questions,
            search_queries=search_queries,
            required_evidence=sub_questions,
            freshness_required=freshness_required,
            preferred_source_types=["primary", "official", "academic"],
        )

    async def _plan_with_llm(
        self, query: str, *, freshness_required: bool
    ) -> ResearchPlan:
        prompt = (
            "Return JSON with keys sub_questions, search_queries, required_evidence, "
            "preferred_source_types for this research question:\n"
            f"{query}"
        )
        response = await self.llm.ainvoke([Message(role="user", content=prompt)])
        content = response.content or ""
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return self._plan_heuristic(query, freshness_required=freshness_required)
        try:
            data: dict[str, Any] = json.loads(match.group(0))
        except (json.JSONDecodeError, AttributeError):
            return self._plan_heuristic(query, freshness_required=freshness_required)
        return ResearchPlan(
            original_query=query,
            sub_questions=list(data.get("sub_questions") or []),
            search_queries=list(data.get("search_queries") or [query]),
            required_evidence=list(data.get("required_evidence") or []),
            freshness_required=freshness_required,
            preferred_source_types=list(data.get("preferred_source_types") or []),
        )
