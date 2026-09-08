"""Research query decomposition."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.message import Message


def _json_flag(value: object, default: bool) -> bool:
    """JSON booleans stay bool; the string 'false' is not True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no", ""):
            return False
    return default


class ResearchPlan(BaseModel):
    original_query: str
    sub_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    freshness_required: bool = False
    preferred_source_types: list[str] = Field(default_factory=list)
    primary_source_required: bool = False
    academic_required: bool = False
    exact_identifier_query: bool = False
    temporal_range: str | None = None


def _coerce_str_list(value: Any, fallback: list[str]) -> list[str]:
    """Coerce LLM JSON list fields without character-splitting strings."""
    if value is None or value == "" or value == []:
        return list(fallback)
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return list(fallback)


class ResearchQueryPlanner:
    """Decompose a research question into typed sub-questions and search queries."""

    def __init__(self, llm: AbstractChatModel | None = None) -> None:
        self.llm = llm

    def plan_sync(
        self, query: str, *, freshness_required: bool = False
    ) -> ResearchPlan:
        """Heuristic-only sync plan; LLM-backed planning requires await plan()."""
        if self.llm is not None:
            raise ConfigurationError(
                "LLM-backed ResearchQueryPlanner.plan_sync is not supported; "
                "use await plan()"
            )
        return self._plan_heuristic(query, freshness_required=freshness_required)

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
        lower = base.lower()
        exact = bool(
            re.search(
                r"\b(cve-\d{4}-\d+|rfc\s*\d+|cwe-\d+|doi:|arxiv:\d+|t\d{4})\b",
                lower,
            )
        )
        academic = any(
            t in lower for t in ("paper", "arxiv", "study", "benchmark", "survey")
        )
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
        preferred = ["primary", "official", "academic"]
        if exact:
            preferred = ["reference", "official", "primary"]
        return ResearchPlan(
            original_query=base,
            sub_questions=sub_questions,
            search_queries=search_queries,
            required_evidence=sub_questions,
            freshness_required=freshness_required
            or any(t in lower for t in ("latest", "2024", "2025", "2026", "current")),
            preferred_source_types=preferred,
            primary_source_required=exact or "official" in lower,
            academic_required=academic,
            exact_identifier_query=exact,
        )

    async def _plan_with_llm(
        self, query: str, *, freshness_required: bool
    ) -> ResearchPlan:
        prompt = (
            "Return JSON with keys sub_questions, search_queries, required_evidence, "
            "preferred_source_types, freshness_required, primary_source_required, "
            "academic_required, exact_identifier_query for this research question:\n"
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
        heuristic = self._plan_heuristic(query, freshness_required=freshness_required)
        try:
            return ResearchPlan(
                original_query=query,
                sub_questions=_coerce_str_list(
                    data.get("sub_questions"), heuristic.sub_questions
                ),
                search_queries=_coerce_str_list(
                    data.get("search_queries"), heuristic.search_queries
                ),
                required_evidence=_coerce_str_list(
                    data.get("required_evidence"), heuristic.required_evidence
                ),
                freshness_required=_json_flag(
                    data.get("freshness_required", freshness_required),
                    freshness_required,
                ),
                preferred_source_types=_coerce_str_list(
                    data.get("preferred_source_types"),
                    heuristic.preferred_source_types,
                ),
                primary_source_required=_json_flag(
                    data.get(
                        "primary_source_required", heuristic.primary_source_required
                    ),
                    heuristic.primary_source_required,
                ),
                academic_required=_json_flag(
                    data.get("academic_required", heuristic.academic_required),
                    heuristic.academic_required,
                ),
                exact_identifier_query=_json_flag(
                    data.get(
                        "exact_identifier_query", heuristic.exact_identifier_query
                    ),
                    heuristic.exact_identifier_query,
                ),
                temporal_range=data.get("temporal_range"),
            )
        except (TypeError, ValueError):
            return heuristic
