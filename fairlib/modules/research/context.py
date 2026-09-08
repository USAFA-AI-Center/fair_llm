"""Shared mutable state for deep research agent workflow."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from fairlib.modules.research.evidence_grader import EvidenceItem
from fairlib.modules.research.federated_search import FederatedSearchResult
from fairlib.modules.research.query_planner import ResearchPlan


@dataclass
class ResearchContext:
    """Session state shared by research tools and the workflow planner."""

    original_query: str = ""
    run_id: str = ""
    freshness_required: bool = False
    plan: ResearchPlan | None = None
    phase: str = "init"
    pending_search_queries: list[str] = field(default_factory=list)
    pending_acquire: list[FederatedSearchResult] = field(default_factory=list)
    acquire_index: int = 0
    search_queries_run: list[str] = field(default_factory=list)
    discovered_sources: list[dict[str, Any]] = field(default_factory=list)
    acquired_sources: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    network_requests: int = 0
    pages_acquired: int = 0
    iteration: int = 0
    # Empty until gap/budget/failure paths set a terminal reason (not COMPLETED).
    stop_reason: str = ""
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    domain_counts: dict[str, int] = field(default_factory=dict)
    last_search_query: str = ""
    coverage: float | None = None
    evidence_matrix: dict[str, dict[str, str]] = field(default_factory=dict)
    unsupported_questions: list[str] = field(default_factory=list)
    weak_questions: list[str] = field(default_factory=list)

    def reset(self) -> None:
        """Clear all session fields to defaults (new user_input / new run)."""
        blank = ResearchContext()
        for item in fields(self):
            setattr(self, item.name, getattr(blank, item.name))
