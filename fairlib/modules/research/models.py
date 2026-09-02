"""Pydantic models for deep research reports."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fairlib.modules.research.claim_support import AnswerDraft, ResearchClaim
from fairlib.modules.research.evidence_grader import EvidenceItem
from fairlib.modules.research.query_planner import ResearchPlan


class ResearchState(BaseModel):
    original_query: str
    plan: ResearchPlan | None = None
    search_queries_run: list[str] = Field(default_factory=list)
    discovered_sources: list[dict] = Field(default_factory=list)
    acquired_sources: list[dict] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    supported_claims: list[ResearchClaim] = Field(default_factory=list)
    unsupported_claims: list[ResearchClaim] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    iteration: int = 0
    network_requests: int = 0
    coverage_history: list[float] = Field(default_factory=list)
    evidence_matrix: dict[str, dict[str, str]] = Field(default_factory=dict)


class DeepResearchReport(BaseModel):
    query: str
    iterations: int = 0
    search_queries_run: list[str] = Field(default_factory=list)
    sources_discovered: int = 0
    sources_acquired: int = 0
    sources_used: int = 0
    evidence_items: int = 0
    supported_claims: int = 0
    partially_supported_claims: int = 0
    unsupported_claims: int = 0
    contradictions: int = 0
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    stop_reason: str = "COMPLETED"
    draft: AnswerDraft | None = None
    citation_fabrication_rate: float = 0.0
