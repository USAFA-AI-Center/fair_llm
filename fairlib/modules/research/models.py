"""Pydantic models for deep research reports."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fairlib.modules.research.claim_support import AnswerDraft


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
    citation_fabrication_rate: float | None = None
