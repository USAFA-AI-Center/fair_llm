"""Research gap detection for iterative deep research."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fairlib.modules.research.evidence_grader import EvidenceGrade, EvidenceItem
from fairlib.modules.research.query_planner import ResearchPlan


class ResearchGapReport(BaseModel):
    evidence_sufficient: bool = False
    supported_questions: list[str] = Field(default_factory=list)
    weak_questions: list[str] = Field(default_factory=list)
    unsupported_questions: list[str] = Field(default_factory=list)
    new_queries: list[str] = Field(default_factory=list)
    stop_reason: str | None = None


class ResearchGapAnalyzer:
    """Decide whether another research iteration is justified."""

    def analyze(
        self,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
        *,
        previous_queries: list[str] | None = None,
    ) -> ResearchGapReport:
        previous_queries = previous_queries or []
        supported: list[str] = []
        weak: list[str] = []
        unsupported: list[str] = []
        for question in plan.required_evidence or plan.sub_questions:
            q_terms = set(question.lower().split())
            relevant = [
                item
                for item in evidence
                if item.grade == EvidenceGrade.RELEVANT
                and any(term in item.text.lower() for term in q_terms if len(term) > 3)
            ]
            partial = [
                item
                for item in evidence
                if item.grade == EvidenceGrade.PARTIALLY_RELEVANT
                and any(term in item.text.lower() for term in q_terms if len(term) > 3)
            ]
            if relevant:
                supported.append(question)
            elif partial:
                weak.append(question)
            else:
                unsupported.append(question)

        new_queries = []
        for question in unsupported + weak:
            candidate = f"{question} primary source evidence"
            if candidate not in previous_queries:
                new_queries.append(candidate)

        sufficient = not unsupported and len(supported) >= max(
            1, len(plan.sub_questions) // 2
        )
        stop_reason = None
        if sufficient:
            stop_reason = "COMPLETED"
        elif not new_queries:
            stop_reason = "NO_NEW_EVIDENCE"

        return ResearchGapReport(
            evidence_sufficient=sufficient,
            supported_questions=supported,
            weak_questions=weak,
            unsupported_questions=unsupported,
            new_queries=new_queries,
            stop_reason=stop_reason,
        )
