"""Research gap detection for iterative deep research."""

from __future__ import annotations

from pydantic import BaseModel, Field

from fairlib.modules.memory.sparse_encoder import tokenize
from fairlib.modules.research.claim_support import (
    NEGATION_RE,
    _content_terms_overlap,
    _hard_negation_on_overlap_window,
    _negation_on_overlap_window,
    term_in_text,
)
from fairlib.modules.research.evidence_grader import EvidenceGrade, EvidenceItem
from fairlib.modules.research.query_planner import ResearchPlan


class ResearchGapReport(BaseModel):
    evidence_sufficient: bool = False
    supported_questions: list[str] = Field(default_factory=list)
    weak_questions: list[str] = Field(default_factory=list)
    unsupported_questions: list[str] = Field(default_factory=list)
    contradicted_questions: list[str] = Field(default_factory=list)
    new_queries: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    coverage: float = 0.0
    evidence_matrix: dict[str, dict[str, str]] = Field(default_factory=dict)
    marginal_gain: float = 0.0


class ResearchGapAnalyzer:
    """Decide whether another research iteration is justified."""

    def __init__(self, *, min_marginal_gain: float = 0.05) -> None:
        self.min_marginal_gain = min_marginal_gain

    def analyze(
        self,
        plan: ResearchPlan,
        evidence: list[EvidenceItem],
        *,
        previous_queries: list[str] | None = None,
        previous_coverage: float | None = None,
    ) -> ResearchGapReport:
        previous_queries = previous_queries or []
        supported: list[str] = []
        weak: list[str] = []
        unsupported: list[str] = []
        contradicted: list[str] = []
        matrix: dict[str, dict[str, str]] = {}

        questions = plan.required_evidence or plan.sub_questions
        for question in questions:
            q_terms = [t for t in tokenize(question) if len(t) > 3]
            row: dict[str, str] = {}
            support_hits = 0
            partial_hits = 0
            contradict_hits = 0
            for item in evidence:
                cell = self._cell(question, q_terms, item)
                row[item.chunk_id or item.source_url] = cell
                if cell == "support":
                    support_hits += 1
                elif cell == "partial":
                    partial_hits += 1
                elif cell == "contradict":
                    contradict_hits += 1
            matrix[question] = row
            # Any contradiction blocks support / COMPLETED (assessor conservatism).
            if contradict_hits > 0:
                contradicted.append(question)
            elif support_hits:
                supported.append(question)
            elif partial_hits:
                weak.append(question)
            else:
                unsupported.append(question)

        new_queries = []
        for question in unsupported + weak + contradicted:
            missing = _missing_focus(question, evidence)
            candidate = f"{question} {missing}".strip()
            if candidate not in previous_queries:
                new_queries.append(candidate)

        total_q = max(1, len(questions))
        coverage = (len(supported) + 0.5 * len(weak)) / total_q
        prev = previous_coverage if previous_coverage is not None else 0.0
        marginal = coverage - prev

        # weak/partial questions block COMPLETED (no weak majority).
        sufficient = (
            not unsupported
            and not contradicted
            and not weak
            and len(supported) >= max(1, len(questions) // 2)
        )
        stop_reason = None
        if sufficient:
            stop_reason = "COMPLETED"
        elif previous_coverage is not None and marginal < self.min_marginal_gain:
            stop_reason = "NO_NEW_EVIDENCE"
        elif not new_queries:
            stop_reason = "NO_NEW_EVIDENCE"

        return ResearchGapReport(
            evidence_sufficient=sufficient,
            supported_questions=supported,
            weak_questions=weak,
            unsupported_questions=unsupported,
            contradicted_questions=contradicted,
            new_queries=new_queries,
            stop_reason=stop_reason,
            coverage=coverage,
            evidence_matrix=matrix,
            marginal_gain=marginal,
        )

    def _cell(self, question: str, q_terms: list[str], item: EvidenceItem) -> str:
        text = item.text.lower()
        terms = q_terms or [t for t in tokenize(question) if len(t) > 2]
        if not terms:
            return "unknown"
        overlap = sum(1 for term in terms if term_in_text(term, text))
        if overlap == 0:
            return "unknown"
        q_neg = bool(NEGATION_RE.search(question.lower()))
        e_neg = _negation_on_overlap_window(terms, text)
        if q_neg != e_neg and overlap >= 2 and _content_terms_overlap(terms, text):
            # Align with LexicalClaimAssessor: bare "no" vs affirmative query
            # is not a hard contradiction (false marketing negations).
            if q_neg and not e_neg:
                return "contradict"
            if _hard_negation_on_overlap_window(terms, text):
                return "contradict"
            return "partial"
        # no RELEVANT+overlap>=1 shortcut (interrogatives falsely support).
        if overlap >= max(2, len(terms) // 3):
            return "support"
        if overlap >= 1 or item.grade == EvidenceGrade.PARTIALLY_RELEVANT:
            return "partial"
        return "unknown"


def _missing_focus(question: str, evidence: list[EvidenceItem]) -> str:
    """Build a targeted follow-up fragment from uncovered query terms."""
    terms = [t for t in tokenize(question) if len(t) > 3]
    covered = set()
    for item in evidence:
        lower = item.text.lower()
        for term in terms:
            if term in lower:
                covered.add(term)
    missing = [t for t in terms if t not in covered]
    if missing:
        return " ".join(missing[:6]) + " quantitative evidence"
    return "primary source comparative experiment"
