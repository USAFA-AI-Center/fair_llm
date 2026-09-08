"""Evidence relevance grading for research loops."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from fairlib.modules.research.claim_support import term_in_text


class EvidenceGrade(str, Enum):
    RELEVANT = "relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    IRRELEVANT = "irrelevant"


class EvidenceItem(BaseModel):
    text: str
    source_url: str
    source_title: str = ""
    relevance_score: float = 0.0
    source_quality_score: float = 0.0
    supports_question: bool = False
    retrieved_by: list[str] = Field(default_factory=list)
    chunk_id: str = ""
    grade: EvidenceGrade = EvidenceGrade.IRRELEVANT


class EvidenceGrader:
    """Deterministic evidence grading without LLM-only scores."""

    def grade(self, item: EvidenceItem, *, questions: list[str]) -> EvidenceItem:
        text = item.text.lower()
        hits = 0
        for question in questions:
            terms = [
                t
                for t in (
                    raw.strip("?.!,;:\"'()[]") for raw in question.lower().split()
                )
                if len(t) > 3
            ]
            if not terms:
                continue
            overlap = sum(1 for term in terms if term_in_text(term, text))
            if overlap >= max(1, len(terms) // 3):
                hits += 1
        if hits >= 2:
            grade = EvidenceGrade.RELEVANT
        elif hits == 1:
            grade = EvidenceGrade.PARTIALLY_RELEVANT
        else:
            grade = EvidenceGrade.IRRELEVANT
        relevance = (
            item.relevance_score + float(hits) * 2.0 + item.source_quality_score * 0.1
        )
        return item.model_copy(
            update={
                "grade": grade,
                "relevance_score": relevance,
                "supports_question": grade != EvidenceGrade.IRRELEVANT,
            }
        )
