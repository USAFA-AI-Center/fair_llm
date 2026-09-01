"""Claim-level support tracking for research synthesis."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ClaimSupportStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    NO_EVIDENCE = "no_evidence"


class ResearchClaim(BaseModel):
    claim: str
    evidence_ids: list[str] = Field(default_factory=list)
    support_status: ClaimSupportStatus = ClaimSupportStatus.NO_EVIDENCE
    confidence: float = 0.0


class EvidenceConflict(BaseModel):
    claim: str
    supporting_sources: list[str] = Field(default_factory=list)
    contradicting_sources: list[str] = Field(default_factory=list)


def extract_claims_from_text(text: str) -> list[str]:
    """Split synthesis into atomic claim sentences."""
    parts = []
    for chunk in text.replace("\n", " ").split("."):
        sentence = chunk.strip()
        if len(sentence.split()) >= 4:
            parts.append(sentence)
    return parts


def assess_claim_support(
    claim: str,
    evidence_texts: dict[str, str],
) -> ResearchClaim:
    claim_lower = claim.lower()
    matched: list[str] = []
    for chunk_id, text in evidence_texts.items():
        overlap = sum(
            1 for term in claim_lower.split() if len(term) > 3 and term in text.lower()
        )
        if overlap >= 2:
            matched.append(chunk_id)
    if len(matched) >= 2:
        status = ClaimSupportStatus.SUPPORTED
        confidence = 0.9
    elif len(matched) == 1:
        status = ClaimSupportStatus.PARTIALLY_SUPPORTED
        confidence = 0.5
    else:
        status = ClaimSupportStatus.NO_EVIDENCE
        confidence = 0.0
    return ResearchClaim(
        claim=claim,
        evidence_ids=matched,
        support_status=status,
        confidence=confidence,
    )
