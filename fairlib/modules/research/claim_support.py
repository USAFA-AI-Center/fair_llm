"""Claim-level support tracking for research synthesis."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from enum import Enum

from pydantic import BaseModel, Field

NEGATION_RE = re.compile(
    r"\b(not|never|no|cannot|can't|doesn't|don't|isn't|wasn't|weren't|"
    r"hasn't|haven't|hadn't|won't|wouldn't|shouldn't|couldn't|aren't|"
    r"without|false|incorrect|refute[sd]?)\b",
    re.IGNORECASE,
)
# Bare "no" / "without" are often non-denials ("ensures that no X", "without
# sacrificing Y"). Stronger cues stay hard contradictions. "not only" is
# masked before matching so the embedded "not" does not fire.
_HARD_NEGATION_RE = re.compile(
    r"\b(not|never|cannot|can't|doesn't|don't|isn't|wasn't|weren't|"
    r"hasn't|haven't|hadn't|won't|wouldn't|shouldn't|couldn't|aren't|"
    r"false|incorrect|refute[sd]?)\b",
    re.IGNORECASE,
)
_NON_DENIAL_NEGATION_RE = re.compile(r"\bnot\s+only\b", re.IGNORECASE)
# Residual synthesis markers; strip before assess/render so they cannot leak.
# Grounding may emit lists/ranges/spaced forms: [S1, S2], [ S1 ], [S1-S3].
_CITATION_MARKER_RE = re.compile(
    r"\[\s*S-?\d+(?:\s*[,–-]\s*S-?\d+)*\s*\]",
    re.IGNORECASE,
)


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


class DraftClaim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    claims: list[DraftClaim] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    raw_answer: str = ""


class AbstractClaimAssessor(ABC):
    @abstractmethod
    def assess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
        evidence_urls: dict[str, str] | None = None,
    ) -> ResearchClaim:
        raise NotImplementedError

    async def aassess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
        evidence_urls: dict[str, str] | None = None,
    ) -> ResearchClaim:
        return self.assess(
            claim,
            evidence_texts,
            preferred_ids=preferred_ids,
            evidence_urls=evidence_urls,
        )


class LexicalClaimAssessor(AbstractClaimAssessor):
    """Offline assessor: token overlap plus simple negation contradiction."""

    def assess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
        evidence_urls: dict[str, str] | None = None,
    ) -> ResearchClaim:
        claim_lower = claim.lower()
        claim_terms = [t for t in claim_lower.split() if len(t) > 3]
        claim_neg = bool(NEGATION_RE.search(claim_lower))
        matched: list[str] = []
        contradicted: list[str] = []
        ambiguous: list[str] = []
        preferred = set(preferred_ids or [])
        ordered = list(preferred) + [
            cid for cid in evidence_texts if cid not in preferred
        ]
        for chunk_id in ordered:
            text = evidence_texts.get(chunk_id) or ""
            text_lower = text.lower()
            overlap = sum(1 for term in claim_terms if term_in_text(term, text_lower))
            if overlap < 2:
                continue
            # Polarity only on windows that share claim content terms; an
            # unrelated "does not" elsewhere in the document is not a conflict.
            ev_neg = _negation_on_overlap_window(claim_terms, text_lower)
            if claim_neg != ev_neg and _content_terms_overlap(claim_terms, text_lower):
                # Claim denies while evidence affirms: hard contradiction.
                # Affirmative claim vs evidence with only bare "no" is ambiguous
                # (marketing "ensures that no X is left behind"). Stronger
                # evidence negation (not/never/doesn't/...) stays hard.
                if claim_neg and not ev_neg:
                    contradicted.append(chunk_id)
                elif _hard_negation_on_overlap_window(claim_terms, text_lower):
                    contradicted.append(chunk_id)
                else:
                    ambiguous.append(chunk_id)
            else:
                matched.append(chunk_id)
        if contradicted and not matched:
            return ResearchClaim(
                claim=claim,
                evidence_ids=contradicted,
                support_status=ClaimSupportStatus.CONTRADICTED,
                confidence=0.7,
            )
        if contradicted and matched:
            # Contradiction must clear a bar comparable to SUPPORTED (two
            # independent URLs, or a strict majority of polarity-classed
            # chunks) before overriding corroboration.
            c_urls = {(evidence_urls or {}).get(cid) or "" for cid in contradicted}
            c_urls.discard("")
            if len(c_urls) >= 2 or len(contradicted) > len(matched):
                return ResearchClaim(
                    claim=claim,
                    evidence_ids=matched + contradicted,
                    support_status=ClaimSupportStatus.CONTRADICTED,
                    confidence=0.6,
                )
            # Weak dissent: fall through and grade on corroborating chunks.
        if not matched and ambiguous:
            return ResearchClaim(
                claim=claim,
                evidence_ids=ambiguous,
                support_status=ClaimSupportStatus.PARTIALLY_SUPPORTED,
                confidence=0.4,
            )
        if matched:
            urls = {(evidence_urls or {}).get(chunk_id) or "" for chunk_id in matched}
            urls.discard("")
            bodies = {
                re.sub(
                    r"\s+", " ", (evidence_texts.get(chunk_id) or "").strip().lower()
                )
                for chunk_id in matched
            }
            bodies.discard("")
            if len(urls) >= 2 and len(bodies) >= 2:
                return ResearchClaim(
                    claim=claim,
                    evidence_ids=matched,
                    support_status=ClaimSupportStatus.SUPPORTED,
                    confidence=0.8,
                )
            return ResearchClaim(
                claim=claim,
                evidence_ids=matched,
                support_status=ClaimSupportStatus.PARTIALLY_SUPPORTED,
                confidence=0.5,
            )
        return ResearchClaim(
            claim=claim,
            evidence_ids=[],
            support_status=ClaimSupportStatus.NO_EVIDENCE,
            confidence=0.0,
        )


def strip_citation_markers(text: str) -> str:
    """Remove residual [S#] / [S-#] markers from claim or answer text."""
    cleaned = _CITATION_MARKER_RE.sub("", text)
    # Drop empty paren groups left by "([S1])" / "([S1], [S2])".
    cleaned = re.sub(r"\(\s*(?:,\s*)*\)", "", cleaned)
    # Drop space left before terminal punctuation ("recall [S2]." -> "recall .").
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_claims_from_text(text: str) -> list[str]:
    """Split synthesis into atomic claim sentences."""
    parts = []
    for chunk in text.replace("\n", " ").split("."):
        sentence = strip_citation_markers(chunk.strip())
        if len(sentence.split()) >= 4:
            parts.append(sentence)
    return parts


def assess_claim_support(
    claim: str,
    evidence_texts: dict[str, str],
    *,
    assessor: AbstractClaimAssessor | None = None,
    preferred_ids: list[str] | None = None,
    evidence_urls: dict[str, str] | None = None,
) -> ResearchClaim:
    active = assessor or LexicalClaimAssessor()
    return active.assess(
        claim,
        evidence_texts,
        preferred_ids=preferred_ids,
        evidence_urls=evidence_urls,
    )


async def aassess_claim_support(
    claim: str,
    evidence_texts: dict[str, str],
    *,
    assessor: AbstractClaimAssessor | None = None,
    preferred_ids: list[str] | None = None,
    evidence_urls: dict[str, str] | None = None,
) -> ResearchClaim:
    active = assessor or LexicalClaimAssessor()
    return await active.aassess(
        claim,
        evidence_texts,
        preferred_ids=preferred_ids,
        evidence_urls=evidence_urls,
    )


def drop_ungrounded_evidence_ids(
    claims: list[ResearchClaim],
    evidence_keys: set[str] | dict[str, object],
) -> None:
    """In-place: drop IDs absent from evidence; downgrade empty supported claims.

    Keeps CitationVerifier docs aligned with [S#] markers (no empty-doc skip
    while the answer still cites fabricated IDs).
    """
    keys = (
        evidence_keys
        if isinstance(evidence_keys, (set, frozenset))
        else set(evidence_keys)
    )
    grounded = (
        ClaimSupportStatus.SUPPORTED,
        ClaimSupportStatus.PARTIALLY_SUPPORTED,
        ClaimSupportStatus.CONTRADICTED,
    )
    for claim in claims:
        claim.evidence_ids = [eid for eid in claim.evidence_ids if eid in keys]
        if claim.support_status in grounded and not claim.evidence_ids:
            claim.support_status = ClaimSupportStatus.NO_EVIDENCE
            claim.confidence = 0.0


def evidence_citation_markers(claims: list[ResearchClaim]) -> dict[str, str]:
    """Map kept-claim evidence_ids to [S1]..[Sn] (CitationVerifier grammar)."""
    markers: dict[str, str] = {}
    kept = (
        ClaimSupportStatus.SUPPORTED,
        ClaimSupportStatus.PARTIALLY_SUPPORTED,
    )
    for claim in claims:
        if claim.support_status not in kept:
            continue
        for eid in claim.evidence_ids:
            if eid and eid not in markers:
                markers[eid] = f"[S{len(markers) + 1}]"
    return markers


def render_verified_answer(
    draft: AnswerDraft,
    claims: list[ResearchClaim],
) -> str:
    """Render final answer from verified claims only (drop unsupported)."""
    # Never fail-open to draft.raw_answer (unverified LLM text).
    _ = draft
    kept = [
        c
        for c in claims
        if c.support_status
        in (
            ClaimSupportStatus.SUPPORTED,
            ClaimSupportStatus.PARTIALLY_SUPPORTED,
        )
    ]
    if not kept:
        contradicted = [
            c for c in claims if c.support_status == ClaimSupportStatus.CONTRADICTED
        ]
        if contradicted:
            return (
                "Evidence contradicts key claims; no verified answer is available.\n"
                + "\n".join(
                    f"- {strip_citation_markers(c.claim)}" for c in contradicted[:5]
                )
            )
        return "Insufficient verified evidence."
    id_to_marker = evidence_citation_markers(claims)
    lines = []
    for claim in kept:
        markers = " ".join(
            id_to_marker[eid] for eid in claim.evidence_ids[:3] if eid in id_to_marker
        )
        claim_text = strip_citation_markers(claim.claim)
        lines.append(f"{claim_text}. {markers}".strip())
    return "\n".join(lines)


def term_in_text(term: str, text_lower: str) -> bool:
    return bool(re.search(rf"\b{re.escape(term)}\b", text_lower))


def _content_terms_overlap(claim_terms: list[str], text_lower: str) -> bool:
    content = [t for t in claim_terms if t not in {"that", "this", "with", "from"}]
    return sum(1 for t in content if term_in_text(t, text_lower)) >= 2


def _negation_on_overlap_window(claim_terms: list[str], text_lower: str) -> bool:
    """True when a sentence/window with >=2 claim content terms also negates."""
    return _negation_on_overlap_window_with(claim_terms, text_lower, NEGATION_RE)


def _hard_negation_on_overlap_window(claim_terms: list[str], text_lower: str) -> bool:
    """Like _negation_on_overlap_window but ignores bare 'no'."""
    return _negation_on_overlap_window_with(claim_terms, text_lower, _HARD_NEGATION_RE)


def _negation_on_overlap_window_with(
    claim_terms: list[str], text_lower: str, pattern: re.Pattern[str]
) -> bool:
    content = [t for t in claim_terms if t not in {"that", "this", "with", "from"}]
    for window in re.split(r"[.!?;:\n]+", text_lower):
        window = window.strip()
        if not window:
            continue
        if sum(1 for t in content if term_in_text(t, window)) < 2:
            continue
        masked = _NON_DENIAL_NEGATION_RE.sub(" ", window)
        if pattern.search(masked):
            return True
    return False
