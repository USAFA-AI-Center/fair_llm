"""Claim-level support tracking for research synthesis."""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from enum import Enum

from pydantic import BaseModel, Field

from fairlib.core.errors import PlannerParseError
from fairlib.core.grounding import escape_grounding_delimiters
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.log import get_logger
from fairlib.core.message import Message
from fairlib.core.text_hygiene import collapse_untrusted_text, strip_invisible_text

_NEGATION = re.compile(
    r"\b(not|never|no|cannot|can't|doesn't|don't|without|false|incorrect|refute[sd]?)\b",
    re.IGNORECASE,
)
logger = get_logger(__name__)
_PARSE_ERRORS = (
    PlannerParseError,
    TypeError,
    KeyError,
    json.JSONDecodeError,
    ValueError,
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


class EvidenceConflict(BaseModel):
    claim: str
    supporting_sources: list[str] = Field(default_factory=list)
    contradicting_sources: list[str] = Field(default_factory=list)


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
    ) -> ResearchClaim:
        raise NotImplementedError

    async def aassess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
    ) -> ResearchClaim:
        return self.assess(claim, evidence_texts, preferred_ids=preferred_ids)


class LexicalClaimAssessor(AbstractClaimAssessor):
    """Offline assessor: token overlap plus simple negation contradiction."""

    def assess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
    ) -> ResearchClaim:
        claim_lower = claim.lower()
        claim_terms = [t for t in claim_lower.split() if len(t) > 3]
        claim_neg = bool(_NEGATION.search(claim_lower))
        matched: list[str] = []
        contradicted: list[str] = []
        preferred = set(preferred_ids or [])
        ordered = list(preferred) + [
            cid for cid in evidence_texts if cid not in preferred
        ]
        for chunk_id in ordered:
            text = evidence_texts.get(chunk_id) or ""
            text_lower = text.lower()
            overlap = sum(1 for term in claim_terms if term in text_lower)
            if overlap < 2:
                continue
            ev_neg = bool(_NEGATION.search(text_lower))
            if claim_neg != ev_neg and _content_terms_overlap(claim_terms, text_lower):
                contradicted.append(chunk_id)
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
            return ResearchClaim(
                claim=claim,
                evidence_ids=matched + contradicted,
                support_status=ClaimSupportStatus.CONTRADICTED,
                confidence=0.6,
            )
        if len(matched) >= 2:
            return ResearchClaim(
                claim=claim,
                evidence_ids=matched,
                support_status=ClaimSupportStatus.SUPPORTED,
                confidence=0.9,
            )
        if len(matched) == 1:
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


class LlmClaimAssessor(AbstractClaimAssessor):
    """LLM structured entailment / contradiction / unknown.

    Prefer aassess from async runners. Sync assess still calls llm.invoke
    and is for offline/sync callers only.
    """

    def __init__(
        self,
        llm: AbstractChatModel,
        *,
        fallback: AbstractClaimAssessor | None = None,
    ) -> None:
        self._llm = llm
        self._fallback = fallback or LexicalClaimAssessor()

    def assess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
    ) -> ResearchClaim:
        if not evidence_texts:
            return ResearchClaim(claim=claim)
        try:
            response = self._llm.invoke(
                [Message(role="user", content=self._prompt(claim, evidence_texts))]
            )
            return self._parse(claim, evidence_texts, (response.content or "").strip())
        except _PARSE_ERRORS:
            logger.warning(
                "Claim assessor parse failed; downgrading to lexical assessor"
            )
            return self._fallback.assess(
                claim, evidence_texts, preferred_ids=preferred_ids
            )

    async def aassess(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        *,
        preferred_ids: list[str] | None = None,
    ) -> ResearchClaim:
        if not evidence_texts:
            return ResearchClaim(claim=claim)
        try:
            response = await self._llm.ainvoke(
                [Message(role="user", content=self._prompt(claim, evidence_texts))]
            )
            return self._parse(claim, evidence_texts, (response.content or "").strip())
        except _PARSE_ERRORS:
            logger.warning(
                "Claim assessor parse failed; downgrading to lexical assessor"
            )
            return await self._fallback.aassess(
                claim, evidence_texts, preferred_ids=preferred_ids
            )

    def _prompt(self, claim: str, evidence_texts: dict[str, str]) -> str:
        snippets = []
        for cid, text in list(evidence_texts.items())[:8]:
            clean = escape_grounding_delimiters(
                collapse_untrusted_text(strip_invisible_text(text[:400]), max_chars=400)
            )
            safe_cid = escape_grounding_delimiters(
                collapse_untrusted_text(strip_invisible_text(str(cid)), max_chars=80)
            )
            snippets.append(f"[{safe_cid}] {clean}")
        body = "\n".join(snippets)
        clean_claim = escape_grounding_delimiters(
            collapse_untrusted_text(strip_invisible_text(claim), max_chars=500)
        )
        return (
            "Classify the claim against the evidence. Reply with JSON only:\n"
            '{"status":"supported|partially_supported|contradicted|no_evidence",'
            '"evidence_ids":["id"],"confidence":0.0}\n'
            f"Claim: {clean_claim}\n"
            f"BEGIN_GROUNDED_SOURCES\n{body}\nEND_GROUNDED_SOURCES"
        )

    def _parse(
        self,
        claim: str,
        evidence_texts: dict[str, str],
        raw: str,
    ) -> ResearchClaim:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise PlannerParseError(
                "claim assessor response contained no JSON object",
                raw_output=raw,
            )
        payload = json.loads(raw[start : end + 1])
        status = ClaimSupportStatus(str(payload.get("status") or "no_evidence").lower())
        # Never trust forged IDs - only keys present in the evidence map.
        allowed = set(evidence_texts)
        ids = [str(x) for x in (payload.get("evidence_ids") or []) if str(x) in allowed]
        conf = float(payload.get("confidence") or 0.0)
        if not math.isfinite(conf):
            conf = 0.0
        if (
            status
            in (
                ClaimSupportStatus.SUPPORTED,
                ClaimSupportStatus.PARTIALLY_SUPPORTED,
            )
            and not ids
        ):
            status = ClaimSupportStatus.NO_EVIDENCE
            conf = 0.0
        return ResearchClaim(
            claim=claim,
            evidence_ids=ids,
            support_status=status,
            confidence=max(0.0, min(1.0, conf)),
        )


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
    *,
    assessor: AbstractClaimAssessor | None = None,
    preferred_ids: list[str] | None = None,
) -> ResearchClaim:
    active = assessor or LexicalClaimAssessor()
    return active.assess(claim, evidence_texts, preferred_ids=preferred_ids)


async def aassess_claim_support(
    claim: str,
    evidence_texts: dict[str, str],
    *,
    assessor: AbstractClaimAssessor | None = None,
    preferred_ids: list[str] | None = None,
) -> ResearchClaim:
    active = assessor or LexicalClaimAssessor()
    return await active.aassess(claim, evidence_texts, preferred_ids=preferred_ids)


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
                + "\n".join(f"- {c.claim}" for c in contradicted[:5])
            )
        return "Insufficient verified evidence."
    id_to_marker = evidence_citation_markers(claims)
    lines = []
    for claim in kept:
        markers = " ".join(
            id_to_marker[eid] for eid in claim.evidence_ids[:3] if eid in id_to_marker
        )
        lines.append(f"{claim.claim}. {markers}".strip())
    return "\n".join(lines)


def _content_terms_overlap(claim_terms: list[str], text_lower: str) -> bool:
    content = [t for t in claim_terms if t not in {"that", "this", "with", "from"}]
    return sum(1 for t in content if t in text_lower) >= 2
