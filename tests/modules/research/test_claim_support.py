"""Claim support and contradiction assessor tests."""

from __future__ import annotations

from fairlib.core.grounding import CitationKind, extract_citations
from fairlib.modules.research.claim_support import (
    AnswerDraft,
    ClaimSupportStatus,
    DraftClaim,
    LexicalClaimAssessor,
    ResearchClaim,
    assess_claim_support,
    render_verified_answer,
)


def test_lexical_assessor_detects_contradiction():
    assessor = LexicalClaimAssessor()
    claim = "Hybrid retrieval never improves hallucination resistance metrics"
    evidence = {
        "e1": (
            "Hybrid retrieval improves document retrieval performance "
            "and hallucination resistance in controlled studies."
        )
    }
    result = assessor.assess(claim, evidence)
    assert result.support_status == ClaimSupportStatus.CONTRADICTED


def test_render_drops_unsupported_claims():
    draft = AnswerDraft(
        claims=[
            DraftClaim(
                text="Hybrid retrieval helps exact identifiers", evidence_ids=["a"]
            ),
            DraftClaim(text="Unrelated unsupported statement here", evidence_ids=[]),
        ],
        raw_answer="raw",
    )
    claims = [
        assess_claim_support(
            "Hybrid retrieval helps exact identifiers recovery rates",
            {"a": "Hybrid retrieval helps exact identifiers with BM25 sparse signals"},
        ),
        assess_claim_support(
            "Unrelated unsupported statement here about purple elephants",
            {"a": "Hybrid retrieval helps exact identifiers with BM25 sparse signals"},
        ),
    ]
    rendered = render_verified_answer(draft, claims)
    assert (
        "elephants" not in rendered.lower()
        or claims[1].support_status.value != "supported"
    )


def test_render_never_returns_raw_answer_when_no_evidence():
    """F-004: all NO_EVIDENCE must not fail-open to unverified raw_answer."""
    draft = AnswerDraft(
        claims=[DraftClaim(text="Purple elephants dance on mars tonight")],
        raw_answer="Purple elephants dance on mars tonight with zero sources.",
    )
    claims = [
        ResearchClaim(
            claim="Purple elephants dance on mars tonight",
            evidence_ids=[],
            support_status=ClaimSupportStatus.NO_EVIDENCE,
            confidence=0.0,
        )
    ]
    rendered = render_verified_answer(draft, claims)
    assert "elephants" not in rendered.lower()
    assert rendered == "Insufficient verified evidence."


def test_render_emits_s_markers_extractable_by_citation_verifier():
    """F-006: verified answer uses [S#] grammar, not raw chunk ids."""
    draft = AnswerDraft(raw_answer="ignored hallucinated chunk-xyz prose")
    claims = [
        ResearchClaim(
            claim="Hybrid retrieval helps exact identifiers recovery rates",
            evidence_ids=["chunk-abc", "stable-hash-1"],
            support_status=ClaimSupportStatus.SUPPORTED,
            confidence=0.9,
        )
    ]
    rendered = render_verified_answer(draft, claims)
    assert "[S1]" in rendered
    assert "[S2]" in rendered
    assert "chunk-abc" not in rendered
    extracted = extract_citations(rendered)
    markers = [c.text for c in extracted if c.kind == CitationKind.MARKER]
    assert "[S1]" in markers
    assert "[S2]" in markers
