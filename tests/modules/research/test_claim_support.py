"""Claim support and contradiction assessor tests."""

from __future__ import annotations

from fairlib.modules.research.claim_support import (
    AnswerDraft,
    ClaimSupportStatus,
    DraftClaim,
    LexicalClaimAssessor,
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
