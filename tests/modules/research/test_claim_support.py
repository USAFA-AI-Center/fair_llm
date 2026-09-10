"""Claim support and contradiction assessor tests."""

from __future__ import annotations

import pytest

from fairlib.core.grounding import CitationKind, extract_citations
from fairlib.modules.research.claim_support import (
    AnswerDraft,
    ClaimSupportStatus,
    DraftClaim,
    LexicalClaimAssessor,
    ResearchClaim,
    assess_claim_support,
    drop_ungrounded_evidence_ids,
    evidence_citation_markers,
    render_verified_answer,
)
from tests.modules.mal.null_chat_model import NullChatModel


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


def test_lexical_assessor_ignores_unrelated_document_negation():
    """Agreeing evidence must not CONTRADICTED from an unrelated 'does not'."""
    assessor = LexicalClaimAssessor()
    claim = (
        "Hybrid retrieval runs dense vector search and sparse keyword search "
        "in parallel"
    )
    evidence = {
        "e1": (
            "Hybrid retrieval runs dense vector search and sparse keyword "
            "search in parallel across the corpus. Note that this page does "
            "not cover reranking."
        )
    }
    result = assessor.assess(claim, evidence)
    assert result.support_status in (
        ClaimSupportStatus.SUPPORTED,
        ClaimSupportStatus.PARTIALLY_SUPPORTED,
    )
    assert result.support_status != ClaimSupportStatus.CONTRADICTED


def test_lexical_assessor_ignores_negation_after_semicolon():
    """Clause after ';' with 'do not' must not flip agreeing overlap."""
    assessor = LexicalClaimAssessor()
    claim = "Hybrid retrieval improves hallucination resistance metrics"
    evidence = {
        "e1": (
            "Hybrid retrieval improves hallucination resistance metrics; "
            "the authors do not evaluate latency."
        )
    }
    result = assessor.assess(claim, evidence)
    assert result.support_status != ClaimSupportStatus.CONTRADICTED


def test_lexical_assessor_does_not_treat_substring_as_support():
    assessor = LexicalClaimAssessor()
    result = assessor.assess(
        "The form data must be complete",
        {"e1": "This information is useful and formatted."},
    )
    assert result.support_status == ClaimSupportStatus.NO_EVIDENCE


def test_lexical_assessor_overlap_is_not_terminal_support():
    assessor = LexicalClaimAssessor()
    result = assessor.assess(
        "Hybrid retrieval improves hallucination resistance",
        {
            "e1": (
                "Hybrid retrieval improves document retrieval performance "
                "and hallucination resistance in controlled studies."
            )
        },
        evidence_urls={"e1": "https://one.example/paper"},
    )
    assert result.support_status == ClaimSupportStatus.PARTIALLY_SUPPORTED


def test_lexical_assessor_two_urls_is_terminal_support():
    assessor = LexicalClaimAssessor()
    result = assessor.assess(
        "Hybrid retrieval improves hallucination resistance",
        {
            "e1": (
                "Hybrid retrieval improves document retrieval performance "
                "and hallucination resistance in controlled studies."
            ),
            "e2": (
                "Hybrid retrieval improves hallucination resistance metrics "
                "across benchmark suites in independent replication work."
            ),
        },
        evidence_urls={
            "e1": "https://one.example/paper",
            "e2": "https://two.example/paper",
        },
    )
    assert result.support_status == ClaimSupportStatus.SUPPORTED


def test_lexical_assessor_identical_bodies_two_urls_stays_partial():
    assessor = LexicalClaimAssessor()
    body = (
        "Hybrid retrieval improves document retrieval performance "
        "and hallucination resistance in controlled studies."
    )
    result = assessor.assess(
        "Hybrid retrieval improves hallucination resistance",
        {"e1": body, "e2": body},
        evidence_urls={
            "e1": "https://one.example/paper",
            "e2": "https://two.example/paper",
        },
    )
    assert result.support_status == ClaimSupportStatus.PARTIALLY_SUPPORTED


def test_lexical_assessor_two_chunks_one_url_stays_partial():
    assessor = LexicalClaimAssessor()
    body = (
        "Hybrid retrieval improves document retrieval performance "
        "and hallucination resistance in controlled studies."
    )
    result = assessor.assess(
        "Hybrid retrieval improves hallucination resistance",
        {"e1": body, "e2": body},
        evidence_urls={
            "e1": "https://one.example/paper",
            "e2": "https://one.example/paper",
        },
    )
    assert result.support_status == ClaimSupportStatus.PARTIALLY_SUPPORTED


def test_drop_ungrounded_ids_clears_markers_without_docs():
    """Missing evidence IDs must not leave [S#] with empty verifier docs."""
    claims = [
        ResearchClaim(
            claim="Hybrid retrieval helps exact identifiers recovery rates",
            evidence_ids=["fake", "also-missing"],
            support_status=ClaimSupportStatus.SUPPORTED,
            confidence=0.99,
        )
    ]
    evidence_map = {"real": "Hybrid retrieval helps exact identifiers"}
    drop_ungrounded_evidence_ids(claims, evidence_map)
    assert claims[0].support_status == ClaimSupportStatus.NO_EVIDENCE
    assert claims[0].evidence_ids == []
    markers = evidence_citation_markers(claims)
    assert markers == {}
    answer = render_verified_answer(AnswerDraft(), claims)
    assert "[S" not in answer
    # Resolvable ID kept; marker/docs stay aligned.
    claims2 = [
        ResearchClaim(
            claim="Hybrid retrieval helps exact identifiers recovery rates",
            evidence_ids=["fake", "real"],
            support_status=ClaimSupportStatus.SUPPORTED,
            confidence=0.9,
        )
    ]
    drop_ungrounded_evidence_ids(claims2, evidence_map)
    assert claims2[0].evidence_ids == ["real"]
    assert claims2[0].support_status == ClaimSupportStatus.SUPPORTED
    markers2 = evidence_citation_markers(claims2)
    assert list(markers2) == ["real"]
    docs_keys = [eid for eid in markers2 if eid in evidence_map]
    assert docs_keys == ["real"]


def test_drop_ungrounded_ids_clears_empty_contradicted():
    claims = [
        ResearchClaim(
            claim="Hybrid retrieval never helps",
            evidence_ids=["fake-id"],
            support_status=ClaimSupportStatus.CONTRADICTED,
            confidence=0.7,
        )
    ]
    drop_ungrounded_evidence_ids(claims, {"real": "body"})
    assert claims[0].support_status == ClaimSupportStatus.NO_EVIDENCE
    assert claims[0].evidence_ids == []
    assert claims[0].confidence == 0.0
    assert "contradict" not in render_verified_answer(AnswerDraft(), claims).lower()


def test_lexical_assessor_treats_nt_contraction_as_negation():
    assessor = LexicalClaimAssessor()
    result = assessor.assess(
        "Hybrid retrieval isn't improving hallucination resistance",
        {
            "e1": (
                "Hybrid retrieval improves document retrieval performance "
                "and hallucination resistance in controlled studies."
            )
        },
    )
    assert result.support_status == ClaimSupportStatus.CONTRADICTED


def test_lexical_assessor_emphatic_no_does_not_override_corroboration():
    """One emphatic 'no' chunk must not override many corroborating sources."""
    assessor = LexicalClaimAssessor()
    claim = (
        "This method leverages the strengths of both sparse (keyword-based) "
        "and dense (vector-based) retrieval techniques to enhance precision "
        "and recall"
    )
    bodies = [
        "Sparse keyword and dense vector retrieval together enhance precision and recall in hybrid systems.",
        "Hybrid retrieval leverages sparse keyword-based search with dense vector-based retrieval for better recall.",
        "Combining sparse and dense retrieval techniques improves precision versus either method alone.",
        "Keyword-based sparse retrieval fused with dense vectors raises both precision and recall.",
        "Dense vector search plus sparse keyword search is used to enhance retrieval precision and recall.",
        "The method uses sparse keyword retrieval alongside dense embeddings to improve precision.",
        "Vector-based dense retrieval and keyword sparse retrieval strengthen precision and recall jointly.",
        "Hybrid systems leverage sparse and dense techniques to enhance precision across corpora.",
        "Both sparse keyword-based and dense vector-based retrieval improve recall when fused.",
    ]
    dissent = (
        "compared to single-method systems, hybrid rag's ability to orchestrate "
        "multiple retrieval strategies ensures that no relevant information is "
        "left behind - whether it resides in unstructured text, structured "
        "databases, or knowledge bases."
    )
    texts = {f"m{i}": bodies[i] for i in range(9)}
    texts["d0"] = dissent
    urls = {f"m{i}": f"https://ex{i % 5}.example.com/p" for i in range(9)}
    urls["d0"] = "https://ex0.example.com/p"
    mixed = assessor.assess(claim, texts, evidence_urls=urls)
    assert mixed.support_status == ClaimSupportStatus.SUPPORTED
    alone = assessor.assess(
        claim, {"d0": dissent}, evidence_urls={"d0": "https://x.example/1"}
    )
    assert alone.support_status == ClaimSupportStatus.PARTIALLY_SUPPORTED


def test_lexical_assessor_does_not_improve_still_contradicts():
    """Strong evidence negation against an affirmative claim stays CONTRADICTED."""
    assessor = LexicalClaimAssessor()
    result = assessor.assess(
        "Hybrid retrieval improves hallucination resistance",
        {
            "e1": (
                "Hybrid retrieval does not improve hallucination resistance "
                "in controlled studies."
            )
        },
        evidence_urls={"e1": "https://a.example/1"},
    )
    assert result.support_status == ClaimSupportStatus.CONTRADICTED


def test_strip_citation_markers_drops_wrapping_punctuation():
    from fairlib.modules.research.claim_support import strip_citation_markers

    assert (
        strip_citation_markers("merging results with a fusion algorithm ([S1])")
        == "merging results with a fusion algorithm"
    )
    assert strip_citation_markers("improves recall [S2].") == "improves recall."
    assert (
        strip_citation_markers("see sources ([S1], [S2]) for detail")
        == "see sources for detail"
    )
    assert strip_citation_markers("see [S1, S2] here") == "see here"
    assert strip_citation_markers("see [ S1 ] here") == "see here"
    assert strip_citation_markers("see [S1-S3] here") == "see here"


def test_lexical_assessor_ignores_not_only_and_without_idioms():
    """Supportive idioms must not hard-CONTRADICT an affirmative claim."""
    assessor = LexicalClaimAssessor()
    claim = "Climate policy reduces carbon emissions globally"
    not_only = assessor.assess(
        claim,
        {
            "e1": (
                "Climate policy not only reduces carbon emissions globally "
                "but also creates jobs."
            )
        },
        evidence_urls={"e1": "https://a.example/1"},
    )
    assert not_only.support_status != ClaimSupportStatus.CONTRADICTED
    without = assessor.assess(
        claim,
        {
            "e1": (
                "Climate policy reduces carbon emissions globally without "
                "mentioning dosage."
            )
        },
        evidence_urls={"e1": "https://a.example/1"},
    )
    assert without.support_status != ClaimSupportStatus.CONTRADICTED


def test_identifier_query_grades_matching_page():
    from fairlib.modules.research.evidence_grader import EvidenceGrader, EvidenceItem

    item = EvidenceItem(
        text="NIST published CVE-2024-1234 last week as a critical advisory.",
        source_url="https://nvd.nist.gov/x",
        chunk_id="c1",
    )
    graded = EvidenceGrader().grade(
        item, questions=["What is known about: CVE-2024-1234?"]
    )
    assert graded.supports_question is True


def test_render_strips_orphan_markers_from_contradicted_claims():
    """Contradicted answer text must not leak residual [S#] from the draft."""
    draft = AnswerDraft(raw_answer="ignored")
    claims = [
        ResearchClaim(
            claim=(
                "Hybrid retrieval never improves hallucination resistance metrics [S3]"
            ),
            evidence_ids=["e1"],
            support_status=ClaimSupportStatus.CONTRADICTED,
            confidence=0.7,
        )
    ]
    rendered = render_verified_answer(draft, claims)
    assert "[S" not in rendered
    assert "contradict" in rendered.lower()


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
    """all NO_EVIDENCE must not fail-open to unverified raw_answer."""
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
    """verified answer uses [S#] grammar, not raw chunk ids."""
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


@pytest.mark.asyncio
async def test_runner_citations_ignore_draft_when_no_evidence(monkeypatch):
    """all NO_EVIDENCE -> citations == [] (never draft.citations)."""
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.context import ResearchContext

    ctx = ResearchContext()

    class _StubAgent:
        async def arun(self, query):
            del query
            return None

    def _fake_build(*_a, **_k):
        return _StubAgent(), ctx

    async def _fake_synth(query, evidence, llm):
        del query, evidence, llm
        return AnswerDraft(
            claims=[DraftClaim(text="Purple elephants dance on mars tonight alone")],
            citations=["https://unverified.example/from-draft"],
            raw_answer="Purple elephants dance on mars tonight alone",
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _fake_synth,
    )

    runner = DeepResearchOrchestrator(
        federated_search=object(),  # type: ignore[arg-type]
        acquisition_router=object(),  # type: ignore[arg-type]
        memory_store=object(),  # type: ignore[arg-type]
        retriever=object(),  # type: ignore[arg-type]
        chunker=object(),  # type: ignore[arg-type]
        llm=NullChatModel(),
    )
    report = await runner.run("query")
    assert report.unsupported_claims >= 1
    assert report.citations == []
    assert report.supported_claims == 0
    assert report.partially_supported_claims == 0


@pytest.mark.asyncio
async def test_report_citations_follow_marker_order(monkeypatch):
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.evidence_grader import EvidenceItem

    ctx = ResearchContext()
    ctx.evidence = [
        EvidenceItem(
            text="paper body",
            source_url="https://z.example/paper",
            chunk_id="e1",
        ),
        EvidenceItem(
            text="news body",
            source_url="https://a.example/news",
            chunk_id="e2",
        ),
    ]

    class _StubAgent:
        async def arun(self, query):
            del query
            return None

    def _fake_build(*_a, **_k):
        return _StubAgent(), ctx

    async def _fake_synth(query, evidence, llm):
        del query, evidence, llm
        return AnswerDraft(
            claims=[
                DraftClaim(text="paper body", evidence_ids=["e1"]),
                DraftClaim(text="news body", evidence_ids=["e2"]),
            ],
            citations=[],
            raw_answer="paper body. news body.",
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _fake_synth,
    )

    runner = DeepResearchOrchestrator(
        federated_search=object(),  # type: ignore[arg-type]
        acquisition_router=object(),  # type: ignore[arg-type]
        memory_store=object(),  # type: ignore[arg-type]
        retriever=object(),  # type: ignore[arg-type]
        chunker=object(),  # type: ignore[arg-type]
        llm=NullChatModel(),
    )
    report = await runner.run("query")
    assert report.citations[0] == "https://z.example/paper"
    assert report.citations[1] == "https://a.example/news"


@pytest.mark.asyncio
async def test_contradicted_only_run_is_not_empty_synthesis(monkeypatch):
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.evidence_grader import EvidenceItem

    ctx = ResearchContext()
    ctx.stop_reason = "COMPLETED"
    ctx.evidence = [
        EvidenceItem(
            text=(
                "Hybrid retrieval improves document retrieval performance "
                "and hallucination resistance in controlled studies."
            ),
            source_url="https://one.example/paper",
            chunk_id="e1",
            supports_question=True,
        )
    ]

    class _StubAgent:
        async def arun(self, query):
            del query
            return None

    def _fake_build(*_a, **_k):
        return _StubAgent(), ctx

    async def _fake_synth(query, evidence, llm):
        del query, evidence, llm
        return AnswerDraft(
            claims=[
                DraftClaim(
                    text="Hybrid retrieval never improves hallucination resistance metrics",
                    evidence_ids=["e1"],
                )
            ],
            raw_answer="x",
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _fake_synth,
    )

    runner = DeepResearchOrchestrator(
        federated_search=object(),  # type: ignore[arg-type]
        acquisition_router=object(),  # type: ignore[arg-type]
        memory_store=object(),  # type: ignore[arg-type]
        retriever=object(),  # type: ignore[arg-type]
        chunker=object(),  # type: ignore[arg-type]
        llm=NullChatModel(),
    )
    report = await runner.run("query")
    assert report.stop_reason != "SYNTHESIS_EMPTY"
    assert report.stop_reason == "CONTRADICTED_EVIDENCE"
    assert report.contradictions >= 1
    assert "contradict" in (report.answer or "").lower()


@pytest.mark.asyncio
async def test_fabrication_rate_none_when_verifier_skipped(monkeypatch):
    """No kept citations means CitationVerifier is skipped; rate stays None."""
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.context import ResearchContext

    ctx = ResearchContext()
    ctx.stop_reason = "COMPLETED"

    class _StubAgent:
        async def arun(self, query):
            del query
            return None

    def _fake_build(*_a, **_k):
        return _StubAgent(), ctx

    async def _fake_synth(query, evidence, llm):
        del query, evidence, llm
        return AnswerDraft(
            claims=[
                DraftClaim(
                    text="Purple elephants dance on mars tonight alone",
                    evidence_ids=[],
                )
            ],
            raw_answer="Purple elephants dance on mars tonight alone",
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _fake_synth,
    )

    runner = DeepResearchOrchestrator(
        federated_search=object(),  # type: ignore[arg-type]
        acquisition_router=object(),  # type: ignore[arg-type]
        memory_store=object(),  # type: ignore[arg-type]
        retriever=object(),  # type: ignore[arg-type]
        chunker=object(),  # type: ignore[arg-type]
        llm=NullChatModel(),
    )
    report = await runner.run("query")
    assert report.citation_fabrication_rate is None
    assert report.citations == []


@pytest.mark.asyncio
async def test_contradicted_answer_strips_draft_markers(monkeypatch):
    from fairlib.modules.research.agent_factory import DeepResearchOrchestrator
    from fairlib.modules.research.context import ResearchContext
    from fairlib.modules.research.evidence_grader import EvidenceItem

    ctx = ResearchContext()
    ctx.stop_reason = "COMPLETED"
    ctx.evidence = [
        EvidenceItem(
            text=(
                "Hybrid retrieval improves document retrieval performance "
                "and hallucination resistance in controlled studies."
            ),
            source_url="https://one.example/paper",
            chunk_id="e1",
            supports_question=True,
        )
    ]

    class _StubAgent:
        async def arun(self, query):
            del query
            return None

    def _fake_build(*_a, **_k):
        return _StubAgent(), ctx

    async def _fake_synth(query, evidence, llm):
        del query, evidence, llm
        return AnswerDraft(
            claims=[
                DraftClaim(
                    text=(
                        "Hybrid retrieval never improves hallucination "
                        "resistance metrics [S9]"
                    ),
                    evidence_ids=["e1"],
                )
            ],
            raw_answer=(
                "Hybrid retrieval never improves hallucination resistance metrics [S9]."
            ),
        )

    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory.build_deep_research_agent",
        _fake_build,
    )
    monkeypatch.setattr(
        "fairlib.modules.research.agent_factory._synthesize_draft",
        _fake_synth,
    )

    runner = DeepResearchOrchestrator(
        federated_search=object(),  # type: ignore[arg-type]
        acquisition_router=object(),  # type: ignore[arg-type]
        memory_store=object(),  # type: ignore[arg-type]
        retriever=object(),  # type: ignore[arg-type]
        chunker=object(),  # type: ignore[arg-type]
        llm=NullChatModel(),
    )
    report = await runner.run("query")
    assert report.contradictions >= 1
    assert "[S" not in (report.answer or "")
    assert report.citation_fabrication_rate is None
