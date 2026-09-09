"""Gap analyzer follow-up query regressions."""

from fairlib.modules.research.gap_analysis import ResearchGapAnalyzer
from fairlib.modules.research.query_planner import ResearchPlan


def test_followup_emitted_when_question_already_searched():
    """A refined candidate must still emit when only the bare question was searched."""
    question = "What is known about: topic?"
    plan = ResearchPlan(
        original_query=question,
        required_evidence=[question],
        search_queries=[question],
    )
    analyzer = ResearchGapAnalyzer()
    report = analyzer.analyze(plan, [], previous_queries=[question])
    assert report.new_queries
    assert question not in report.new_queries
    assert report.stop_reason is None


def test_gap_mixed_support_and_contradict_is_not_sufficient():
    """Any contradict hit blocks supported / COMPLETED for that question."""
    from fairlib.modules.research.evidence_grader import EvidenceGrade, EvidenceItem

    question = "Does hybrid retrieval improve hallucination resistance metrics?"
    plan = ResearchPlan(
        original_query=question,
        required_evidence=[question],
        search_queries=[question],
    )
    evidence = [
        EvidenceItem(
            text=(
                "Hybrid retrieval improves hallucination resistance metrics "
                "in controlled retrieval studies with dense and sparse search."
            ),
            source_url="https://example.com/support",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="support",
        ),
        EvidenceItem(
            text=(
                "Hybrid retrieval does not improve hallucination resistance "
                "metrics according to this contradictory evaluation writeup."
            ),
            source_url="https://example.com/contradict",
            grade=EvidenceGrade.RELEVANT,
            supports_question=True,
            chunk_id="contradict",
        ),
    ]
    report = ResearchGapAnalyzer().analyze(plan, evidence)
    assert question in report.contradicted_questions
    assert question not in report.supported_questions
    assert report.evidence_sufficient is False
    assert report.stop_reason != "COMPLETED"
