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
