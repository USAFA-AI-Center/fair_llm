"""Shared helpers for the essay and programming autograders.

Covers knowledge-base setup from course materials, a SimpleAgent factory,
grade aggregation across repeated runs, and rendering a FinalGrade as a
plain-text report.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from pydantic import ValidationError

from fairlib import (
    AgentEventBus,
    ChromaDBVectorStore,
    LongTermMemory,
    ReActPlanner,
    SentenceTransformerEmbedder,
    SimpleAgent,
    ToolExecutor,
    ToolRegistry,
    WorkingMemory,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import bounded, limit
from fairlib.core.log import get_logger
from fairlib.core.text_hygiene import (
    collapse_untrusted_text,
    log_safe,
    strip_invisible_text,
)
from fairlib.core.types import Document, FinalGrade, GradingCriterion
from fairlib.utils.document_processor import DocumentProcessor

# chromadb is optional; setup_knowledge_base returns None without it.
try:
    import chromadb

    _CHROMA_AVAILABLE = True
except Exception:
    chromadb = None
    _CHROMA_AVAILABLE = False

logger = get_logger(__name__)

# Surface secrets/PII that a steered grader completion may echo into reports/logs.
_SECRET_OR_PII_RE = re.compile(
    r"\bsk-[A-Za-z0-9_-]{8,}\b"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|\b(?:api[_-]?key|secret|password|token)\s*[:=]\s*\S+",
    re.IGNORECASE,
)


def _name_cap() -> int:
    """limits.autograder.max_report_name_chars for names and criterion labels."""
    return limit("limits", "autograder", "max_report_name_chars")


def _redact_secrets(text: str) -> str:
    """Replace common secret/PII shapes before report or log display."""
    return _SECRET_OR_PII_RE.sub("[REDACTED]", text)


def _safe_display(text: object) -> str:
    """Render untrusted prose for a grade report, keeping its newlines.

    The length is bounded by limits.autograder.max_raw_output_chars first,
    so the invisible-character scan (applied when text hygiene is on) never
    runs over more of a runaway grader completion than the report keeps.
    Secrets and SSN-shaped values are redacted before display.
    """
    # bounded() converts and measures an exact str itself; converting here
    # first would run the value's own __str__ outside that guard.
    return _redact_secrets(
        strip_invisible_text(
            bounded(text, limit("limits", "autograder", "max_raw_output_chars"))
        )
    )


def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """Build a LongTermMemory over course materials for context-aware grading.

    Chunks the folder with DocumentProcessor and embeds it into an in-memory
    ChromaDB collection. Returns None when chromadb is not installed, no
    materials are found, or setup fails.
    """
    if not _CHROMA_AVAILABLE or chromadb is None:
        logger.error(
            "Cannot set up knowledge base because `chromadb` is not installed."
        )
        return None

    logger.info("Setting up course knowledge base from: %s", materials_path)
    try:
        dp = DocumentProcessor({"files_directory": materials_path})
        docs: List[Document] = dp.load_documents_from_folder(materials_path)
        if not docs:
            logger.warning("No course materials found to build knowledge base.")
            return None

        embedder = SentenceTransformerEmbedder()

        chroma_client = chromadb.Client()
        vector_store = ChromaDBVectorStore(
            client=chroma_client, collection_name="course_kb", embedder=embedder
        )

        vector_store.add_documents(docs)

        long_term_memory = LongTermMemory(vector_store)
        logger.info("Knowledge base created successfully with %d chunks.", len(docs))
        return long_term_memory

    except Exception as e:
        logger.error(f"Failed to set up knowledge base: {e}", exc_info=True)
        return None


def create_agent(
    llm,
    role_description: str,
    tools: Optional[List] = None,
    stateless: bool = False,
    events: Optional[AgentEventBus] = None,
) -> SimpleAgent:
    """Build a SimpleAgent with a ReActPlanner, ToolExecutor, and WorkingMemory.

    A toolless agent still gets a ToolExecutor over an empty ToolRegistry.
    Stateless suits committee workers that plan every delegation fresh.
    Passing events shares one bus between the agent and its executor so
    tool events reach the caller's subscribers.
    """
    tool_registry = ToolRegistry()
    for tool in tools or []:
        tool_registry.register_tool(tool)
    from fairlib.core.budget import CostBudget
    from fairlib.core.config import settings
    from fairlib.modules.security.basic_security_manager import BasicSecurityManager

    security = BasicSecurityManager.from_settings(settings)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, tool_registry),
        ToolExecutor(tool_registry, security_manager=security, events=events),
        WorkingMemory(),
        stateless=stateless,
        role_description=role_description,
        events=events,
        budget=CostBudget.from_settings(events=events),
    )


def format_report(grade_json_str: str, filename: str) -> str:
    """Formats the final JSON grade into a human-readable report."""
    # filename and the grading model's raw output are untrusted: the name is
    # an uploaded file name, and the output is a model completion the graded
    # submission can steer. Both render into this report string (which a
    # downstream reviewing agent or a UI can re-read) and into log lines, so
    # a newline in either could forge a spoofed log record or break the
    # report frame. Sanitize once and use the clean forms below. The original
    # grade_json_str is still parsed as JSON; only its display copy is
    # invisible-stripped and length-bounded.
    safe_name = collapse_untrusted_text(filename, _name_cap())
    safe_raw = _safe_display(grade_json_str)
    try:
        raw_data = json.loads(grade_json_str)

        # A bare score or list parses as JSON but is not an evaluation.
        if not isinstance(raw_data, dict):
            return (
                f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
                f"The final evaluation was not a JSON object.\n\n"
                f"Raw Output:\n{safe_raw}"
            )

        if "error" in raw_data:
            return (
                f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
                f"{_safe_display(raw_data['error'])}"
            )

        # Rubric aligner tools return a GradeResult that nests the FinalGrade
        # under a single "grade" key; a manager echoing that observation
        # verbatim hands over that shape, so unwrap it first.
        if set(raw_data) == {"grade"} and isinstance(raw_data["grade"], dict):
            raw_data = raw_data["grade"]

        data: FinalGrade = FinalGrade.model_validate(raw_data)

        report_lines = [f"GRADE REPORT FOR: {safe_name}\n", "=" * 40]

        total_max_score = sum(item.max_score for item in data.graded_criteria)
        # The itemized criteria are the ground truth for the total; the
        # model's declared final_score can drift from its own breakdown.
        final_score = sum(item.score for item in data.graded_criteria)

        report_lines.append(f"FINAL SCORE: {final_score} / {total_max_score}\n")
        report_lines.append("**Overall Feedback:**")
        # overall_feedback, criterion, and justification are model-authored
        # strings on the validated FinalGrade - a submission can steer the
        # grader into emitting a well-formed grade whose text fields carry an
        # injection payload or invisible characters. The report is re-read by
        # a downstream reviewing agent and written to disk, so each field is
        # sanitized the same way the error paths already sanitize the raw
        # output: prose keeps its lines but is invisible-stripped and bounded,
        # the criterion label collapses to one line.
        report_lines.append(_safe_display(data.overall_feedback))
        report_lines.append("\n**Rubric Breakdown:**")

        for item in data.graded_criteria:
            safe_criterion = collapse_untrusted_text(item.criterion, _name_cap())
            safe_justification = _safe_display(item.justification).strip()
            report_lines.append(
                f"- {safe_criterion} ({item.score}/{item.max_score}): {safe_justification}"
            )

        return "\n".join(report_lines)

    except ValidationError as e:
        safe_err = _redact_secrets(log_safe(str(e)))
        logger.error(
            "Could not validate the final JSON evaluation against schema for "
            "%s. Error: %s. Raw output: %s",
            safe_name,
            safe_err,
            safe_raw,
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not validate the final AI evaluation against the expected format. "
            f"Details: {safe_err}\n\n"
            f"Raw Output:\n{safe_raw}"
        )
    except (ValueError, TypeError) as e:
        # ValueError, not just json.JSONDecodeError: json.loads raises a bare
        # ValueError (not the JSONDecodeError subclass) when a JSON integer
        # literal exceeds CPython's int-string digit limit, which a grading
        # model can emit under prompt steering. Both are parse failures of
        # the same json.loads call, so they degrade to the same report.
        # ValidationError is caught above this, so widening here does not
        # steal it.
        safe_err = _redact_secrets(log_safe(str(e)))
        logger.error(
            "Could not parse the final JSON evaluation for %s. Error: %s. "
            "Raw output: %s",
            safe_name,
            safe_err,
            safe_raw,
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not parse the final AI evaluation. Details: {safe_err}\n\n"
            f"Raw Output:\n{safe_raw}"
        )
    except RecursionError:
        # A pathologically nested payload (deep bracket text echoed by the
        # model) must degrade to a report error like any other bad output,
        # not escape as a bare RecursionError. The raw payload is withheld:
        # re-rendering something that deep helps nobody.
        logger.error("Grade JSON for %s is nested too deeply to parse.", safe_name)
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"The AI evaluation was nested too deeply to parse safely."
        )
    except Exception as e:
        # This function renders untrusted grading-model output and its
        # contract is to always return a report, never to raise across the
        # fairlib boundary. The branches above name the failure shapes the
        # model has produced; this net catches any other one it invents so a
        # new shape degrades to a marked error report instead of crashing a
        # caller. The unexpected type is logged so a genuine code defect
        # stays visible rather than being silently swallowed.
        logger.error(
            "Unexpected error rendering the grade report for %s: %s: %s",
            safe_name,
            type(e).__name__,
            str(e),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not render the AI evaluation.\n\n"
            f"Raw Output:\n{safe_raw}"
        )


class GradeAggregator:
    """Combine several FinalGrade results for one submission into a single grade."""

    @staticmethod
    def aggregate(
        grades: List[FinalGrade],
        method: str = "median",
        consistency_threshold: float = 0.7,
    ) -> FinalGrade:
        """Aggregate grades criterion by criterion with the named method.

        Args:
            grades: FinalGrade objects to combine.
            method: One of "median", "mean", "trimmed_mean", "robust_median".
            consistency_threshold: Criteria whose consistency falls below this
                value (0.0 to 1.0) are flagged in the overall feedback.

        Returns:
            The aggregated FinalGrade.
        """
        if not grades:
            raise ConfigurationError("No grades provided for aggregation")

        if method not in ["median", "mean", "trimmed_mean", "robust_median"]:
            raise ConfigurationError(f"Unsupported aggregation method: {method}")

        all_criteria = set()
        for grade in grades:
            for criterion in grade.graded_criteria:
                all_criteria.add(criterion.criterion)

        # Fail closed on criterion-label drift: every grade must name the same set.
        expected = frozenset(all_criteria)
        for idx, grade in enumerate(grades):
            labels = frozenset(c.criterion for c in grade.graded_criteria)
            if labels != expected:
                raise ConfigurationError(
                    "Grade aggregation refused: criterion labels differ across "
                    f"runs (grade[{idx}] has {sorted(labels)}, expected "
                    f"{sorted(expected)}). Align graders to a fixed rubric."
                )

        aggregated_criteria = []
        consistency_warnings = []

        for criterion_name in sorted(all_criteria):
            scores = []
            max_scores = []
            justifications = []

            for grade in grades:
                for criterion in grade.graded_criteria:
                    if criterion.criterion == criterion_name:
                        scores.append(criterion.score)
                        max_scores.append(criterion.max_score)
                        justifications.append(criterion.justification)
                        break

            if not scores:
                continue

            # Fail closed when rubric scales disagree for the same criterion.
            if len(set(max_scores)) > 1:
                raise ConfigurationError(
                    f"Grade aggregation refused: criterion '{criterion_name}' "
                    f"has conflicting max_score values {sorted(set(max_scores))}."
                )
            max_score = max_scores[0]

            if method == "median":
                aggregated_score = GradeAggregator._calculate_median(scores)
            elif method == "mean":
                aggregated_score = round(GradeAggregator._calculate_mean(scores))
            elif method == "trimmed_mean":
                aggregated_score = round(
                    GradeAggregator._calculate_trimmed_mean(scores)
                )
            elif method == "robust_median":
                aggregated_score = GradeAggregator._calculate_robust_median(scores)

            if aggregated_score > max_score:
                raise ConfigurationError(
                    f"Grade aggregation refused: criterion '{criterion_name}' "
                    f"aggregated score {aggregated_score} exceeds max_score "
                    f"{max_score}."
                )

            if len(scores) > 1:
                consistency = GradeAggregator._calculate_consistency(
                    scores, max_score=max_score
                )
                if consistency < consistency_threshold:
                    consistency_warnings.append(
                        f"Low consistency for '{criterion_name}' (consistency: {consistency:.2f})"
                    )

            joined = " | ".join(j for j in justifications if j)
            aggregated_criterion = GradingCriterion(
                criterion=criterion_name,
                score=aggregated_score,
                max_score=max_score,
                justification=(
                    joined
                    or f"Aggregated from {len(scores)} evaluations using {method} method."
                ),
            )
            aggregated_criteria.append(aggregated_criterion)

        final_score = sum(criterion.score for criterion in aggregated_criteria)

        feedback_parts = []
        if consistency_warnings:
            feedback_parts.append("CONSISTENCY WARNINGS:")
            feedback_parts.extend(consistency_warnings)
            feedback_parts.append("")

        feedback_parts.append(
            f"Aggregated grade from {len(grades)} evaluations using {method} method."
        )

        overall_feedback = "\n".join(feedback_parts)

        return FinalGrade(
            graded_criteria=aggregated_criteria,
            overall_feedback=overall_feedback,
            final_score=final_score,
        )

    @staticmethod
    def aggregate_from_json(
        json_list: List[str], method: str = "median", consistency_threshold: float = 0.7
    ) -> FinalGrade:
        """Parse FinalGrade JSON strings and aggregate the ones that validate.

        Args:
            json_list: JSON strings, each a serialized FinalGrade.
            method: Aggregation method, as for aggregate.
            consistency_threshold: As for aggregate.

        Returns:
            The aggregated FinalGrade.
        """
        grades = []
        for json_str in json_list:
            try:
                if json_str.strip() == "invalid json" or json_str.strip().startswith(
                    '{"error":'
                ):
                    continue
                grade = FinalGrade.model_validate_json(json_str)
                grades.append(grade)
            except Exception as e:
                logger.warning(f"Failed to parse grade JSON: {e}")
                continue

        if not grades:
            raise ConfigurationError("No valid grades found in JSON list")

        return GradeAggregator.aggregate(grades, method, consistency_threshold)

    @staticmethod
    def calculate_grade_statistics(
        grades: List[FinalGrade],
    ) -> Dict[str, Dict[str, float]]:
        """Return mean, median, min, max, and count of scores per criterion.

        Args:
            grades: FinalGrade objects to summarize.

        Returns:
            A mapping of criterion name to its statistics.
        """
        stats = {}

        all_criteria = set()
        for grade in grades:
            for criterion in grade.graded_criteria:
                all_criteria.add(criterion.criterion)

        for criterion_name in all_criteria:
            scores = []
            for grade in grades:
                for criterion in grade.graded_criteria:
                    if criterion.criterion == criterion_name:
                        scores.append(criterion.score)
                        break

            if scores:
                stats[criterion_name] = {
                    "mean": sum(scores) / len(scores),
                    "median": GradeAggregator._calculate_median(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "count": len(scores),
                }

        return stats

    @staticmethod
    def _calculate_median(scores: List[int]) -> int:
        """Calculate median of scores."""
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        if n % 2 == 0:
            return (sorted_scores[n // 2 - 1] + sorted_scores[n // 2]) // 2
        else:
            return sorted_scores[n // 2]

    @staticmethod
    def _calculate_mean(scores: List[int]) -> float:
        """Calculate mean of scores."""
        return sum(scores) / len(scores)

    @staticmethod
    def _calculate_trimmed_mean(scores: List[int], trim_percent: float = 0.2) -> float:
        """Calculate trimmed mean of scores."""
        if len(scores) <= 2:
            return GradeAggregator._calculate_mean(scores)

        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        trim_count = int(n * trim_percent)

        if trim_count == 0:
            return GradeAggregator._calculate_mean(scores)

        trimmed_scores = sorted_scores[trim_count:-trim_count]
        return sum(trimmed_scores) / len(trimmed_scores)

    @staticmethod
    def _calculate_robust_median(scores: List[int]) -> int:
        """Calculate robust median by removing outliers."""
        if len(scores) <= 2:
            return GradeAggregator._calculate_median(scores)

        # Drop scores outside 1.5 IQR of the quartiles, then take the median.
        sorted_scores = sorted(scores)
        n = len(sorted_scores)

        q1_idx = n // 4
        q3_idx = 3 * n // 4

        q1 = sorted_scores[q1_idx]
        q3 = sorted_scores[q3_idx]
        iqr = q3 - q1

        filtered_scores = []
        for score in scores:
            if q1 - 1.5 * iqr <= score <= q3 + 1.5 * iqr:
                filtered_scores.append(score)

        if not filtered_scores:
            return GradeAggregator._calculate_median(scores)

        return GradeAggregator._calculate_median(filtered_scores)

    @staticmethod
    def _calculate_consistency(scores: List[int], max_score: int = 0) -> float:
        """Consistency vs rubric scale (1.0 = agree, 0.0 = max disagreement).

        Pairwise spread is measured against ``max_score`` (or the observed
        range when max_score is unset) so a 1-point disagreement ranks better
        than a 100-point disagreement.
        """
        if len(scores) <= 1:
            return 1.0

        mean_score = sum(scores) / len(scores)
        variance = sum((score - mean_score) ** 2 for score in scores) / len(scores)
        std_dev = variance**0.5
        scale = float(max_score) if max_score > 0 else float(max(scores) - min(scores))
        if scale <= 0:
            return 1.0
        return max(0.0, 1.0 - (std_dev / scale))


def aggregate_and_format_report(
    json_list: List[str],
    filename: str,
    method: str = "median",
    consistency_threshold: float = 0.7,
) -> str:
    """Aggregate FinalGrade JSON strings and render the result with format_report.

    Args:
        json_list: JSON strings, each a serialized FinalGrade.
        filename: Name of the graded file, shown in the report header.
        method: Aggregation method, as for GradeAggregator.aggregate.
        consistency_threshold: As for GradeAggregator.aggregate.

    Returns:
        The formatted report, or an error report if aggregation fails.
    """
    try:
        aggregated_grade = GradeAggregator.aggregate_from_json(
            json_list, method, consistency_threshold
        )
        return format_report(aggregated_grade.model_dump_json(), filename)
    except Exception as e:
        # filename is untrusted (an uploaded name); collapse it to one
        # bounded line before it reaches the log or the returned report so a
        # newline cannot forge a log record or break the report frame.
        safe_name = collapse_untrusted_text(filename, _name_cap())
        logger.error(
            "Failed to aggregate grades for %s: %s",
            safe_name,
            str(e),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\nFailed to aggregate grades: {e}"
        )


def set_global_seed(seed: Optional[int] = None):
    """Seed random, numpy, and torch (when installed) for reproducibility.

    Args:
        seed: Seed value. None leaves every generator untouched.
    """
    import random

    import numpy as np

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except ImportError:
            pass


def configure_llm_deterministic(
    llm, temperature: float = 0.0, top_p: float = 1.0, seed: Optional[int] = None
):
    """Set sampling attributes on an LLM for deterministic output.

    Args:
        llm: The adapter to configure.
        temperature: Sampling temperature; 0.0 is deterministic.
        top_p: Nucleus sampling cutoff; 1.0 disables it.
        seed: Optional provider-side seed.
    """
    llm.temperature = temperature
    llm.top_p = top_p
    if seed is not None:
        llm.seed = seed

    if hasattr(llm, "set_sampling_params"):
        llm.set_sampling_params(temperature=temperature, top_p=top_p, seed=seed)


async def run_consistent_grading(
    grading_function,
    submission: str,
    rubric: str,
    num_runs: int = 3,
    aggregation_method: str = "robust_median",
    consistency_threshold: float = 0.7,
) -> FinalGrade:
    """Grade a submission num_runs times and aggregate the results.

    Args:
        grading_function: Async callable taking (submission, rubric) and
            returning a FinalGrade JSON string.
        submission: The work being graded.
        rubric: The grading rubric.
        num_runs: How many grading passes to run.
        aggregation_method: Method for GradeAggregator.aggregate.
        consistency_threshold: As for GradeAggregator.aggregate.

    Returns:
        The aggregated FinalGrade, or an empty zero-score grade when every
        pass fails or aggregation fails.
    """

    set_global_seed(42)

    results = []
    for i in range(num_runs):
        try:
            result = await grading_function(submission, rubric)
            if result and result.strip():
                results.append(result)
        except Exception as e:
            logger.warning(f"Grading attempt {i + 1} failed: {e}")
            continue

    if not results:
        return FinalGrade(
            graded_criteria=[],
            overall_feedback="All grading attempts failed",
            final_score=0,
        )

    try:
        aggregated_grade = GradeAggregator.aggregate_from_json(
            results,
            method=aggregation_method,
            consistency_threshold=consistency_threshold,
        )
        return aggregated_grade
    except Exception as e:
        logger.error(f"Failed to aggregate grading results: {e}")
        return FinalGrade(
            graded_criteria=[],
            overall_feedback=f"Failed to aggregate results: {e}",
            final_score=0,
        )
