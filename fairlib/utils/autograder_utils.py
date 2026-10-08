<NOT_REVIEWed>
"""Shared helpers for the essay and programming autograders.

Covers knowledge-base setup from course materials, a SimpleAgent factory,
grade aggregation across repeated runs, and rendering a FinalGrade as a
plain-text report.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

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
from fairlib.core.errors import ConfigurationError, PlannerParseError
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.json_utils import read_leading_json, safe_json_loads
from fairlib.core.limits import (
    bounded,
    exact_isinstance,
    exception_text,
    exception_type_name,
    limit,
)
from fairlib.core.log import get_logger
from fairlib.core.optional_deps import missing_extra_error
from fairlib.core.prompts import PromptBuilder, RoleDefinition
from fairlib.core.text_hygiene import (
    collapse_untrusted_text,
    strip_invisible_text,
)
from fairlib.core.types import Document, FinalGrade, GradingCriterion
from fairlib.utils.document_processor import DocumentProcessor

# chromadb is the rag extra; setup_knowledge_base refuses typed without it.
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    _CHROMA_AVAILABLE = True
except Exception:
    chromadb = None
    ChromaSettings = None
    _CHROMA_AVAILABLE = False

logger = get_logger(__name__)


def _name_cap() -> int:
    """limits.autograder.max_report_name_chars for names and criterion labels."""
    return limit("limits", "autograder", "max_report_name_chars")


def _safe_display(text: object) -> str:
    """Render untrusted prose for a grade report, keeping its newlines.

    The length is bounded by limits.autograder.max_raw_output_chars first,
    so the invisible-character scan (applied when text hygiene is on) never
    runs over more of a runaway grader completion than the report keeps.
    """
    # bounded() converts and measures an exact str itself; converting here
    # first would run the value's own __str__ outside that guard.
    return strip_invisible_text(
        bounded(text, limit("limits", "autograder", "max_raw_output_chars"))
    )


def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """Build a LongTermMemory over course materials for context-aware grading.

    Chunks the folder with DocumentProcessor and embeds it into an in-memory
    ChromaDB collection. Returns None when no materials are found or setup
    fails.

    Raises:
        MissingExtraError: When chromadb is not installed (the rag extra).
    """
    if not _CHROMA_AVAILABLE or chromadb is None or ChromaSettings is None:
        missing_extra_error(
            extra="rag", purpose="setup_knowledge_base", package="chromadb"
        )

    logger.info("Setting up course knowledge base from: %s", materials_path)
    try:
        dp = DocumentProcessor({"files_directory": materials_path})
        docs: List[Document] = dp.load_documents_from_folder(materials_path)
        if not docs:
            logger.warning("No course materials found to build knowledge base.")
            return None

        embedder = SentenceTransformerEmbedder()

        # Telemetry off: fairlib sends no product analytics on a user's behalf.
        chroma_client = chromadb.Client(ChromaSettings(anonymized_telemetry=False))
        vector_store = ChromaDBVectorStore(
            client=chroma_client, collection_name="course_kb", embedder=embedder
        )

        vector_store.add_documents(docs)

        long_term_memory = LongTermMemory(vector_store)
        logger.info("Knowledge base created successfully with %d chunks.", len(docs))
        return long_term_memory

    except Exception as e:
        logger.error(
            f"Failed to set up knowledge base: {exception_text(e)}", exc_info=True
        )
        return None


def create_agent(
    llm,
    role_description: str,
    tools: Optional[List] = None,
    stateless: bool = False,
    events: Optional[AgentEventBus] = None,
    *,
    security_manager: Optional[AbstractSecurityManager] = None,
    max_steps: Optional[int] = None,
    prompt_builder: Optional[PromptBuilder] = None,
) -> SimpleAgent:
    """Build a SimpleAgent with a ReActPlanner, ToolExecutor, and WorkingMemory.

    role_description is the planner's role definition, so it is the role the
    model is prompted with, and the agent's role_description reads it.

    A toolless agent still gets a ToolExecutor over an empty ToolRegistry.
    Stateless suits committee workers that plan every delegation fresh.
    Passing events shares one bus between the agent and its executor so
    tool events reach the caller's subscribers.

    Args:
        security_manager: The manager the agent's executor binds for every
            dispatch. A tool that runs code, such as CodeExecutionTool,
            needs one that reaches IsolationLevel.ISOLATED. The agent binds
            it for its whole run, so a capability bag on it grants the
            agent's model as well as its tools.
        max_steps: The agent's step ceiling per run; None keeps
            SimpleAgent's default.
        prompt_builder: The planner's PromptBuilder; None gives the
            planner its default one. role_description becomes this
            builder's role definition.
    """
    tool_registry = ToolRegistry()
    for tool in tools or []:
        tool_registry.register_tool(tool)
    planner = ReActPlanner(llm, tool_registry, prompt_builder)
    # The role is the planner's role_definition, the text the model's prompt
    # carries; the agent's role_description reads it from there.
    planner.prompt_builder.role_definition = RoleDefinition(role_description)
    executor = ToolExecutor(tool_registry, security_manager, events=events)
    # max_steps is passed only when given, so None keeps SimpleAgent's default.
    options: dict[str, Any] = {} if max_steps is None else {"max_steps": max_steps}
    return SimpleAgent(
        llm,
        planner,
        executor,
        WorkingMemory(),
        stateless=stateless,
        events=events,
        **options,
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
        raw_data = safe_json_loads(grade_json_str)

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
        # final_score is computed on FinalGrade as the criteria sum.
        report_lines.append(f"FINAL SCORE: {data.final_score} / {total_max_score}\n")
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
        logger.error(
            "Could not validate the final JSON evaluation against schema for "
            "%s. Error: %s. Raw output: %s",
            safe_name,
            exception_text(e),
            grade_json_str,
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not validate the final AI evaluation against the expected format. Details: {exception_text(e)}\n\n"
            f"Raw Output:\n{safe_raw}"
        )
    except (json.JSONDecodeError, PlannerParseError, TypeError) as e:
        # safe_json_loads raises JSONDecodeError for text that is not JSON
        # and PlannerParseError for JSON it refuses (a repeated key, nesting
        # too deep, a number too long to convert), which a grading model can
        # emit under prompt steering; TypeError is a payload that is not
        # text. Each degrades to the same report.
        logger.error(
            "Could not parse the final JSON evaluation for %s. Error: %s. "
            "Raw output: %s",
            safe_name,
            exception_text(e),
            grade_json_str,
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not parse the final AI evaluation. Details: {exception_text(e)}\n\n"
            f"Raw Output:\n{safe_raw}"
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
            exception_type_name(e),
            exception_text(e),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not render the AI evaluation.\n\n"
            f"Raw Output:\n{safe_raw}"
        )


def _shared_criteria(grades: List[FinalGrade]) -> List[str]:
    """The criteria every grade grades, in the order the first grade lists them.

    A grade that leaves out a criterion another grades, or adds one, is
    refused: averaging over the grades that happen to name a criterion
    would weigh it on fewer evaluations than the rest without saying so.

    Raises:
        ConfigurationError: Naming the grade and the criteria that differ.
    """
    names = [criterion.criterion for criterion in grades[0].graded_criteria]
    expected = set(names)
    for position, grade in enumerate(grades[1:], start=1):
        seen = {criterion.criterion for criterion in grade.graded_criteria}
        if seen != expected:
            differ = sorted(seen.symmetric_difference(expected))
            labels = ", ".join(
                repr(collapse_untrusted_text(name, _name_cap())) for name in differ
            )
            raise ConfigurationError(
                f"Grade {position} grades different criteria than grade 0 "
                f"(differing: {labels}); grades are aggregated only over "
                "the same criteria."
            )
    return names


class GradeAggregator:
    """Combine several FinalGrade results for one submission into a single grade."""

    @staticmethod
    def aggregate(
        grades: List[FinalGrade],
        method: str = "median",
        consistency_threshold: float = 0.7,
    ) -> FinalGrade:
        """Aggregate grades criterion by criterion with the named method.

        Every grade must grade the same criteria; the aggregate lists them in
        the order the first grade does.

        Args:
            grades: FinalGrade objects to combine.
            method: One of "median", "mean", "trimmed_mean", "robust_median".
            consistency_threshold: Criteria whose consistency falls below this
                value (0.0 to 1.0) are flagged in the overall feedback.

        Returns:
            The aggregated FinalGrade.

        Raises:
            ConfigurationError: when grades is empty, the method is unknown,
                two grades grade different criteria, or graders split on a
                criterion's max_score with no majority.
        """
        if not grades:
            raise ConfigurationError("No grades provided for aggregation")

        if method not in ["median", "mean", "trimmed_mean", "robust_median"]:
            raise ConfigurationError(f"Unsupported aggregation method: {method}")

        all_criteria = _shared_criteria(grades)

        aggregated_criteria = []
        consistency_warnings = []

        for criterion_name in all_criteria:
            entries = []
            for grade in grades:
                for criterion in grade.graded_criteria:
                    if criterion.criterion == criterion_name:
                        entries.append(criterion)
                        break

            if not entries:
                continue

            # Graders should agree on max_score; the most common value is the
            # criterion's scale. A score out of another max_score is not on
            # that scale, so it is left out rather than averaged in, and a
            # consistency warning names every score left out. With no single
            # most common value there is no agreed scale to keep.
            max_scores = [entry.max_score for entry in entries]
            counts = {value: max_scores.count(value) for value in max_scores}
            top = max(counts.values())
            leaders = sorted(value for value, count in counts.items() if count == top)
            if len(leaders) > 1:
                raise ConfigurationError(
                    f"Graders disagree on the max_score of '{criterion_name}' "
                    f"with no majority ({', '.join(str(v) for v in leaders)}); "
                    "the scores cannot be combined."
                )
            max_score = leaders[0]
            scores = [entry.score for entry in entries if entry.max_score == max_score]
            dropped = [
                f"{entry.score}/{entry.max_score}"
                for entry in entries
                if entry.max_score != max_score
            ]
            if dropped:
                consistency_warnings.append(
                    f"'{criterion_name}': {len(dropped)} of {len(entries)} "
                    f"scores left out, not on the agreed max_score "
                    f"{max_score}: {', '.join(dropped)}"
                )

            if method == "median":
                aggregated_score = GradeAggregator._calculate_median(scores)
            elif method == "mean":
                aggregated_score = round(GradeAggregator._calculate_mean(scores))
            elif method == "trimmed_mean":
                aggregated_score = round(
                    GradeAggregator._calculate_trimmed_mean(scores)
                )
            else:
                # robust_median, the only method left after the check above.
                aggregated_score = GradeAggregator._calculate_robust_median(scores)

            if len(scores) > 1:
                consistency = GradeAggregator._calculate_consistency(scores)
                if consistency < consistency_threshold:
                    consistency_warnings.append(
                        f"Low consistency for '{criterion_name}' (consistency: {consistency:.2f})"
                    )

            aggregated_criterion = GradingCriterion(
                criterion=criterion_name,
                score=aggregated_score,
                max_score=max_score,
                justification=f"Aggregated from {len(scores)} evaluations using {method} method.",
            )
            aggregated_criteria.append(aggregated_criterion)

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
        )

    @staticmethod
    def aggregate_from_json(
        json_list: List[str], method: str = "median", consistency_threshold: float = 0.7
    ) -> FinalGrade:
        """Read FinalGrade JSON strings and aggregate the ones that validate.

        Each entry is read as the grading tools read a model's grade, by the
        core decoder (read_leading_json: a markdown fence and trailing prose
        are allowed, an invalid backslash escape such as LaTeX is read as a
        literal backslash, and a repeated key is refused), then validated as
        a FinalGrade. An entry that is not text, that the reader refuses, or
        that does not validate is logged and left out.

        Args:
            json_list: JSON strings, each a serialized FinalGrade.
            method: Aggregation method, as for aggregate.
            consistency_threshold: As for aggregate.

        Returns:
            The aggregated FinalGrade.

        Raises:
            ConfigurationError: when no entry is a valid grade, or as
                aggregate raises.
        """
        grades = []
        for position, json_str in enumerate(json_list):
            if not exact_isinstance(json_str, str):
                logger.warning(
                    "Grade %d left out: it is %s, not text.",
                    position,
                    type(json_str).__name__,
                )
                continue
            try:
                data, _ = read_leading_json(json_str)
                grades.append(FinalGrade.model_validate(data))
            except (PlannerParseError, ValidationError) as exc:
                logger.warning(
                    "Grade %d left out: %s: %s",
                    position,
                    exception_type_name(exc),
                    exception_text(exc),
                )

        if not grades:
            raise ConfigurationError("No valid grades found in JSON list")

        return GradeAggregator.aggregate(grades, method, consistency_threshold)

    @staticmethod
    def calculate_grade_statistics(
        grades: List[FinalGrade],
    ) -> Dict[str, Dict[str, float]]:
        """Return mean, median, min, max, and count of scores per criterion.

        Every grade must grade the same criteria; the mapping lists them in
        the order the first grade does.

        Args:
            grades: FinalGrade objects to summarize.

        Returns:
            A mapping of criterion name to its statistics.

        Raises:
            ConfigurationError: when two grades grade different criteria.
        """
        stats = {}

        all_criteria = _shared_criteria(grades) if grades else []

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
    def _calculate_consistency(scores: List[int]) -> float:
        """Calculate consistency score (1.0 = perfect consistency, 0.0 = no consistency)."""
        if len(scores) <= 1:
            return 1.0

        mean_score = sum(scores) / len(scores)
        variance = sum((score - mean_score) ** 2 for score in scores) / len(scores)
        std_dev = variance**0.5

        # Scale the spread by the score range so 1.0 means perfect agreement.
        max_possible_std = (
            max(scores) - min(scores) if max(scores) != min(scores) else 1
        )
        consistency = max(0.0, 1.0 - (std_dev / max_possible_std))

        return consistency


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
            exception_text(e),
        )
        return f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\nFailed to aggregate grades: {exception_text(e)}"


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

    A pass that raises is logged and the next pass runs; a pass that
    returns no text is left out.

    Returns:
        The aggregated FinalGrade.

    Raises:
        ConfigurationError: when no pass produced a grade (every pass raised
            or returned no text; chained from the last raise), or when the
            grades cannot be aggregated (none validates as a FinalGrade, or
            the graders disagree on a criterion's max_score with no
            majority). A grade is never made up for a run that has none.
    """

    set_global_seed(42)

    results = []
    last_failure: Optional[Exception] = None
    for i in range(num_runs):
        try:
            result = await grading_function(submission, rubric)
            if result and result.strip():
                results.append(result)
        except Exception as e:
            last_failure = e
            logger.warning(
                "Grading attempt %d failed: %s: %s",
                i + 1,
                exception_type_name(e),
                exception_text(e),
            )
            continue

    if not results:
        raise ConfigurationError(
            f"No grade was produced: none of the {num_runs} grading passes "
            "returned a grade."
        ) from last_failure

    return GradeAggregator.aggregate_from_json(
        results,
        method=aggregation_method,
        consistency_threshold=consistency_threshold,
    )
