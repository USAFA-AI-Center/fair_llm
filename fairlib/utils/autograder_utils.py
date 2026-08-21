# fairlib.utils.autograder_utils.py
"""
Shared utilities for the multi-agent autograder framework.

This module contains shared, reusable components for both the essay and
programming autograders. Centralizing common logic keeps the overall framework
modular, maintainable, and easier to extend, and ensures that improvements to
core functionality benefit all tools that use them.

Components:

- RAG knowledge base setup: a function to create and populate a vector store
  from course materials, used for context-aware grading.
- Pydantic schemas: data models (GradingCriterion, FinalGrade) that provide a
  standardized, structured format for grading output.
- Agent factory: a helper function (create_agent) that simplifies agent
  instantiation by encapsulating their standard setup.
- Reporting: a function (format_report) that turns the final structured JSON
  grade into a human-readable text report.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional, Dict

from pydantic import ValidationError

# Framework imports
from fairlib.core.errors import ConfigurationError
from fairlib.core.text_hygiene import (
    collapse_untrusted_text,
    log_safe,
    strip_invisible_text,
)
from fairlib.core.types import Document, FinalGrade, GradingCriterion
from fairlib.utils.document_processor import DocumentProcessor

from fairlib import (
    AgentEventBus,
    SimpleAgent,
    ReActPlanner,
    ToolRegistry,
    ToolExecutor,
    SentenceTransformerEmbedder,
    ChromaDBVectorStore,
    LongTermMemory,
    WorkingMemory,
)

# Chroma is optional; setup_knowledge_base will error if missing.

try:
    import chromadb
    _CHROMA_AVAILABLE = True
except Exception:
    chromadb = None
    _CHROMA_AVAILABLE = False

logger = logging.getLogger(__name__)

# Bounds for untrusted text rendered into a grade report or its log line: the
# graded file name and the grading model's output (the raw string and, on the
# success path, the parsed feedback and per-criterion prose). A short label
# (name, criterion) collapses to one bounded line; a prose field keeps its
# line structure for a human reader but strips invisible characters and is
# length-bounded.
_MAX_REPORT_NAME_CHARS = 200
_MAX_RAW_OUTPUT_CHARS = 2000


def _safe_display(text: object) -> str:
    """Render untrusted prose for a grade report: invisible-stripped and
    length-bounded, keeping newlines as legitimate structure.

    The input is sliced before stripping so the scan cost is bounded by the
    output cap, not by the length of a hostile input. strip_invisible_text
    itself carries no length bound, so a caller that hands it a large model
    completion would otherwise pay a scan proportional to that completion.
    """
    return strip_invisible_text(str(text)[: _MAX_RAW_OUTPUT_CHARS * 10])[
        :_MAX_RAW_OUTPUT_CHARS
    ]


# ------------------------------------------------------------------------------
# RAG Knowledge Base Setup
# ------------------------------------------------------------------------------

def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """
    Creates and populates a RAG knowledge base from course materials.
    This enables agents to perform fact-checking against course-specific context.
    This method uses the ChromaDBVectorStore backend.
    """
    if not _CHROMA_AVAILABLE or chromadb is None:
        logger.error("Cannot set up knowledge base because `chromadb` is not installed.")
        return None

    logger.info("Setting up course knowledge base from: %s", materials_path)
    try:
        # 1) Parse + chunk with DocumentProcessor
        dp = DocumentProcessor({"files_directory": materials_path})
        docs: List[Document] = dp.load_documents_from_folder(materials_path)
        if not docs:
            logger.warning("No course materials found to build knowledge base.")
            return None

        # 2) Embedder
        embedder = SentenceTransformerEmbedder()

        # 3) Chroma vector store (in-memory client by default)
        chroma_client = chromadb.Client()
        vector_store = ChromaDBVectorStore(
            client=chroma_client,
            collection_name="course_kb",
            embedder=embedder
        )

        # 4) Ingest Documents into Chroma (the store embeds and stores them)
        vector_store.add_documents(docs)

        # 5) Wrap in LongTermMemory
        long_term_memory = LongTermMemory(vector_store)
        logger.info("Knowledge base created successfully with %d chunks.", len(docs))
        return long_term_memory

    except Exception as e:
        logger.error(f"Failed to set up knowledge base: {e}", exc_info=True)
        return None


# ------------------------------------------------------------------------------
# Pydantic Schemas for Standardized Grading
# ------------------------------------------------------------------------------
# Note: GradingCriterion and FinalGrade are now imported from fairlib.core.types


# ------------------------------------------------------------------------------
# Agent Factory
# ------------------------------------------------------------------------------

def create_agent(
    llm,
    role_description: str,
    tools: Optional[List] = None,
    stateless: bool = False,
    events: Optional[AgentEventBus] = None,
) -> SimpleAgent:
    """Helper factory to simplify agent creation.

    Encapsulates the standard setup for a SimpleAgent, ensuring
    consistency. A toolless agent gets a ToolExecutor over an empty
    ToolRegistry, which SimpleAgent requires. Stateless suits committee
    workers whose every delegation must be planned fresh; passing events
    shares one bus across the agent and its executor so tool events land
    where the caller's subscribers listen.
    """
    tool_registry = ToolRegistry()
    for tool in tools or []:
        tool_registry.register_tool(tool)
    return SimpleAgent(
        llm,
        ReActPlanner(llm, tool_registry),
        ToolExecutor(tool_registry, events=events),
        WorkingMemory(),
        stateless=stateless,
        role_description=role_description,
        events=events,
    )


# ------------------------------------------------------------------------------
# Reporting Utility
# ------------------------------------------------------------------------------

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
    safe_name = collapse_untrusted_text(filename, _MAX_REPORT_NAME_CHARS)
    safe_raw = _safe_display(grade_json_str)
    try:
        raw_data = json.loads(grade_json_str)

        # A model that answers with a bare score or list parses as JSON but
        # is not an evaluation; report that plainly instead of letting the
        # membership test below raise a misleading TypeError.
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

        # The rubric aligner tools return GradeResult, which nests the
        # FinalGrade under a single "grade" key. A manager that echoes the
        # tool observation verbatim hands us that shape, so unwrap it
        # before validating against FinalGrade.
        if set(raw_data) == {"grade"} and isinstance(raw_data["grade"], dict):
            raw_data = raw_data["grade"]

        data: FinalGrade = FinalGrade.model_validate(raw_data)

        report_lines = [f"GRADE REPORT FOR: {safe_name}\n", "=" * 40]

        total_max_score = sum(item.max_score for item in data.graded_criteria)
        # The itemized criteria are the ground truth for the total. The
        # model also declares final_score, but its arithmetic can drift
        # from its own breakdown, so the report derives the sum instead of
        # echoing the declared value.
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
            safe_criterion = collapse_untrusted_text(
                item.criterion, _MAX_REPORT_NAME_CHARS
            )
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
            log_safe(str(e), max_chars=500),
            log_safe(grade_json_str, max_chars=500),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not validate the final AI evaluation against the expected format. Details: {e}\n\n"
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
        logger.error(
            "Could not parse the final JSON evaluation for %s. Error: %s. "
            "Raw output: %s",
            safe_name,
            log_safe(str(e), max_chars=500),
            log_safe(grade_json_str, max_chars=500),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not parse the final AI evaluation. Details: {e}\n\n"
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
        # caller. The unexpected type is logged (log_safe) so a genuine code
        # defect stays visible rather than being silently swallowed.
        logger.error(
            "Unexpected error rendering the grade report for %s: %s: %s",
            safe_name,
            type(e).__name__,
            log_safe(str(e), max_chars=500),
        )
        return (
            f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\n"
            f"Could not render the AI evaluation.\n\n"
            f"Raw Output:\n{safe_raw}"
        )


# ------------------------------------------------------------------------------
# Grade Aggregator
# ------------------------------------------------------------------------------

class GradeAggregator:
    """A utility class for aggregating multiple grades using various statistical methods."""
    
    @staticmethod
    def aggregate(grades: List[FinalGrade], method: str = "median", consistency_threshold: float = 0.7) -> FinalGrade:
        """
        Aggregate multiple grades using the specified method.
        
        Args:
            grades: List of FinalGrade objects to aggregate
            method: Aggregation method ("median", "mean", "trimmed_mean", "robust_median")
            consistency_threshold: Threshold for consistency warnings (0.0 to 1.0)
            
        Returns:
            FinalGrade: Aggregated grade
        """
        if not grades:
            raise ConfigurationError("No grades provided for aggregation")
            
        if method not in ["median", "mean", "trimmed_mean", "robust_median"]:
            raise ConfigurationError(f"Unsupported aggregation method: {method}")
            
        # Get all unique criteria
        all_criteria = set()
        for grade in grades:
            for criterion in grade.graded_criteria:
                all_criteria.add(criterion.criterion)
        
        aggregated_criteria = []
        consistency_warnings = []
        
        for criterion_name in all_criteria:
            # Collect scores for this criterion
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
                
            # Calculate aggregated score
            if method == "median":
                aggregated_score = GradeAggregator._calculate_median(scores)
            elif method == "mean":
                aggregated_score = round(GradeAggregator._calculate_mean(scores))
            elif method == "trimmed_mean":
                aggregated_score = round(GradeAggregator._calculate_trimmed_mean(scores))
            elif method == "robust_median":
                aggregated_score = GradeAggregator._calculate_robust_median(scores)
            
            # Use the most common max_score
            max_score = max(set(max_scores), key=max_scores.count)
            
            # Check consistency
            if len(scores) > 1:
                consistency = GradeAggregator._calculate_consistency(scores)
                if consistency < consistency_threshold:
                    consistency_warnings.append(f"Low consistency for '{criterion_name}' (consistency: {consistency:.2f})")
            
            # Create aggregated criterion
            aggregated_criterion = GradingCriterion(
                criterion=criterion_name,
                score=aggregated_score,
                max_score=max_score,
                justification=f"Aggregated from {len(scores)} evaluations using {method} method."
            )
            aggregated_criteria.append(aggregated_criterion)
        
        # Calculate final score
        final_score = sum(criterion.score for criterion in aggregated_criteria)
        
        # Create overall feedback
        feedback_parts = []
        if consistency_warnings:
            feedback_parts.append("CONSISTENCY WARNINGS:")
            feedback_parts.extend(consistency_warnings)
            feedback_parts.append("")
        
        feedback_parts.append(f"Aggregated grade from {len(grades)} evaluations using {method} method.")
        
        overall_feedback = "\n".join(feedback_parts)
        
        return FinalGrade(
            graded_criteria=aggregated_criteria,
            overall_feedback=overall_feedback,
            final_score=final_score
        )
    
    @staticmethod
    def aggregate_from_json(json_list: List[str], method: str = "median", consistency_threshold: float = 0.7) -> FinalGrade:
        """
        Aggregate grades from JSON strings.
        
        Args:
            json_list: List of JSON strings representing FinalGrade objects
            method: Aggregation method
            consistency_threshold: Threshold for consistency warnings
            
        Returns:
            FinalGrade: Aggregated grade
        """
        grades = []
        for json_str in json_list:
            try:
                if json_str.strip() == "invalid json" or json_str.strip().startswith('{"error":'):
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
    def calculate_grade_statistics(grades: List[FinalGrade]) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistics for each criterion across grades.
        
        Args:
            grades: List of FinalGrade objects
            
        Returns:
            Dict: Statistics for each criterion
        """
        stats = {}
        
        # Collect all criteria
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
                    "count": len(scores)
                }
        
        return stats
    
    @staticmethod
    def _calculate_median(scores: List[int]) -> int:
        """Calculate median of scores."""
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        if n % 2 == 0:
            return (sorted_scores[n//2 - 1] + sorted_scores[n//2]) // 2
        else:
            return sorted_scores[n//2]
    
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
            
        # Simple outlier detection using IQR
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        
        q1_idx = n // 4
        q3_idx = 3 * n // 4
        
        q1 = sorted_scores[q1_idx]
        q3 = sorted_scores[q3_idx]
        iqr = q3 - q1
        
        # Remove outliers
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
        std_dev = variance ** 0.5
        
        # Normalize consistency (higher std_dev = lower consistency)
        max_possible_std = max(scores) - min(scores) if max(scores) != min(scores) else 1
        consistency = max(0.0, 1.0 - (std_dev / max_possible_std))
        
        return consistency


# ------------------------------------------------------------------------------
# Aggregation and Formatting
# ------------------------------------------------------------------------------

def aggregate_and_format_report(json_list: List[str], filename: str, method: str = "median", consistency_threshold: float = 0.7) -> str:
    """
    Aggregate grades from JSON list and format as a report.
    
    Args:
        json_list: List of JSON strings representing FinalGrade objects
        filename: Name of the file being graded
        method: Aggregation method
        consistency_threshold: Threshold for consistency warnings
        
    Returns:
        str: Formatted report
    """
    try:
        aggregated_grade = GradeAggregator.aggregate_from_json(json_list, method, consistency_threshold)
        return format_report(aggregated_grade.model_dump_json(), filename)
    except Exception as e:
        # filename is untrusted (an uploaded name); collapse it to one
        # bounded line before it reaches the log or the returned report so a
        # newline cannot forge a log record or break the report frame.
        safe_name = collapse_untrusted_text(filename, _MAX_REPORT_NAME_CHARS)
        logger.error(
            "Failed to aggregate grades for %s: %s",
            safe_name,
            log_safe(str(e), max_chars=500),
        )
        return f"GRADE REPORT FOR: {safe_name}\n\n[ERROR]\nFailed to aggregate grades: {e}"


# ------------------------------------------------------------------------------
# Determinism Utilities
# ------------------------------------------------------------------------------

def set_global_seed(seed: Optional[int] = None):
    """
    Set global random seed for reproducibility.
    
    Args:
        seed: Random seed to use. If None, no seed is set.
    """
    import random
    import numpy as np
    
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        
        # Try to set PyTorch seed if available
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except ImportError:
            pass


def configure_llm_deterministic(llm, temperature: float = 0.0, top_p: float = 1.0, seed: Optional[int] = None):
    """
    Configure an LLM for deterministic behavior.
    
    Args:
        llm: LLM instance to configure
        temperature: Temperature setting (0.0 for deterministic)
        top_p: Top-p setting (1.0 for deterministic)
        seed: Random seed
    """
    # Set basic parameters
    llm.temperature = temperature
    llm.top_p = top_p
    if seed is not None:
        llm.seed = seed
    
    # Try to use configuration method if available
    if hasattr(llm, 'set_sampling_params'):
        llm.set_sampling_params(temperature=temperature, top_p=top_p, seed=seed)


# ------------------------------------------------------------------------------
# Consistent Grading
# ------------------------------------------------------------------------------

async def run_consistent_grading(
    grading_function,
    submission: str,
    rubric: str,
    num_runs: int = 3,
    aggregation_method: str = "robust_median",
    consistency_threshold: float = 0.7
) -> FinalGrade:
    """
    Run grading multiple times and aggregate results for consistency.
    
    Args:
        grading_function: Async function that takes (submission, rubric) and returns JSON string
        submission: Submission to grade
        rubric: Grading rubric
        num_runs: Number of times to run grading
        aggregation_method: Method to aggregate results
        consistency_threshold: Threshold for consistency warnings
        
    Returns:
        FinalGrade: Aggregated grade
    """
    
    # Set deterministic seed for reproducibility
    set_global_seed(42)
    
    results = []
    for i in range(num_runs):
        try:
            result = await grading_function(submission, rubric)
            if result and result.strip():
                results.append(result)
        except Exception as e:
            logger.warning(f"Grading attempt {i+1} failed: {e}")
            continue
    
    if not results:
        # Return fallback grade if all attempts failed
        return FinalGrade(
            graded_criteria=[],
            overall_feedback="All grading attempts failed",
            final_score=0
        )
    
    try:
        # Aggregate results
        aggregated_grade = GradeAggregator.aggregate_from_json(
            results, 
            method=aggregation_method, 
            consistency_threshold=consistency_threshold
        )
        return aggregated_grade
    except Exception as e:
        logger.error(f"Failed to aggregate grading results: {e}")
        # Return fallback grade
        return FinalGrade(
            graded_criteria=[],
            overall_feedback=f"Failed to aggregate results: {e}",
            final_score=0
        )