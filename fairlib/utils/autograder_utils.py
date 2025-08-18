# utils/autograder_utils.py
"""
================================================================================
            Shared Utilities for the Multi-Agent Autograder Framework
================================================================================

**Purpose:**
This module contains shared, reusable components for both the essay and programming
autograders. By centralizing common logic, we make the overall framework more
modular, maintainable, and easier to extend. This approach prevents code
duplication and ensures that improvements to core functionalities benefit all
tools that use them.

**Components:**
- **DocumentLoader:** A generic class to load text from various file formats
  (`.txt`, `.docx`, `.pdf`, and common source code files).
- **RAG Knowledge Base Setup:** A function to create and populate a vector store
  from course materials, used for context-aware grading.
- **Pydantic Schemas:** Data models (`GradingCriterion`, `FinalGrade`) that
  provide a standardized, structured format for grading output, ensuring
  consistency.
- **Agent Factory:** A helper function (`create_agent`) to simplify the
  instantiation of agents, encapsulating their standard setup.
- **Reporting:** A function (`format_report`) to turn the final structured
  JSON grade into a human-readable text report.
"""
import json
import logging
import os
import random
import statistics
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

# --- Optional Dependency Handling ---
# This block ensures that if optional libraries are missing, the program
# informs the user with a helpful message instead of crashing unexpectedly.
try:
    import docx
except ImportError:
    print("WARNING: python-docx not found. To process .docx files, please run 'pip install python-docx'")
    docx = None

try:
    import pypdf
except ImportError:
    print("WARNING: pypdf not found. To process .pdf files, please run 'pip install pypdf'")
    pypdf = None

try:
    import chromadb
except ImportError:
    print("WARNING: chromadb not found. For RAG capabilities, please run 'pip install chromadb'")
    chromadb = None

# Optional scientific libraries for deterministic behavior
try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None

# --- Framework Imports ---
# Note: We import directly from the source modules here, as this is a utility
# module that might be used by the framework itself. Demo scripts, however,
# should prefer importing from the central `fairlib` API.
from fairlib import (
    Document,
    SimpleAgent,
    ReActPlanner,
    ToolRegistry,
    ToolExecutor,
    SentenceTransformerEmbedder,
    ChromaDBVectorStore,
    LongTermMemory,
    SimpleRetriever,
    WorkingMemory
)

logger = logging.getLogger(__name__)

# --- Perception Module: Document Loading ---
class DocumentLoader:
    """Handles loading and extracting text content from various file formats."""
    # A class attribute defining all file extensions this loader can process.
    SUPPORTED_EXTENSIONS = ['.txt', '.py', '.js', '.java', '.c', '.cpp', '.md', '.pdf', '.docx']

    @staticmethod
    def load_file_content(file_path: Path) -> Optional[str]:
        """
        Loads text content from a single file, supporting various extensions.
        Includes robust error handling for file operations and missing libraries.
        """
        # Immediately reject files with unsupported extensions.
        if file_path.suffix not in DocumentLoader.SUPPORTED_EXTENSIONS:
            logger.warning(f"Skipping unsupported file type: {file_path.name}")
            return None
            
        try:
            content = ""
            # Handle PDF files, checking if the required library is available.
            if file_path.suffix == '.pdf':
                if not pypdf:
                    logger.error(f"Cannot process PDF {file_path.name}, pypdf library is not installed.")
                    return None
                with open(file_path, 'rb') as f:
                    reader = pypdf.PdfReader(f)
                    content = "\n".join(page.extract_text() for page in reader.pages)
            # Handle DOCX files, checking for its library.
            elif file_path.suffix == '.docx':
                if not docx:
                    logger.error(f"Cannot process DOCX {file_path.name}, python-docx library is not installed.")
                    return None
                doc = docx.Document(file_path)
                content = "\n".join(para.text for para in doc.paragraphs)
            # A general-purpose handler for all other text-based formats.
            else:
                # Using errors='ignore' is a fallback for files with potential encoding issues.
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            
            if content:
                logger.info(f"Successfully loaded content from: {file_path.name}")
                return content
            else:
                logger.warning(f"No content extracted from {file_path.name}. File might be empty.")
                return None
        except Exception as e:
            # Catch-all for any other unexpected errors during file processing.
            logger.error(f"Failed to load or parse {file_path.name}: {e}", exc_info=True)
            return None

    @staticmethod
    def load_directory(directory_path: str) -> List[Document]:
        """Loads all supported documents from a specified directory."""
        dir_path = Path(directory_path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        loaded_docs = []
        for file_path in dir_path.iterdir():
            if file_path.is_file():
                content = DocumentLoader.load_file_content(file_path)
                if content:
                    # Wraps the extracted text in the framework's `Document` object.
                    doc = Document(page_content=content, metadata={"source": str(file_path)})
                    loaded_docs.append(doc)
                else:
                    # Log if load_file_content returned None (either skipped unsupported or failed)
                    # load_file_content already logs warnings/errors for specific reasons.
                    logger.debug(f"Skipping file {file_path.name} as no content was loaded.")

        return loaded_docs

# --- RAG Knowledge Base Setup ---
def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """
    Creates and populates a RAG knowledge base from course materials.
    This enables agents to perform fact-checking against course-specific context.
    """
    if not chromadb:
        logger.error("Cannot set up knowledge base because chromadb is not installed.")
        return None
        
    logger.info("Setting up course knowledge base...")
    try:
        course_docs = DocumentLoader.load_directory(materials_path)
        if not course_docs:
            logger.warning("No course materials found to build knowledge base.")
            return None
        
        embedder = SentenceTransformerEmbedder()
        # Using an in-memory ChromaDB client for simplicity. For a production system
        # that needs to persist the knowledge base, you would configure a persistent client.
        chroma_client = chromadb.Client()
        vector_store = ChromaDBVectorStore(client=chroma_client, collection_name="course_kb", embedder=embedder)

        long_term_memory = LongTermMemory(vector_store)
        doc_contents = [doc.page_content for doc in course_docs]
        long_term_memory.vector_store.add_documents(doc_contents)
        
        logger.info(f"✅ Knowledge base created successfully with {len(course_docs)} documents.")
        return long_term_memory
    except Exception as e:
        logger.error(f"Failed to set up knowledge base: {e}", exc_info=True)
        return None

# --- Pydantic Schemas for Standardized Grading ---
# These models enforce a consistent, structured output from the grading agents,
# which is crucial for reliability and for programmatic use of the results.
class GradingCriterion(BaseModel):
    """A Pydantic model for a single criterion in a grading rubric."""
    criterion: str = Field(..., description="The name of the grading criterion (e.g., 'Thesis Statement', 'Code Correctness').")
    score: int = Field(..., description="The score awarded for this criterion (out of the max score).")
    max_score: int = Field(..., description="The maximum possible score for this criterion.")
    justification: str = Field(..., description="A detailed justification for the score, citing specific examples from the submission.")

class FinalGrade(BaseModel):
    """The main Pydantic model representing the complete, structured grade for a submission."""
    graded_criteria: List[GradingCriterion] = Field(..., description="A list of all graded criteria from the rubric.")
    overall_feedback: str = Field(..., description="A high-level summary of the submission's strengths and areas for improvement.")
    final_score: int = Field(..., description="The sum of all scores from the graded criteria.")

# --- Determinism Utilities ---
def set_global_seed(seed: Optional[int]) -> None:
    """Sets seeds across common libraries for reproducible behavior when possible."""
    if seed is None:
        return
    try:
        os.environ["PYTHONHASHSEED"] = str(seed)
    except Exception:
        pass
    try:
        random.seed(seed)
    except Exception:
        pass
    if np is not None:
        try:
            np.random.seed(seed)
        except Exception:
            pass
    if torch is not None:
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            # Make PyTorch more deterministic when feasible
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def configure_llm_deterministic(llm, temperature: float = 0.0, top_p: float = 1.0, seed: Optional[int] = None) -> None:
    """
    Best-effort configuration of an LLM object for deterministic sampling.
    Tries common attribute and method names but never raises on failure.
    """
    # Global seeds first
    set_global_seed(seed)

    # Try common parameter attributes
    for attr, value in ("temperature", temperature), ("top_p", top_p), ("seed", seed):
        if value is None:
            continue
        try:
            if hasattr(llm, attr):
                setattr(llm, attr, value)
        except Exception:
            pass

    # Try common configuration methods
    for method_name in ("set_sampling_params", "configure", "set_parameters", "set_config"):
        try:
            method = getattr(llm, method_name, None)
            if callable(method):
                params: Dict[str, object] = {"temperature": temperature, "top_p": top_p}
                if seed is not None:
                    params["seed"] = seed
                method(**params)
                break
        except Exception:
            # If a specific method fails, silently continue to others
            continue

# --- Agent Factory ---
def create_agent(llm, role_description, tools=None):
    """
    Helper factory to simplify agent creation.
    Encapsulates the standard setup for a SimpleAgent, ensuring consistency.
    """
    tool_registry = ToolRegistry()
    if tools:
        for tool in tools:
            tool_registry.register_tool(tool)
    
    planner = ReActPlanner(llm, tool_registry)
    executor = ToolExecutor(tool_registry) if tools else None
    # Each agent gets its own short-term memory to avoid contaminating context
    # between different agent runs or different submissions.
    memory = WorkingMemory() 
    
    # Encourage deterministic behavior by default where possible
    try:
        env_seed = os.getenv("FAIRLLM_SEED")
        seed_value = int(env_seed) if env_seed is not None else None
        configure_llm_deterministic(llm, temperature=0.0, top_p=1.0, seed=seed_value)
    except Exception:
        # Never fail agent creation due to sampling configuration
        pass

    agent = SimpleAgent(llm, planner, executor, memory)
    agent.role_description = role_description
    return agent

# --- Reporting Utility ---
def format_report(grade_json_str: str, filename: str) -> str:
    """Formats the final JSON grade into a human-readable report."""
    try:
        # First, attempt to load as generic JSON to check for the specific 'error' key
        raw_data = json.loads(grade_json_str)

        # Handle cases where the agent returns an error in the JSON
        if "error" in raw_data:
            return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\n{raw_data['error']}"

        # If no error key, attempt to parse using the Pydantic model for validation
        # This ensures the structure matches the expected FinalGrade schema
        data: FinalGrade = FinalGrade.model_validate_json(grade_json_str)

        report_lines = [f"GRADE REPORT FOR: {filename}\n", "="*40]

        # Use the validated data from the Pydantic model
        total_max_score = sum(item.max_score for item in data.graded_criteria)
        final_score = data.final_score

        report_lines.append(f"FINAL SCORE: {final_score} / {total_max_score}\n")
        report_lines.append("**Overall Feedback:**")
        report_lines.append(data.overall_feedback)
        report_lines.append("\n**Rubric Breakdown:**")

        for item in data.graded_criteria:
            # Strip leading/trailing whitespace from justification for cleaner output
            report_lines.append(f"- {item.criterion} ({item.score}/{item.max_score}): {item.justification.strip()}")

        return "\n".join(report_lines)
    except ValidationError as e:
        # Handle cases where the JSON is valid but doesn't match the Pydantic schema
        logger.error(f"Could not validate the final JSON evaluation against schema for {filename}. Error: {e}. Raw output:\n{grade_json_str}")
        # Include the raw output in the error report for easier debugging
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not validate the final AI evaluation against the expected format. Details: {e}\n\nRaw Output:\n{grade_json_str}"
    except (json.JSONDecodeError, TypeError) as e:
        # If the final output from the agent isn't valid JSON, log it and create an error report.
        logger.error(f"Could not parse the final JSON evaluation for {filename}. Error: {e}. Raw output:\n{grade_json_str}")
        # Include the raw output in the error report for easier debugging
        return f"GRADE REPORT FOR: {filename}\n\n[ERROR]\nCould not parse the final AI evaluation. Details: {e}\n\nRaw Output:\n{grade_json_str}"


# --- Aggregation for Stable Grading ---
def _parse_final_grade(grade_input) -> FinalGrade:
    """Parses various inputs into a validated FinalGrade model."""
    if isinstance(grade_input, FinalGrade):
        return grade_input
    if isinstance(grade_input, dict):
        return FinalGrade(**grade_input)
    if isinstance(grade_input, str):
        # Fast path to check error payloads
        try:
            raw = json.loads(grade_input)
            if isinstance(raw, dict) and "error" in raw:
                raise ValueError(raw.get("error", "Unknown grading error"))
        except json.JSONDecodeError:
            # Fall through to pydantic parse which will raise a clearer error below
            pass
        return FinalGrade.model_validate_json(grade_input)
    raise TypeError("Unsupported grade input type for parsing")


class GradeAggregator:
    """Aggregates multiple FinalGrade results into a stable, robust final grade."""

    @staticmethod
    def aggregate(grades: List[FinalGrade], method: str = "median", consistency_threshold: float = 0.8) -> FinalGrade:
        """
        Aggregates multiple grades with enhanced consistency checking.
        
        Args:
            grades: List of FinalGrade objects to aggregate
            method: Aggregation method ("median", "mean", "trimmed_mean", "robust_median")
            consistency_threshold: Minimum agreement ratio for consistency check (0.0-1.0)
        """
        if not grades:
            raise ValueError("No grades provided for aggregation")

        # Collect all criteria by name across grades
        criteria_to_scores: Dict[str, List[int]] = {}
        criteria_to_max: Dict[str, int] = {}
        criteria_to_justifications: Dict[str, List[str]] = {}

        for grade in grades:
            for item in grade.graded_criteria:
                criterion_name = item.criterion
                scores = criteria_to_scores.setdefault(criterion_name, [])
                scores.append(int(item.score))
                # Keep the highest declared max_score for safety
                criteria_to_max[criterion_name] = max(criteria_to_max.get(criterion_name, 0), int(item.max_score))
                # Collect justifications
                if item.justification:
                    criteria_to_justifications.setdefault(criterion_name, []).append(item.justification.strip())

        # Aggregate per-criterion scores with consistency checking
        aggregated_items: List[GradingCriterion] = []
        consistency_warnings = []
        
        for criterion_name, scores in sorted(criteria_to_scores.items()):  # sorted for determinism
            max_score = criteria_to_max[criterion_name]
            
            # Check consistency
            if len(scores) > 1:
                score_variance = statistics.variance(scores) if len(scores) > 1 else 0
                score_range = max(scores) - min(scores)
                consistency_ratio = 1.0 - (score_range / max_score) if max_score > 0 else 1.0
                
                if consistency_ratio < consistency_threshold:
                    consistency_warnings.append(
                        f"Low consistency for '{criterion_name}': scores {scores} "
                        f"(consistency ratio: {consistency_ratio:.2f})"
                    )
            
            # Apply aggregation method
            if method == "median":
                agg_score = int(round(statistics.median(scores)))
            elif method == "mean":
                agg_score = int(round(statistics.fmean(scores)))
            elif method == "trimmed_mean":
                # 20% trimmed mean if enough samples, else fallback to mean
                if len(scores) >= 5:
                    k = max(1, int(0.2 * len(scores)))
                    trimmed = sorted(scores)[k:-k]
                    trimmed = trimmed if trimmed else scores
                    agg_score = int(round(statistics.fmean(trimmed)))
                else:
                    agg_score = int(round(statistics.fmean(scores)))
            elif method == "robust_median":
                # Use median but with outlier detection
                if len(scores) >= 3:
                    sorted_scores = sorted(scores)
                    q1_idx = len(sorted_scores) // 4
                    q3_idx = 3 * len(sorted_scores) // 4
                    iqr = sorted_scores[q3_idx] - sorted_scores[q1_idx]
                    lower_bound = sorted_scores[q1_idx] - 1.5 * iqr
                    upper_bound = sorted_scores[q3_idx] + 1.5 * iqr
                    
                    # Filter outliers
                    filtered_scores = [s for s in scores if lower_bound <= s <= upper_bound]
                    if filtered_scores:
                        agg_score = int(round(statistics.median(filtered_scores)))
                    else:
                        agg_score = int(round(statistics.median(scores)))
                else:
                    agg_score = int(round(statistics.median(scores)))
            else:
                raise ValueError(f"Unsupported aggregation method: {method}")

            # Select best justification using semantic similarity if available
            justifications = criteria_to_justifications.get(criterion_name, [])
            if justifications:
                # Use the most common justification, breaking ties lexicographically
                counts: Dict[str, int] = {}
                for j in justifications:
                    counts[j] = counts.get(j, 0) + 1
                max_count = max(counts.values())
                candidates = sorted([j for j, c in counts.items() if c == max_count])
                justification = candidates[0]
            else:
                justification = ""

            aggregated_items.append(GradingCriterion(
                criterion=criterion_name, 
                score=agg_score, 
                max_score=max_score, 
                justification=justification
            ))

        final_score = sum(item.score for item in aggregated_items)

        # Overall feedback: choose the most common; break ties lexicographically
        feedbacks = [g.overall_feedback.strip() for g in grades if g.overall_feedback]
        if feedbacks:
            counts: Dict[str, int] = {}
            for f in feedbacks:
                counts[f] = counts.get(f, 0) + 1
            max_count = max(counts.values())
            candidates = sorted([f for f, c in counts.items() if c == max_count])
            overall_feedback = candidates[0]
        else:
            overall_feedback = ""

        # Add consistency warnings to feedback if any
        if consistency_warnings:
            warning_text = "\n\nCONSISTENCY WARNINGS:\n" + "\n".join(consistency_warnings)
            overall_feedback += warning_text

        return FinalGrade(graded_criteria=aggregated_items, overall_feedback=overall_feedback, final_score=final_score)

    @staticmethod
    def aggregate_from_json(grade_json_list: List[str], method: str = "median", consistency_threshold: float = 0.8) -> FinalGrade:
        parsed = []
        for g in grade_json_list:
            try:
                parsed.append(_parse_final_grade(g))
            except Exception as e:
                logger.warning(f"Skipping invalid grade during aggregation: {e}")
        if not parsed:
            raise ValueError("No valid grades to aggregate")
        return GradeAggregator.aggregate(parsed, method=method, consistency_threshold=consistency_threshold)

    @staticmethod
    def calculate_grade_statistics(grades: List[FinalGrade]) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistical measures for each criterion across multiple grades.
        
        Returns:
            Dict mapping criterion names to statistics (mean, std, min, max, variance)
        """
        if not grades:
            return {}
        
        criteria_to_scores: Dict[str, List[int]] = {}
        
        for grade in grades:
            for item in grade.graded_criteria:
                criterion_name = item.criterion
                scores = criteria_to_scores.setdefault(criterion_name, [])
                scores.append(int(item.score))
        
        statistics_dict = {}
        for criterion_name, scores in criteria_to_scores.items():
            if len(scores) > 1:
                stats = {
                    "mean": statistics.fmean(scores),
                    "median": statistics.median(scores),
                    "std": statistics.stdev(scores),
                    "variance": statistics.variance(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "range": max(scores) - min(scores),
                    "count": len(scores)
                }
            else:
                stats = {
                    "mean": scores[0] if scores else 0,
                    "median": scores[0] if scores else 0,
                    "std": 0,
                    "variance": 0,
                    "min": scores[0] if scores else 0,
                    "max": scores[0] if scores else 0,
                    "range": 0,
                    "count": len(scores)
                }
            statistics_dict[criterion_name] = stats
        
        return statistics_dict


# Make the parse function accessible for testing
GradeAggregator._parse_final_grade = staticmethod(_parse_final_grade)


def aggregate_and_format_report(grade_json_list: List[str], filename: str, method: str = "median", consistency_threshold: float = 0.8) -> str:
    """Aggregates multiple JSON grades deterministically and returns a formatted report."""
    try:
        aggregated = GradeAggregator.aggregate_from_json(grade_json_list, method=method, consistency_threshold=consistency_threshold)
        return format_report(aggregated.model_dump_json(), filename)
    except Exception as e:
        error_payload = {"error": f"Failed to aggregate grades: {e}"}
        return format_report(json.dumps(error_payload), filename)


async def run_consistent_grading(grading_function, submission, rubric, num_runs: int = 3, 
                          method: str = "robust_median", consistency_threshold: float = 0.8,
                          max_retries: int = 2) -> FinalGrade:
    """
    Run multiple grading attempts and aggregate results for consistency.
    
    Args:
        grading_function: Async function that takes (submission, rubric) and returns grade JSON
        submission: The submission to grade
        rubric: The grading rubric
        num_runs: Number of grading attempts to make
        method: Aggregation method for combining results
        consistency_threshold: Minimum consistency ratio (0.0-1.0)
        max_retries: Maximum number of retries if consistency is too low
    
    Returns:
        Aggregated FinalGrade with consistency warnings if applicable
    """
    
    async def run_single_grade():
        try:
            return await grading_function(submission, rubric)
        except Exception as e:
            logger.error(f"Grading attempt failed: {e}")
            return json.dumps({"error": f"Grading failed: {e}"})
    
    # Run multiple grading attempts
    grades_json = []
    for attempt in range(num_runs):
        try:
            grade_json = await run_single_grade()
            grades_json.append(grade_json)
            logger.info(f"Completed grading attempt {attempt + 1}/{num_runs}")
        except Exception as e:
            logger.error(f"Failed grading attempt {attempt + 1}: {e}")
            continue
    
    if not grades_json:
        raise ValueError("All grading attempts failed")
    
    # Parse and check initial consistency
    try:
        parsed_grades = [GradeAggregator._parse_final_grade(g) for g in grades_json if not g.startswith('{"error"')]
        if len(parsed_grades) < 2:
            logger.warning("Insufficient successful grades for consistency checking")
            return parsed_grades[0] if parsed_grades else FinalGrade(
                graded_criteria=[],
                overall_feedback="All grading attempts failed",
                final_score=0
            )
        
        # Calculate statistics
        stats = GradeAggregator.calculate_grade_statistics(parsed_grades)
        
        # Check if we need to retry for better consistency
        needs_retry = False
        for criterion, stat in stats.items():
            if stat["range"] > 0 and stat["count"] > 1:
                consistency_ratio = 1.0 - (stat["range"] / max(stat["max_score"] for g in parsed_grades for c in g.graded_criteria if c.criterion == criterion))
                if consistency_ratio < consistency_threshold:
                    needs_retry = True
                    break
        
        # Retry if consistency is too low
        if needs_retry and len(grades_json) < num_runs + max_retries:
            logger.info("Low consistency detected, attempting additional grading runs")
            for retry in range(max_retries):
                try:
                    grade_json = await run_single_grade()
                    grades_json.append(grade_json)
                    logger.info(f"Completed retry attempt {retry + 1}")
                except Exception as e:
                    logger.error(f"Retry attempt {retry + 1} failed: {e}")
                    continue
        
        # Final aggregation
        return GradeAggregator.aggregate_from_json(grades_json, method=method, consistency_threshold=consistency_threshold)
        
    except Exception as e:
        logger.error(f"Failed to aggregate grades: {e}")
        # Return the first valid grade as fallback
        for grade_json in grades_json:
            try:
                return GradeAggregator._parse_final_grade(grade_json)
            except:
                continue
        raise ValueError("No valid grades could be processed")