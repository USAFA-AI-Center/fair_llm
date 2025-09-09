# fairlib.core.types.py
"""
This module defines fundamental, general-purpose data structures for the framework.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

class Document:
    """Represents a single chunk of text content."""
    def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None):
        self.page_content = page_content
        self.metadata = metadata or {}

    def __str__(self) -> str:
        return f"Document(content='{self.page_content[:50]}...', metadata={self.metadata})"

# --- Pydantic Schemas for Standardized Grading ---
# These models enforce a consistent, structured output from the grading agents.
# They are defined here as they are core data types for the autograder tools.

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
