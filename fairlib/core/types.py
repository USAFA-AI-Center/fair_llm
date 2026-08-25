"""General-purpose data types shared across the framework, such as the RAG Document."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Document:
    """One chunk of text plus metadata, the unit of retrieval in RAG pipelines.

    Attributes:
        page_content: The text of the chunk.
        metadata: Arbitrary metadata such as the source file or page number.
    """

    def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None):
        """Store the content; a missing metadata mapping becomes an empty dict."""
        self.page_content = page_content
        self.metadata = metadata or {}

    def __str__(self) -> str:
        """Short representation for logs: the first 50 characters plus metadata."""
        return (
            f"Document(content='{self.page_content[:50]}...', metadata={self.metadata})"
        )


# Structured grading output for the autograder tools.


class GradingCriterion(BaseModel):
    """One criterion in a grading rubric."""

    criterion: str = Field(
        ...,
        description="The name of the grading criterion (e.g., 'Thesis Statement', 'Code Correctness').",
    )
    score: int = Field(
        ..., description="The score awarded for this criterion (out of the max score)."
    )
    max_score: int = Field(
        ..., description="The maximum possible score for this criterion."
    )
    justification: str = Field(
        ...,
        description="A detailed justification for the score, citing specific examples from the submission.",
    )


class FinalGrade(BaseModel):
    """The complete structured grade for a submission."""

    graded_criteria: List[GradingCriterion] = Field(
        ..., description="A list of all graded criteria from the rubric."
    )
    overall_feedback: str = Field(
        ...,
        description="A high-level summary of the submission's strengths and areas for improvement.",
    )
    final_score: int = Field(
        ..., description="The sum of all scores from the graded criteria."
    )
