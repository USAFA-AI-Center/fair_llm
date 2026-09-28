"""General-purpose data types shared across the framework, such as the RAG Document."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError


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
    """One criterion in a grading rubric.

    Validation holds 0 <= score <= max_score, both whole numbers; a score
    outside that range is a validation error, never clamped.
    """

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

    @model_validator(mode="after")
    def _score_within_bounds(self) -> "GradingCriterion":
        """Refuse a negative score or one above max_score."""
        if self.score < 0:
            raise PydanticCustomError(
                "grading_score_negative",
                "The score {score} is negative; a score lies between 0 and max_score.",
                {"score": self.score},
            )
        if self.score > self.max_score:
            raise PydanticCustomError(
                "grading_score_above_max",
                "The score {score} is above its max_score {max_score}; a "
                "score lies between 0 and max_score.",
                {"score": self.score, "max_score": self.max_score},
            )
        return self


class FinalGrade(BaseModel):
    """The complete structured grade for a submission.

    Validation holds final_score equal to the sum of the criterion scores,
    exactly and with no tolerance (the scores are whole numbers); an empty
    rubric totals 0. A grade whose declared total drifts from its own
    breakdown is a validation error, so a grading tool regenerates it
    rather than reporting either number.
    """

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

    @model_validator(mode="after")
    def _total_is_the_criteria_sum(self) -> "FinalGrade":
        """Refuse a final_score that is not the sum of the criterion scores."""
        total = sum(item.score for item in self.graded_criteria)
        if self.final_score != total:
            raise PydanticCustomError(
                "grading_total_mismatch",
                "final_score {final_score} is not the sum of the criterion "
                "scores ({total}); final_score must equal that sum.",
                {"final_score": self.final_score, "total": total},
            )
        return self
