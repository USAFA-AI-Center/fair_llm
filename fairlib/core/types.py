# <NOT_REVIEWED>
"""General-purpose data types shared across the framework, such as the RAG Document."""

from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)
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

# Marks a FinalGrade validated without a supplied total.
_NO_TOTAL = object()

# Reads a supplied final_score by the rule GradingCriterion.score is read.
_WHOLE_NUMBER = TypeAdapter(int)


class GradingCriterion(BaseModel):
    """One criterion in a grading rubric.

    Validation holds 0 <= score <= max_score, both whole numbers (8.0 and
    "8" read as 8, a bool is refused); a score outside that range is a
    validation error, never clamped.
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

    @field_validator("score", "max_score", mode="before")
    @classmethod
    def _not_a_bool(cls, value: Any) -> Any:
        """Refuse a bool: True and False are not scores."""
        if isinstance(value, bool):
            raise PydanticCustomError(
                "grading_score_not_whole",
                "A score is a whole number, not a bool ({value}).",
                {"value": value},
            )
        return value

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

    The total, final_score, is computed from the criterion scores; a grader
    writes the criteria and the overall feedback, never the total. A grade
    grades at least one criterion, and each criterion name appears once: an
    empty graded_criteria and a repeated name are refused. A final_score supplied at validation, such as one read
    back from a serialized grade, is read as a whole number the way a
    criterion score is (8.0 and "8" read as 8) and must equal that sum
    exactly or the grade is refused; a bool or any value that does not read
    as a whole number is refused naming its type.
    """

    graded_criteria: List[GradingCriterion] = Field(
        ..., description="A list of all graded criteria from the rubric."
    )
    overall_feedback: str = Field(
        ...,
        description="A high-level summary of the submission's strengths and areas for improvement.",
    )

    @field_validator("graded_criteria", mode="after")
    @classmethod
    def _each_criterion_once(
        cls, criteria: List[GradingCriterion]
    ) -> List[GradingCriterion]:
        """Refuse a grade with no criteria or a name that appears more than once."""
        if not criteria:
            raise PydanticCustomError(
                "grading_no_criteria",
                "The grade has no criteria; grade each criterion of the rubric.",
            )
        seen: set[str] = set()
        for item in criteria:
            if item.criterion in seen:
                raise PydanticCustomError(
                    "grading_criterion_repeated",
                    "The criterion {criterion} is graded more than once; "
                    "grade each criterion once.",
                    {"criterion": repr(item.criterion)},
                )
            seen.add(item.criterion)
        return criteria

    @model_validator(mode="wrap")
    @classmethod
    def _supplied_total_is_the_criteria_sum(
        cls, data: Any, handler: ModelWrapValidatorHandler["FinalGrade"]
    ) -> "FinalGrade":
        """Refuse a supplied final_score that is not the criteria sum."""
        supplied: Any = _NO_TOTAL
        if isinstance(data, Mapping) and "final_score" in data:
            data = dict(data)
            supplied = data.pop("final_score")
        grade = handler(data)
        if supplied is _NO_TOTAL:
            return grade
        total = grade.final_score
        whole: Optional[int] = None
        if not isinstance(supplied, bool):
            try:
                whole = _WHOLE_NUMBER.validate_python(supplied)
            except ValidationError:
                whole = None
        if whole is None:
            raise PydanticCustomError(
                "grading_total_not_whole",
                "final_score is a {type_name}, not a whole number; "
                "final_score must equal the sum of the criterion scores "
                "({total}).",
                {"type_name": type(supplied).__name__, "total": total},
            )
        if whole != total:
            raise PydanticCustomError(
                "grading_total_mismatch",
                "final_score {final_score} is not the sum of the criterion "
                "scores ({total}); final_score must equal that sum.",
                {"final_score": whole, "total": total},
            )
        return grade

    @computed_field
    @property
    def final_score(self) -> int:
        """The sum of the criterion scores."""
        return sum(item.score for item in self.graded_criteria)
