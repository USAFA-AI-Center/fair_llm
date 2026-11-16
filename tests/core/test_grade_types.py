# tests/core/test_grade_types.py
"""The score invariants FinalGrade and GradingCriterion hold at validation."""

import json

import pytest
from pydantic import ValidationError

from fairlib.core.types import FinalGrade, GradingCriterion


def _criterion(score: int, max_score: int, name: str = "Thesis") -> GradingCriterion:
    return GradingCriterion(
        criterion=name, score=score, max_score=max_score, justification="Checked."
    )


class TestGradingCriterionBounds:
    """A criterion score lies in 0..max_score inclusive."""

    @pytest.mark.parametrize("score,max_score", [(0, 10), (10, 10), (7, 10), (0, 0)])
    def test_a_score_inside_the_bounds_validates(self, score, max_score):
        assert _criterion(score, max_score).score == score

    @pytest.mark.parametrize("score,max_score", [(18, 15), (105, 100), (11, 10)])
    def test_a_score_above_its_max_is_refused(self, score, max_score):
        with pytest.raises(ValidationError, match="above its max_score"):
            _criterion(score, max_score)

    def test_a_negative_score_is_refused(self):
        with pytest.raises(ValidationError, match="negative"):
            _criterion(-1, 10)

    def test_a_negative_max_score_is_refused(self):
        with pytest.raises(ValidationError):
            _criterion(0, -5)

    def test_a_nested_refusal_locates_the_criterion(self):
        """Inside a FinalGrade the error's location names the criterion index."""
        entry = {"criterion": "c", "max_score": 15, "justification": "j"}
        with pytest.raises(ValidationError) as caught:
            FinalGrade.model_validate(
                {
                    "graded_criteria": [
                        {**entry, "score": 5},
                        {**entry, "score": 18},
                    ],
                    "overall_feedback": "f",
                    "final_score": 23,
                }
            )
        assert caught.value.errors()[0]["loc"] == ("graded_criteria", 1)

    def test_json_validation_applies_the_same_bounds(self):
        with pytest.raises(ValidationError, match="above its max_score"):
            GradingCriterion.model_validate_json(
                '{"criterion": "c", "score": 18, "max_score": 15, "justification": "j"}'
            )


class TestFinalGradeTotal:
    """final_score equals the sum of the criterion scores exactly."""

    def test_a_total_equal_to_the_sum_validates(self):
        grade = FinalGrade(
            graded_criteria=[_criterion(8, 10), _criterion(7, 10, "Evidence")],
            overall_feedback="Good.",
            final_score=15,  # pyright: ignore[reportCallIssue]
        )
        assert grade.final_score == 15

    @pytest.mark.parametrize("declared", [14, 16, 55])
    def test_a_total_off_the_sum_is_refused(self, declared):
        with pytest.raises(ValidationError, match="sum of the criterion scores"):
            FinalGrade(
                graded_criteria=[_criterion(8, 10), _criterion(7, 10, "Evidence")],
                overall_feedback="Good.",
                final_score=declared,  # pyright: ignore[reportCallIssue]
            )

    @pytest.mark.parametrize("declared", [{}, {"final_score": 0}, {"final_score": 5}])
    def test_a_grade_with_no_criteria_is_refused(self, declared):
        with pytest.raises(ValidationError) as caught:
            FinalGrade(graded_criteria=[], overall_feedback="None.", **declared)
        (error,) = caught.value.errors(include_url=False, include_input=False)
        assert error["type"] == "grading_no_criteria"
        assert error["loc"] == ("graded_criteria",)
        assert "has no criteria" in error["msg"]

    def test_a_grade_with_no_criteria_is_refused_from_json(self):
        with pytest.raises(ValidationError, match="has no criteria"):
            FinalGrade.model_validate_json(
                '{"graded_criteria": [], "overall_feedback": "Looks fine."}'
            )

    def test_a_nested_criterion_over_its_max_is_refused(self):
        with pytest.raises(ValidationError, match="above its max_score"):
            FinalGrade.model_validate(
                {
                    "graded_criteria": [
                        {
                            "criterion": "c",
                            "score": 105,
                            "max_score": 100,
                            "justification": "j",
                        }
                    ],
                    "overall_feedback": "f",
                    "final_score": 105,
                }
            )


class TestFinalGradeDerivedTotal:
    """final_score is computed from the criteria; a grader never writes it."""

    def test_the_total_is_the_criteria_sum_when_none_is_supplied(self):
        grade = FinalGrade(
            graded_criteria=[_criterion(8, 10), _criterion(7, 10, "Evidence")],
            overall_feedback="Good.",
        )
        assert grade.final_score == 15

    def test_json_without_a_total_validates_to_the_sum(self):
        grade = FinalGrade.model_validate_json(
            '{"graded_criteria": [{"criterion": "c", "score": 4, "max_score": 5,'
            ' "justification": "j"}], "overall_feedback": "f"}'
        )
        assert grade.final_score == 4

    def test_the_schema_a_grader_fills_has_no_total(self):
        schema = FinalGrade.model_json_schema()
        assert "final_score" not in schema["properties"]
        assert "final_score" not in schema.get("required", [])
        assert set(schema["required"]) == {"graded_criteria", "overall_feedback"}

    def test_the_serialized_grade_carries_the_total_and_round_trips(self):
        grade = FinalGrade(
            graded_criteria=[_criterion(8, 10), _criterion(7, 10, "Evidence")],
            overall_feedback="Good.",
        )
        dumped = grade.model_dump()
        assert dumped["final_score"] == 15
        again = FinalGrade.model_validate_json(grade.model_dump_json())
        assert again.final_score == 15

    def test_a_supplied_total_off_the_sum_is_refused_from_json(self):
        with pytest.raises(ValidationError, match="sum of the criterion scores"):
            FinalGrade.model_validate_json(
                '{"graded_criteria": [{"criterion": "c", "score": 4,'
                ' "max_score": 5, "justification": "j"}],'
                ' "overall_feedback": "f", "final_score": 5}'
            )

    @pytest.mark.parametrize("supplied", [None, "4", 4.0, True])
    def test_a_supplied_total_that_is_not_the_whole_number_sum_is_refused(
        self, supplied
    ):
        with pytest.raises(ValidationError, match="sum of the criterion scores"):
            FinalGrade(
                graded_criteria=[_criterion(1, 5)],
                overall_feedback="f",
                final_score=supplied,  # pyright: ignore[reportCallIssue]
            )

    @pytest.mark.parametrize("supplied", [8.0, "8"])
    def test_a_supplied_total_read_as_a_whole_number_like_a_score_validates(
        self, supplied
    ):
        grade = FinalGrade(
            graded_criteria=[_criterion(8, 10)],
            overall_feedback="f",
            final_score=supplied,  # pyright: ignore[reportCallIssue]
        )
        assert grade.final_score == 8

    @pytest.mark.parametrize(
        "supplied,type_name",
        [(True, "bool"), (None, "NoneType"), (8.5, "float"), ("eight", "str")],
    )
    def test_a_supplied_total_that_is_not_a_whole_number_is_refused_by_type(
        self, supplied, type_name
    ):
        with pytest.raises(ValidationError) as caught:
            FinalGrade(
                graded_criteria=[_criterion(8, 10)],
                overall_feedback="f",
                final_score=supplied,  # pyright: ignore[reportCallIssue]
            )
        (error,) = caught.value.errors()
        assert error["type"] == "grading_total_not_whole"
        assert error["msg"] == (
            f"final_score is a {type_name}, not a whole number; final_score "
            "must equal the sum of the criterion scores (8)."
        )

    def test_a_whole_number_total_off_the_sum_names_the_mismatch(self):
        with pytest.raises(ValidationError) as caught:
            FinalGrade(
                graded_criteria=[_criterion(8, 10)],
                overall_feedback="f",
                final_score="7",  # pyright: ignore[reportCallIssue]
            )
        (error,) = caught.value.errors()
        assert error["type"] == "grading_total_mismatch"
        assert error["msg"].startswith("final_score 7 is not the sum")


@pytest.mark.parametrize("field", ["score", "max_score"])
@pytest.mark.parametrize("value", [True, False])
def test_a_bool_criterion_score_is_refused(field, value):
    data = {"criterion": "C", "score": 1, "max_score": 2, "justification": "j"}
    data[field] = value
    with pytest.raises(ValidationError, match="not a bool"):
        GradingCriterion.model_validate(data)


def test_a_mismatched_total_in_a_non_dict_mapping_is_refused():
    from types import MappingProxyType

    data = MappingProxyType(
        {
            "graded_criteria": [
                {"criterion": "C", "score": 2, "max_score": 5, "justification": "j"}
            ],
            "overall_feedback": "ok",
            "final_score": 4,
        }
    )
    with pytest.raises(ValidationError, match="not the sum"):
        FinalGrade.model_validate(data)


class TestFinalGradeCriterionNames:
    """Each criterion is graded once."""

    def test_a_repeated_criterion_name_is_refused(self):
        with pytest.raises(ValidationError) as caught:
            FinalGrade(
                graded_criteria=[_criterion(9, 10), _criterion(9, 10)],
                overall_feedback="Twice.",
            )
        (error,) = caught.value.errors(include_url=False, include_input=False)
        assert error["type"] == "grading_criterion_repeated"
        assert error["loc"] == ("graded_criteria",)
        assert "'Thesis'" in error["msg"]

    def test_a_repeated_name_is_refused_from_json(self):
        item = {"criterion": "a", "score": 1, "max_score": 2, "justification": "j"}
        with pytest.raises(ValidationError, match="graded more than once"):
            FinalGrade.model_validate_json(
                '{"graded_criteria": [%s, %s], "overall_feedback": "f"}'
                % (json.dumps(item), json.dumps(item))
            )

    def test_distinct_names_validate(self):
        grade = FinalGrade(
            graded_criteria=[_criterion(9, 10), _criterion(4, 5, "Evidence")],
            overall_feedback="Both.",
        )
        assert grade.final_score == 13
