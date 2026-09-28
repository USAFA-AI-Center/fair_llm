# tests/modules/action/tools/test_grading_tool.py
"""Tests for the rubric-aligner grading tools.

Locks the MAL boundary contract: the tools hand Message objects to
AbstractChatModel.chat (never raw role/content dicts) and wrap the
validated grade in a GradeResult.
"""

import asyncio
import json

import pytest

from fairlib.core.errors import ToolInvocationError
from fairlib.core.message import Message
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeCodeInput,
    GradeEssayFromRubricTool,
    GradeEssayInput,
)

_GRADE_JSON = json.dumps(
    {
        "graded_criteria": [
            {
                "criterion": "Correctness",
                "score": 9,
                "max_score": 10,
                "justification": "Nearly perfect.",
            }
        ],
        "overall_feedback": "Well done.",
        "final_score": 9,
    }
)


class _RecordingLLM:
    """Records chat() arguments and returns a fixed valid grade JSON."""

    def __init__(self, response: str = _GRADE_JSON) -> None:
        self.calls = []
        self._response = response

    async def ainvoke(self, messages, **kwargs):
        return Message(role="assistant", content=self.chat(messages))

    def chat(self, messages):
        self.calls.append(messages)
        return self._response


def _essay_input() -> GradeEssayInput:
    return GradeEssayInput(
        rubric="rubric",
        content_feedback="content",
        style_feedback="style",
        fact_check_results="facts",
        essay="the essay",
    )


def _code_input() -> GradeCodeInput:
    return GradeCodeInput(
        rubric="rubric",
        test_results="tests",
        static_analysis="static",
        logic_review="logic",
        code="the code",
    )


def test_essay_tool_passes_message_objects_to_chat():
    llm = _RecordingLLM()
    tool = GradeEssayFromRubricTool(llm)

    result = asyncio.run(tool.acall(_essay_input()))

    assert result.grade.final_score == 9
    (messages,) = llm.calls
    assert all(isinstance(m, Message) for m in messages)
    assert messages[0].role == "system"


def test_code_tool_passes_message_objects_to_chat():
    llm = _RecordingLLM()
    tool = GradeCodeFromRubricTool(llm)

    result = asyncio.run(tool.acall(_code_input()))

    assert result.grade.final_score == 9
    (messages,) = llm.calls
    assert all(isinstance(m, Message) for m in messages)


def test_essay_tool_raises_typed_error_after_retry_budget():
    llm = _RecordingLLM(response="not json")
    tool = GradeEssayFromRubricTool(llm)

    with pytest.raises(ToolInvocationError):
        asyncio.run(tool.acall(_essay_input()))
    assert len(llm.calls) == 2  # the documented retry budget


def _grade_json(score: int, max_score: int, final_score: int) -> str:
    return json.dumps(
        {
            "graded_criteria": [
                {
                    "criterion": "Correctness",
                    "score": score,
                    "max_score": max_score,
                    "justification": "Checked.",
                }
            ],
            "overall_feedback": "Checked.",
            "final_score": final_score,
        }
    )


class _SequenceLLM:
    """Returns each queued response in turn, recording every call."""

    def __init__(self, responses) -> None:
        self.calls = []
        self._responses = list(responses)

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(messages)
        return Message(role="assistant", content=self._responses.pop(0))


@pytest.mark.parametrize(
    "drifting",
    [
        _grade_json(score=9, max_score=10, final_score=8),
        _grade_json(score=18, max_score=15, final_score=18),
    ],
    ids=["final_score_off_the_sum", "score_over_max"],
)
@pytest.mark.parametrize(
    "tool_cls,tool_input",
    [
        (GradeEssayFromRubricTool, _essay_input),
        (GradeCodeFromRubricTool, _code_input),
    ],
)
def test_grading_tool_regenerates_a_grade_that_breaks_its_invariants(
    tool_cls, tool_input, drifting
):
    """A grade whose scores break the FinalGrade invariants is regenerated."""
    llm = _SequenceLLM([drifting, _GRADE_JSON])
    tool = tool_cls(llm)

    result = asyncio.run(tool.acall(tool_input()))

    assert len(llm.calls) == 2
    assert result.grade.final_score == 9
    assert result.grade.graded_criteria[0].score == 9


def test_grading_tool_refuses_a_grade_that_keeps_breaking_its_invariants():
    """Two drifting grades exhaust the budget and raise the typed error."""
    drifting = _grade_json(score=9, max_score=10, final_score=8)
    llm = _SequenceLLM([drifting, drifting])
    tool = GradeEssayFromRubricTool(llm)

    with pytest.raises(ToolInvocationError):
        asyncio.run(tool.acall(_essay_input()))
    assert len(llm.calls) == 2
