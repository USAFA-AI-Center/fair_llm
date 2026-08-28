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
        from fairlib.core.message import Message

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
