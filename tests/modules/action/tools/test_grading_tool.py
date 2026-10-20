# <NOT_REVIEWED>
# tests/modules/action/tools/test_grading_tool.py
"""Tests for the rubric-aligner grading tools.

Locks the MAL boundary contract: the tools hand Message objects to
AbstractChatModel.chat (never raw role/content dicts) and wrap the
validated grade in a GradeResult.
"""

import asyncio
import json

import pytest

from fairlib.core.errors import AdapterError, ToolInvocationError
from fairlib.core.interfaces.llm import (
    AbstractChatModel,
    ModelCapabilities,
    ModelDescription,
)
from fairlib.core.limits import exception_text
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
    assert len(llm.calls) == 3  # the documented attempt budget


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
    """Three drifting grades exhaust the budget and raise the typed error."""
    drifting = _grade_json(score=9, max_score=10, final_score=8)
    llm = _SequenceLLM([drifting, drifting, drifting])
    tool = GradeEssayFromRubricTool(llm)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(_essay_input()))
    assert len(llm.calls) == 3
    assert "No grade was produced" in str(caught.value)


_TOOLS = pytest.mark.parametrize(
    "tool_cls,tool_input",
    [
        (GradeEssayFromRubricTool, _essay_input),
        (GradeCodeFromRubricTool, _code_input),
    ],
)


def _criterion_json(score: int, max_score: int, justification: str) -> dict:
    return {
        "criterion": "Correctness",
        "score": score,
        "max_score": max_score,
        "justification": justification,
    }


@_TOOLS
def test_the_prompt_never_asks_the_model_for_the_total(tool_cls, tool_input):
    """The schema shown to the model has no final_score to fill."""
    llm = _RecordingLLM()
    asyncio.run(tool_cls(llm).acall(tool_input()))

    prompt = llm.calls[0][0].content
    assert '"final_score"' not in prompt
    assert '"graded_criteria"' in prompt


@_TOOLS
def test_a_grade_without_a_total_gets_the_criteria_sum(tool_cls, tool_input):
    """The model writes the criteria; the tool reports their sum."""
    response = json.dumps(
        {
            "graded_criteria": [
                _criterion_json(7, 10, "Good."),
                {**_criterion_json(4, 5, "Fine."), "criterion": "Style"},
            ],
            "overall_feedback": "Solid.",
        }
    )
    llm = _SequenceLLM([response])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert len(llm.calls) == 1
    assert result.grade.final_score == 11


@_TOOLS
def test_a_raw_newline_in_a_justification_is_read(tool_cls, tool_input):
    """A multi-paragraph justification with literal newlines parses."""
    literal = (
        '{"graded_criteria": [{"criterion": "Correctness", "score": 6,'
        ' "max_score": 10, "justification": "First paragraph.\n\nSecond'
        ' paragraph."}], "overall_feedback": "Line one.\nLine two."}'
    )
    assert "\n" in literal
    llm = _SequenceLLM([literal])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert len(llm.calls) == 1
    assert result.grade.graded_criteria[0].justification.startswith("First")
    assert result.grade.final_score == 6


@_TOOLS
def test_a_fenced_grade_with_trailing_prose_is_read(tool_cls, tool_input):
    """A markdown fence around the JSON and prose after it are tolerated."""
    body = json.dumps(
        {"graded_criteria": [_criterion_json(3, 5, "Ok.")], "overall_feedback": "f"}
    )
    llm = _SequenceLLM([f"```json\n{body}\n```\nI hope this helps."])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert len(llm.calls) == 1
    assert result.grade.final_score == 3


@_TOOLS
def test_the_retry_carries_the_refusal_back_to_the_model(tool_cls, tool_input):
    """The second attempt sees the refused response and why it was refused."""
    over = json.dumps(
        {
            "graded_criteria": [_criterion_json(18, 15, "Too generous.")],
            "overall_feedback": "f",
        }
    )
    llm = _SequenceLLM([over, _GRADE_JSON])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert result.grade.final_score == 9
    first, second = llm.calls
    assert len(first) == 2
    assert [m.content for m in second[:2]] == [m.content for m in first]
    assert second[2].role == "assistant"
    assert second[2].content == over
    assert second[3].role == "user"
    assert "above its max_score" in second[3].content
    assert "graded_criteria.0" in second[3].content


@_TOOLS
def test_the_retry_carries_a_parse_error_back_to_the_model(tool_cls, tool_input):
    """Text that is not a JSON object is refused with the reason, then retried."""
    llm = _SequenceLLM(["Here is my grade: 9/10", _GRADE_JSON])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert result.grade.final_score == 9
    feedback = llm.calls[1][3].content
    assert "not valid JSON" in feedback


class _FailingLLM:
    """Raises the given error from every call, recording each one."""

    def __init__(self, error: Exception) -> None:
        self.calls = []
        self._error = error

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(messages)
        raise self._error


@_TOOLS
def test_a_model_call_that_fails_is_a_typed_failure_without_a_retry(
    tool_cls, tool_input
):
    """The model's own failure is the tool's typed error, carrying it; never retried."""
    error = AdapterError("the provider is unreachable", provider="stub")
    llm = _FailingLLM(error)
    tool = tool_cls(llm)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(tool_input()))

    assert caught.value.tool_name == tool.name
    assert caught.value.raw_output == exception_text(error)
    assert caught.value.__cause__ is error
    assert len(llm.calls) == 1


@_TOOLS
def test_a_latex_escape_before_trailing_prose_is_read(tool_cls, tool_input):
    """A LaTeX escape in a justification and an unfenced closing sentence both pass."""
    body = (
        '{"graded_criteria": [{"criterion": "Correctness", "score": 4,'
        ' "max_score": 5, "justification": "The bound \\(x \\le 2\\) holds."}],'
        ' "overall_feedback": "f"}'
    )
    llm = _SequenceLLM([f"{body}\nI hope this helps."])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert len(llm.calls) == 1
    assert result.grade.final_score == 4
    assert "\\(x \\le 2\\)" in result.grade.graded_criteria[0].justification


@_TOOLS
@pytest.mark.parametrize(
    ("refused", "reason"),
    [
        (
            '{"graded_criteria": [], "overall_feedback": "f", "final_score": '
            + "9" * 5000
            + "}",
            "number is too long",
        ),
        ('{"graded_criteria": ' + "[" * 10000, "nesting too deep"),
        (
            '{"overall_feedback": "a", "overall_feedback": "b", "graded_criteria": []}',
            "repeats the key 'overall_feedback'",
        ),
    ],
)
def test_json_the_decoder_refuses_goes_back_to_the_model(
    tool_cls, tool_input, refused, reason
):
    """A reply the core decoder refuses is fed back like any other refusal."""
    llm = _SequenceLLM([refused, _GRADE_JSON])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert result.grade.final_score == 9
    assert len(llm.calls) == 2
    assert reason in llm.calls[1][3].content


@_TOOLS
def test_a_grade_with_no_criteria_goes_back_to_the_model(tool_cls, tool_input):
    """A reply that grades no criterion is refused and retried, never a 0/0 grade."""
    empty = json.dumps({"graded_criteria": [], "overall_feedback": "I cannot grade."})
    llm = _SequenceLLM([empty, _GRADE_JSON])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert result.grade.final_score == 9
    assert len(llm.calls) == 2
    assert llm.calls[1][2].content == empty
    assert "has no criteria" in llm.calls[1][3].content


@_TOOLS
def test_a_grade_that_keeps_grading_no_criteria_is_a_typed_failure(
    tool_cls, tool_input
):
    """Empty grades to the end of the budget produce no grade."""
    empty = json.dumps({"graded_criteria": [], "overall_feedback": "none"})
    llm = _SequenceLLM([empty, empty, empty])

    with pytest.raises(ToolInvocationError, match="No grade was produced"):
        asyncio.run(tool_cls(llm).acall(tool_input()))
    assert len(llm.calls) == 3


@_TOOLS
def test_a_grade_that_repeats_a_criterion_goes_back_to_the_model(tool_cls, tool_input):
    """A criterion graded twice is refused with its name, then retried."""
    repeated = json.dumps(
        {
            "graded_criteria": [
                _criterion_json(9, 10, "Once."),
                _criterion_json(9, 10, "Twice."),
            ],
            "overall_feedback": "f",
        }
    )
    llm = _SequenceLLM([repeated, _GRADE_JSON])

    result = asyncio.run(tool_cls(llm).acall(tool_input()))

    assert result.grade.final_score == 9
    feedback = llm.calls[1][3].content
    assert "graded_criteria: The criterion 'Correctness' is graded more than once" in (
        feedback
    )


@pytest.mark.parametrize(
    ("tool_cls", "tool_input", "submission_field"),
    [
        (GradeEssayFromRubricTool, _essay_input, "essay"),
        (GradeCodeFromRubricTool, _code_input, "code"),
    ],
)
def test_the_system_turn_holds_only_the_instruction_and_schema(
    tool_cls, tool_input, submission_field
):
    from fairlib.modules.action.tools.grading_tool import _grade_schema_text

    given = tool_input().model_copy(
        update={"rubric": "Rubric-Q7X", submission_field: "Submission-Q7X"}
    )
    llm = _RecordingLLM()
    asyncio.run(tool_cls(llm).acall(given))
    system, request = llm.calls[0]
    assert (system.role, request.role) == ("system", "user")
    assert system.content == tool_cls.GRADER_INSTRUCTIONS_TEMPLATE.format(
        schema=_grade_schema_text()
    )
    assert request.content == tool_cls.GRADING_REQUEST_TEMPLATE.format(
        **given.model_dump()
    )
    for caller_text in ("Rubric-Q7X", "Submission-Q7X"):
        assert caller_text in request.content
        assert caller_text not in system.content
    assert not hasattr(tool_cls, "EXTRACTION_PROMPT_TEMPLATE")


@pytest.mark.parametrize(
    ("tool_cls", "tool_input"),
    [(GradeEssayFromRubricTool, _essay_input), (GradeCodeFromRubricTool, _code_input)],
)
def test_a_refused_grade_continues_with_an_assistant_turn_and_a_user_correction(
    tool_cls, tool_input
):
    llm = _RecordingLLM()
    responses = iter(["not json at all", _GRADE_JSON])
    llm.chat = lambda messages: (llm.calls.append(messages), next(responses))[1]
    asyncio.run(tool_cls(llm).acall(tool_input()))
    second = llm.calls[1]
    assert [m.role for m in second] == ["system", "user", "assistant", "user"]
    assert second[2].content == "not json at all"
    assert "That grade was refused" in second[3].content


class _OptionModel(AbstractChatModel):
    """A chat model that records the options each call resolves to.

    It carries max_tokens, and temperature only when built with it, so a
    sampling option it does not declare is refused typed by the contract.
    """

    def __init__(self, *, temperature: bool) -> None:
        self._names = frozenset(
            {"max_tokens", "temperature"} if temperature else {"max_tokens"}
        )
        self.raw_kwargs = []
        self.resolved = []

    def get_model_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            streaming=False,
            tool_calling=False,
            vision=False,
            max_context_window=None,
            generation_options=self._names,
            tool_results=False,
            max_stop_sequences=None,
            guaranteed_concurrent_calls=None,
        )

    def describe_config(self) -> ModelDescription:
        return ModelDescription(
            adapter="OptionModel",
            model_name="options",
            provider="fake",
            adapter_kwargs={},
        )

    def invoke(self, messages, **kwargs):
        raise NotImplementedError

    async def ainvoke(self, messages, **kwargs):
        self.raw_kwargs.append(dict(kwargs))
        self.resolved.append(dict(self._checked_call_options(kwargs)))
        return Message(role="assistant", content=_GRADE_JSON)

    def stream(self, messages, **kwargs):
        raise NotImplementedError

    async def astream(self, messages, **kwargs):
        raise NotImplementedError
        yield


def test_a_grading_call_sends_no_sampling_option_of_its_own():
    """The grading call carries no option, so the model's configured sampling applies."""
    llm = _OptionModel(temperature=True)

    result = asyncio.run(GradeEssayFromRubricTool(llm).acall(_essay_input()))

    assert result.grade.final_score == 9
    assert llm.raw_kwargs == [{}]
    assert llm.resolved == [{}]


def test_the_run_generation_options_reach_the_grading_call():
    """The run scope's options are the grading call's options."""
    from fairlib.core.generation_options import generation_options_scope

    llm = _OptionModel(temperature=True)

    async def _graded():
        with generation_options_scope({"temperature": 0.2}):
            return await GradeCodeFromRubricTool(llm).acall(_code_input())

    asyncio.run(_graded())

    assert llm.resolved == [{"temperature": 0.2}]


def test_a_model_that_carries_no_temperature_grades():
    """A model that declares no temperature option is never sent one."""
    llm = _OptionModel(temperature=False)

    result = asyncio.run(GradeEssayFromRubricTool(llm).acall(_essay_input()))

    assert result.grade.final_score == 9
    assert llm.resolved == [{}]


def test_a_rate_limited_model_call_keeps_its_kind_and_retryability():
    """A typed model failure surfaces from the tool with its kind and back-off."""
    from fairlib.core.errors import DegradedResponse

    error = DegradedResponse.for_kind(
        DegradedResponse.Kind.RATE_LIMIT,
        "slow down",
        provider="stub",
        retry_after=3.0,
    )
    llm = _FailingLLM(error)
    tool = GradeEssayFromRubricTool(llm)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(_essay_input()))

    assert caught.value.kind is ToolInvocationError.Kind.RATE_LIMIT
    assert caught.value.retryable is True
    assert caught.value.retry_after == 3.0
    assert caught.value.tool_name == tool.name
    assert caught.value.__cause__ is error
    assert len(llm.calls) == 1
