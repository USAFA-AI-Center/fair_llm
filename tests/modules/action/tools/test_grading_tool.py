# tests/modules/action/tools/test_grading_tool.py
"""Tests for the rubric-aligner grading tools.

Locks the MAL boundary contract: the tools hand Message objects to
ChatModel.ainvoke (never raw role/content dicts) and wrap the
validated grade in a GradeResult.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from fairlib.core.capability_bag import CapabilityBag
from fairlib.core.chat_model import ChatModel
from fairlib.core.errors import AdapterError, ConfigurationError, ToolInvocationError
from fairlib.core.limits import exception_text
from fairlib.core.message import Message
from fairlib.core.tool_declarations import VERIFIED_NO_AGENT_SIDE_EGRESS
from fairlib.modules.action.tools.grading_tool import (
    GradeCodeFromRubricTool,
    GradeCodeInput,
    GradeEssayFromRubricTool,
    GradeEssayInput,
    GradeResult,
)
from tests.fake_adapter import FakeAdapter, fake_capabilities
from tests.tool_context import call_context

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


def _sent(adapter: FakeAdapter):
    """The messages of every call that reached the adapter."""
    return [request.messages for request in adapter.requests]


# The files of a case folder both tools grade from, by their relative paths.
_CASE_FILES = {
    "rubric.md": "rubric",
    "essay.txt": "the essay",
    "reviews/content.md": "content",
    "reviews/style.md": "style",
    "reviews/facts.md": "facts",
    "solution.py": "the code",
    "reviews/tests.txt": "tests",
    "reviews/static.md": "static",
    "reviews/logic.md": "logic",
}


@pytest.fixture
def case(tmp_path: Path) -> Path:
    """A case folder holding the rubric, both submissions and every review."""
    folder = tmp_path / "case"
    for name, text in _CASE_FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def _essay_input() -> GradeEssayInput:
    return GradeEssayInput(
        rubric_file="rubric.md",
        essay_file="essay.txt",
        content_feedback_file="reviews/content.md",
        style_feedback_file="reviews/style.md",
        fact_check_results_file="reviews/facts.md",
    )


def _code_input() -> GradeCodeInput:
    return GradeCodeInput(
        rubric_file="rubric.md",
        code_file="solution.py",
        test_results_file="reviews/tests.txt",
        static_analysis_file="reviews/static.md",
        logic_review_file="reviews/logic.md",
    )


def test_essay_tool_passes_message_objects_to_chat(case):
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    tool = GradeEssayFromRubricTool(llm, case)

    result = asyncio.run(tool.acall(_essay_input(), call_context(tool)))

    assert isinstance(result, GradeResult)
    assert result.grade.final_score == 9
    (messages,) = _sent(adapter)
    assert all(isinstance(m, Message) for m in messages)
    assert messages[0].role == "system"


def test_code_tool_passes_message_objects_to_chat(case):
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    tool = GradeCodeFromRubricTool(llm, case)

    result = asyncio.run(tool.acall(_code_input(), call_context(tool)))

    assert isinstance(result, GradeResult)
    assert result.grade.final_score == 9
    (messages,) = _sent(adapter)
    assert all(isinstance(m, Message) for m in messages)


def test_essay_tool_raises_typed_error_after_retry_budget(case):
    adapter = FakeAdapter("not json")
    llm = ChatModel(adapter)
    tool = GradeEssayFromRubricTool(llm, case)

    with pytest.raises(ToolInvocationError):
        asyncio.run(tool.acall(_essay_input(), call_context(tool)))
    assert len(adapter.requests) == 3  # the documented attempt budget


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
    case, tool_cls, tool_input, drifting
):
    """A grade whose scores break the FinalGrade invariants is regenerated."""
    adapter = FakeAdapter([drifting, _GRADE_JSON])
    llm = ChatModel(adapter)
    tool = tool_cls(llm, case)

    result = asyncio.run(tool.acall(tool_input(), call_context(tool)))

    assert len(adapter.requests) == 2
    assert result.grade.final_score == 9
    assert result.grade.graded_criteria[0].score == 9


def test_grading_tool_refuses_a_grade_that_keeps_breaking_its_invariants(case):
    """Three drifting grades exhaust the budget and raise the typed error."""
    drifting = _grade_json(score=9, max_score=10, final_score=8)
    adapter = FakeAdapter([drifting, drifting, drifting])
    llm = ChatModel(adapter)
    tool = GradeEssayFromRubricTool(llm, case)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(_essay_input(), call_context(tool)))
    assert len(adapter.requests) == 3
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
def test_the_prompt_never_asks_the_model_for_the_total(case, tool_cls, tool_input):
    """The schema shown to the model has no final_score to fill."""
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    prompt = _sent(adapter)[0][0].text
    assert '"final_score"' not in prompt
    assert '"graded_criteria"' in prompt


@_TOOLS
def test_a_grade_without_a_total_gets_the_criteria_sum(case, tool_cls, tool_input):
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
    adapter = FakeAdapter([response])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert len(adapter.requests) == 1
    assert result.grade.final_score == 11


@_TOOLS
def test_a_raw_newline_in_a_justification_is_read(case, tool_cls, tool_input):
    """A multi-paragraph justification with literal newlines parses."""
    literal = (
        '{"graded_criteria": [{"criterion": "Correctness", "score": 6,'
        ' "max_score": 10, "justification": "First paragraph.\n\nSecond'
        ' paragraph."}], "overall_feedback": "Line one.\nLine two."}'
    )
    assert "\n" in literal
    adapter = FakeAdapter([literal])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert len(adapter.requests) == 1
    assert result.grade.graded_criteria[0].justification.startswith("First")
    assert result.grade.final_score == 6


@_TOOLS
def test_a_fenced_grade_with_trailing_prose_is_read(case, tool_cls, tool_input):
    """A markdown fence around the JSON and prose after it are tolerated."""
    body = json.dumps(
        {"graded_criteria": [_criterion_json(3, 5, "Ok.")], "overall_feedback": "f"}
    )
    adapter = FakeAdapter([f"```json\n{body}\n```\nI hope this helps."])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert len(adapter.requests) == 1
    assert result.grade.final_score == 3


@_TOOLS
def test_the_retry_carries_the_refusal_back_to_the_model(case, tool_cls, tool_input):
    """The second attempt sees the refused response and why it was refused."""
    over = json.dumps(
        {
            "graded_criteria": [_criterion_json(18, 15, "Too generous.")],
            "overall_feedback": "f",
        }
    )
    adapter = FakeAdapter([over, _GRADE_JSON])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert result.grade.final_score == 9
    first, second = _sent(adapter)
    assert len(first) == 2
    assert [m.text for m in second[:2]] == [m.text for m in first]
    assert second[2].role == "assistant"
    assert second[2].text == over
    assert second[3].role == "user"
    assert "above its max_score" in second[3].text
    assert "graded_criteria.0" in second[3].text


@_TOOLS
def test_the_retry_carries_a_parse_error_back_to_the_model(case, tool_cls, tool_input):
    """Text that is not a JSON object is refused with the reason, then retried."""
    adapter = FakeAdapter(["Here is my grade: 9/10", _GRADE_JSON])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert result.grade.final_score == 9
    feedback = _sent(adapter)[1][3].text
    assert "not valid JSON" in feedback


@_TOOLS
def test_a_model_call_that_fails_is_a_typed_failure_without_a_retry(
    case, tool_cls, tool_input
):
    """The model's own failure is the tool's typed error, carrying it; never retried."""
    error = AdapterError("the provider is unreachable", provider="stub")
    adapter = FakeAdapter(error)
    llm = ChatModel(adapter)
    tool = tool_cls(llm, case)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(tool_input(), call_context(tool)))

    assert caught.value.tool_name == tool.name
    assert caught.value.raw_output == exception_text(error)
    assert caught.value.__cause__ is error
    assert len(adapter.requests) == 1


@_TOOLS
def test_a_latex_escape_before_trailing_prose_is_read(case, tool_cls, tool_input):
    """A LaTeX escape in a justification and an unfenced closing sentence both pass."""
    body = (
        '{"graded_criteria": [{"criterion": "Correctness", "score": 4,'
        ' "max_score": 5, "justification": "The bound \\(x \\le 2\\) holds."}],'
        ' "overall_feedback": "f"}'
    )
    adapter = FakeAdapter([f"{body}\nI hope this helps."])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert len(adapter.requests) == 1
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
    case, tool_cls, tool_input, refused, reason
):
    """A reply the core decoder refuses is fed back like any other refusal."""
    adapter = FakeAdapter([refused, _GRADE_JSON])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert result.grade.final_score == 9
    assert len(adapter.requests) == 2
    assert reason in _sent(adapter)[1][3].text


@_TOOLS
def test_a_grade_with_no_criteria_goes_back_to_the_model(case, tool_cls, tool_input):
    """A reply that grades no criterion is refused and retried, never a 0/0 grade."""
    empty = json.dumps({"graded_criteria": [], "overall_feedback": "I cannot grade."})
    adapter = FakeAdapter([empty, _GRADE_JSON])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert result.grade.final_score == 9
    assert len(adapter.requests) == 2
    assert _sent(adapter)[1][2].text == empty
    assert "has no criteria" in _sent(adapter)[1][3].text


@_TOOLS
def test_a_grade_that_keeps_grading_no_criteria_is_a_typed_failure(
    case, tool_cls, tool_input
):
    """Empty grades to the end of the budget produce no grade."""
    empty = json.dumps({"graded_criteria": [], "overall_feedback": "none"})
    adapter = FakeAdapter([empty, empty, empty])
    llm = ChatModel(adapter)

    with pytest.raises(ToolInvocationError, match="No grade was produced"):
        asyncio.run(
            tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
        )
    assert len(adapter.requests) == 3


@_TOOLS
def test_a_grade_that_repeats_a_criterion_goes_back_to_the_model(
    case, tool_cls, tool_input
):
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
    adapter = FakeAdapter([repeated, _GRADE_JSON])
    llm = ChatModel(adapter)

    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )

    assert result.grade.final_score == 9
    feedback = _sent(adapter)[1][3].text
    assert "graded_criteria: The criterion 'Correctness' is graded more than once" in (
        feedback
    )


@pytest.mark.parametrize(
    ("tool_cls", "tool_input", "submission"),
    [
        (GradeEssayFromRubricTool, _essay_input, "essay.txt"),
        (GradeCodeFromRubricTool, _code_input, "solution.py"),
    ],
)
def test_the_system_turn_holds_only_the_instruction_and_schema(
    case, tool_cls, tool_input, submission
):
    from fairlib.modules.action.tools.grading_tool import _grade_schema_text

    (case / "rubric.md").write_text("Rubric-Q7X", encoding="utf-8")
    (case / submission).write_text("Submission-Q7X", encoding="utf-8")
    given = tool_input()
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    asyncio.run(tool_cls(llm, case).acall(given, call_context(tool_cls(llm, case))))
    system, request = _sent(adapter)[0]
    assert (system.role, request.role) == ("system", "user")
    assert system.text == tool_cls.GRADER_INSTRUCTIONS_TEMPLATE.format(
        schema=_grade_schema_text()
    )
    contents = {
        field.removesuffix("_file"): (case / path).read_text(encoding="utf-8")
        for field, path in given.model_dump().items()
    }
    assert request.text == tool_cls.GRADING_REQUEST_TEMPLATE.format(**contents)
    for caller_text in ("Rubric-Q7X", "Submission-Q7X"):
        assert caller_text in request.text
        assert caller_text not in system.text
    assert not hasattr(tool_cls, "EXTRACTION_PROMPT_TEMPLATE")


@pytest.mark.parametrize(
    ("tool_cls", "tool_input"),
    [(GradeEssayFromRubricTool, _essay_input), (GradeCodeFromRubricTool, _code_input)],
)
def test_a_refused_grade_continues_with_an_assistant_turn_and_a_user_correction(
    case, tool_cls, tool_input
):
    adapter = FakeAdapter(["not json at all", _GRADE_JSON])
    asyncio.run(
        tool_cls(ChatModel(adapter), case).acall(
            tool_input(), call_context(tool_cls(ChatModel(adapter), case))
        )
    )
    second = _sent(adapter)[1]
    assert [m.role for m in second] == ["system", "user", "assistant", "user"]
    assert second[2].text == "not json at all"
    assert "That grade was refused" in second[3].text


def _option_adapter(*, temperature: bool) -> FakeAdapter:
    """An adapter carrying max_tokens, and temperature only when built with it.

    A sampling option it does not declare is refused typed by ChatModel. Its
    requests hold the options each call resolved to.
    """
    names = {"max_tokens", "temperature"} if temperature else {"max_tokens"}
    return FakeAdapter(
        _GRADE_JSON,
        capabilities=fake_capabilities(
            streaming=False, generation_options=frozenset(names)
        ),
    )


def test_a_grading_call_sends_no_sampling_option_of_its_own(case):
    """The grading call carries no option, so the model's configured sampling applies."""
    adapter = _option_adapter(temperature=True)
    llm = ChatModel(adapter)

    result = asyncio.run(
        GradeEssayFromRubricTool(llm, case).acall(
            _essay_input(), call_context(GradeEssayFromRubricTool(llm, case))
        )
    )

    assert isinstance(result, GradeResult)
    assert result.grade.final_score == 9
    assert [dict(r.options) for r in adapter.requests] == [{}]


def test_the_run_generation_options_reach_the_grading_call(case):
    """The run scope's options are the grading call's options."""
    from fairlib.core.generation_options import generation_options_scope

    adapter = _option_adapter(temperature=True)
    llm = ChatModel(adapter)

    async def _graded():
        with generation_options_scope({"temperature": 0.2}):
            return await GradeCodeFromRubricTool(llm, case).acall(
                _code_input(), call_context(GradeCodeFromRubricTool(llm, case))
            )

    asyncio.run(_graded())

    assert [dict(r.options) for r in adapter.requests] == [{"temperature": 0.2}]


def test_a_model_that_carries_no_temperature_grades(case):
    """A model that declares no temperature option is never sent one."""
    adapter = _option_adapter(temperature=False)
    llm = ChatModel(adapter)

    result = asyncio.run(
        GradeEssayFromRubricTool(llm, case).acall(
            _essay_input(), call_context(GradeEssayFromRubricTool(llm, case))
        )
    )

    assert isinstance(result, GradeResult)
    assert result.grade.final_score == 9
    assert [dict(r.options) for r in adapter.requests] == [{}]


def test_a_rate_limited_model_call_keeps_its_kind_and_retryability(case):
    """A typed model failure surfaces from the tool with its kind and back-off."""
    from fairlib.core.errors import DegradedResponse

    error = DegradedResponse.for_kind(
        DegradedResponse.Kind.RATE_LIMIT,
        "slow down",
        provider="stub",
        retry_after=3.0,
    )
    adapter = FakeAdapter(error)
    llm = ChatModel(adapter)
    tool = GradeEssayFromRubricTool(llm, case)

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.acall(_essay_input(), call_context(tool)))

    assert caught.value.kind is ToolInvocationError.Kind.RATE_LIMIT
    assert caught.value.retryable is True
    assert caught.value.retry_after == 3.0
    assert caught.value.tool_name == tool.name
    assert caught.value.__cause__ is error
    assert len(adapter.requests) == 1


# The case folder: every input is a file of the tool's root, read by its path.


@_TOOLS
def test_the_tools_declare_their_root_and_its_read_grant(case, tool_cls, tool_input):
    """A grading tool reads its root and only its root; its contract is unchanged."""
    from fairlib.core.sandbox import PathGrants
    from fairlib.core.types import SideEffect

    tool = tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case)
    assert tool.root == case.resolve()
    assert tool.path_grants == PathGrants(read=(str(case.resolve()),))
    assert tool.side_effect is SideEffect.EXTERNAL
    assert tool.required_capability is None
    assert tool.reaches_network is False
    assert tool.output_schema.__name__ == "GradeResult"
    assert not hasattr(tool, "wall_seconds")


@_TOOLS
def test_the_root_is_required(case, tool_cls, tool_input):
    with pytest.raises(ConfigurationError, match=f"{tool_cls.__name__} requires"):
        tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), None)
    with pytest.raises(ConfigurationError, match="not an existing directory"):
        tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case / "nowhere")


@_TOOLS
def test_every_file_s_text_reaches_the_request(case, tool_cls, tool_input):
    """The request carries the text each named file holds, read from the root."""
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )
    _, request = _sent(adapter)[0]
    for path in tool_input().model_dump().values():
        assert _CASE_FILES[path] in request.text


@pytest.mark.parametrize(
    ("tool_cls", "tool_input", "field"),
    [
        (GradeEssayFromRubricTool, _essay_input, "content_feedback_file"),
        (GradeCodeFromRubricTool, _code_input, "logic_review_file"),
    ],
)
def test_a_missing_file_is_refused_naming_it_before_any_model_call(
    case, tool_cls, tool_input, field
):
    """A review not written yet is an observation naming it, and the model is not asked."""
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    given = tool_input().model_copy(update={field: "reviews/not_yet.md"})
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool_cls(llm, case).acall(given, call_context(tool_cls(llm, case))))
    assert "'reviews/not_yet.md' does not exist" in str(caught.value)
    assert caught.value.tool_name == tool_cls.name
    assert adapter.requests == []


@_TOOLS
def test_a_path_out_of_the_root_is_refused(case, tool_cls, tool_input, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("outside", encoding="utf-8")
    os.symlink(outside, case / "link.md")
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    for candidate in (str(outside), "../outside.md", "link.md"):
        given = tool_input().model_copy(update={"rubric_file": candidate})
        with pytest.raises(ToolInvocationError, match="outside the tool's permitted"):
            asyncio.run(
                tool_cls(llm, case).acall(given, call_context(tool_cls(llm, case)))
            )
    assert adapter.requests == []


@_TOOLS
def test_a_directory_is_refused(case, tool_cls, tool_input):
    given = tool_input().model_copy(update={"rubric_file": "reviews"})
    with pytest.raises(ToolInvocationError, match="is not a file"):
        asyncio.run(
            tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case).acall(
                given, call_context(tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case))
            )
        )


@_TOOLS
def test_a_file_that_is_not_utf8_is_refused_never_mangled(case, tool_cls, tool_input):
    (case / "rubric.md").write_bytes("caf\u00e9".encode("latin-1"))
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    with pytest.raises(ToolInvocationError, match="'rubric.md' is not UTF-8 text"):
        asyncio.run(
            tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
        )
    assert adapter.requests == []


@_TOOLS
def test_a_binary_file_is_refused(case, tool_cls, tool_input):
    (case / "rubric.md").write_bytes(b"rubric\x00\x01")
    with pytest.raises(ToolInvocationError, match="appears to be binary"):
        asyncio.run(
            tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case).acall(
                tool_input(),
                call_context(tool_cls(ChatModel(FakeAdapter(_GRADE_JSON)), case)),
            )
        )


@pytest.fixture
def max_read_bytes(monkeypatch):
    """Set limits.files.max_read_bytes, the read tool's limit, for one test."""
    import fairlib.core.config as config_mod

    def configure(value: int) -> None:
        monkeypatch.setattr(config_mod.settings.limits.files, "max_read_bytes", value)

    return configure


@_TOOLS
def test_a_file_past_the_read_limit_is_refused(
    case, tool_cls, tool_input, max_read_bytes
):
    max_read_bytes(len("rubric") - 1)
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(
            tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
        )
    assert "'rubric.md'" in str(caught.value)
    assert "the 5 bytes a file read may hold." in str(caught.value)
    assert "limits." not in str(caught.value)
    assert adapter.requests == []


@_TOOLS
def test_the_read_limit_bounds_each_file_not_their_total(
    case, tool_cls, tool_input, max_read_bytes
):
    max_read_bytes(max(len(text) for text in _CASE_FILES.values()))
    llm = ChatModel(FakeAdapter(_GRADE_JSON))
    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )
    assert result.grade.final_score == 9


@_TOOLS
def test_the_child_request_limit_does_not_bound_the_reads(
    case, tool_cls, tool_input, compute
):
    compute(request_bytes=len("rubric") + 2)
    llm = ChatModel(FakeAdapter(_GRADE_JSON))
    result = asyncio.run(
        tool_cls(llm, case).acall(tool_input(), call_context(tool_cls(llm, case)))
    )
    assert result.grade.final_score == 9


@_TOOLS
def test_a_path_the_capability_bag_does_not_grant_is_refused(
    case, tool_cls, tool_input, tmp_path
):
    from fairlib.core.security_context import security_manager_scope
    from fairlib.core.security_manager import SecurityManager
    from fairlib.modules.security.local_workspace import LocalWorkspace

    bag = CapabilityBag.from_grants(
        tools=[tool_cls.name], path_prefixes=[str(tmp_path / "elsewhere")]
    )
    adapter = FakeAdapter(_GRADE_JSON)
    llm = ChatModel(adapter)

    async def graded():
        with security_manager_scope(
            SecurityManager(LocalWorkspace()).with_capability_bag(bag)
        ):
            return await tool_cls(llm, case).acall(
                tool_input(), call_context(tool_cls(llm, case))
            )

    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(graded())
    assert caught.value.kind is ToolInvocationError.Kind.CAPABILITY_DENIED
    assert adapter.requests == []


@_TOOLS
def test_a_nul_in_a_path_is_refused_by_the_schema(case, tool_cls, tool_input):
    with pytest.raises(ValidationError):
        tool_cls.input_schema(**{**tool_input().model_dump(), "rubric_file": "a\0b"})


def test_the_old_text_inputs_are_gone():
    assert set(GradeEssayInput.model_fields) == {
        "rubric_file",
        "essay_file",
        "content_feedback_file",
        "style_feedback_file",
        "fact_check_results_file",
    }
    assert set(GradeCodeInput.model_fields) == {
        "rubric_file",
        "code_file",
        "test_results_file",
        "static_analysis_file",
        "logic_review_file",
    }


class _Stating(FakeAdapter):
    """A fake that states a transport target of its own."""

    def __init__(self, egress: object) -> None:
        super().__init__("x")
        self._egress = egress

    def network_egress(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return self._egress


def test_a_tool_over_a_remote_model_declares_what_the_model_states(case):
    tool = GradeEssayFromRubricTool(
        ChatModel(_Stating((("api.example.com", 443),))), case
    )
    assert tool.network_egress == (("api.example.com", 443),)
    assert tool.reaches_network is True


def test_a_tool_over_a_model_stating_no_target_reaches_no_network(case):
    tool = GradeEssayFromRubricTool(ChatModel(_Stating(())), case)
    assert tool.network_egress is VERIFIED_NO_AGENT_SIDE_EGRESS
    assert tool.reaches_network is False


def test_a_subclass_of_chat_model_answers_from_its_adapter_too(case):
    class _Subclass(ChatModel):
        pass

    remote = GradeEssayFromRubricTool(
        _Subclass(_Stating((("api.example.com", 443),))), case
    )
    assert remote.network_egress == (("api.example.com", 443),)
    local = GradeEssayFromRubricTool(_Subclass(_Stating(())), case)
    assert local.network_egress is VERIFIED_NO_AGENT_SIDE_EGRESS


def test_a_malformed_statement_of_egress_refuses_the_tool(case):
    with pytest.raises(ConfigurationError, match="_Stating"):
        GradeEssayFromRubricTool(ChatModel(_Stating("api.example.com")), case)


def test_the_tools_take_no_egress_keyword(case):
    with pytest.raises(TypeError):
        GradeEssayFromRubricTool(
            ChatModel(_Stating(())),
            case,
            network_egress=(),  # pyright: ignore[reportCallIssue]
        )
