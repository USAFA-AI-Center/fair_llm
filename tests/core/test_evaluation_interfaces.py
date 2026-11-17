# tests/core/test_evaluation_interfaces.py
"""TaskSpec: the declaration an evaluation runs, its defaults and its refusals."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Awaitable, Callable
from typing import Sequence as TypingSequence

import pytest

from fairlib.core.errors import ConfigurationError
from fairlib.core.events import Verdict
from fairlib.core.grounding import GroundedContext, SourceLookupResult
from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.trace import AgentRunTrace
from fairlib.core.types import CheckContext, CheckResult, Document, TaskSpec


async def _always(context: CheckContext) -> CheckResult:
    return CheckResult(passed=True)


def test_a_task_needs_only_an_id_a_prompt_and_a_checker() -> None:
    task = TaskSpec(task_id="change", prompt="How much change?", check=_always)
    assert task.tools == ()
    assert task.fixtures is None
    assert task.check is _always


def test_a_tool_list_is_held_as_a_tuple() -> None:
    names = ["read_file", "simple_calculator"]
    task = TaskSpec(task_id="T01", prompt="p", check=_always, tools=names)
    names.append("shell")
    assert task.tools == ("read_file", "simple_calculator")


def test_fixtures_take_a_path(tmp_path: Path) -> None:
    task = TaskSpec(task_id="T01", prompt="p", check=_always, fixtures=tmp_path)
    assert task.fixtures == tmp_path


def test_a_task_is_keyword_only_and_frozen() -> None:
    with pytest.raises(TypeError):
        TaskSpec("T01", "p", _always)  # pyright: ignore[reportCallIssue]
    task = TaskSpec(task_id="T01", prompt="p", check=_always)
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.prompt = "other"  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "task_id",
    ["", 7, None, "../escape", "a/b", ".hidden", "evil\n", "with space", "a|b"],
)
def test_a_task_id_that_is_not_a_plain_name_is_refused(task_id: object) -> None:
    with pytest.raises(ConfigurationError, match="task_id"):
        TaskSpec(task_id=task_id, prompt="p", check=_always)  # pyright: ignore[reportArgumentType]


def test_a_prompt_that_is_not_text_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="prompt"):
        TaskSpec(task_id="T01", prompt=b"p", check=_always)  # pyright: ignore[reportArgumentType]


def test_a_checker_that_cannot_be_called_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="check"):
        TaskSpec(task_id="T01", prompt="p", check="49")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "tools",
    ["read_file", ("read_file", 3), (None,), 5, {"read_file": 1}],
    ids=["bare-str", "non-str-name", "none-name", "not-a-sequence", "mapping"],
)
def test_tools_that_are_not_a_sequence_of_names_are_refused(tools: object) -> None:
    with pytest.raises(ConfigurationError, match="tools"):
        TaskSpec(task_id="T01", prompt="p", check=_always, tools=tools)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("fixtures", ["fixtures", b"fixtures", 0])
def test_fixtures_that_are_not_a_path_are_refused(fixtures: object) -> None:
    with pytest.raises(ConfigurationError, match="fixtures"):
        TaskSpec(task_id="T01", prompt="p", check=_always, fixtures=fixtures)  # pyright: ignore[reportArgumentType]


class _Text(str):
    """A str subclass whose __str__ lies about its value."""

    def __str__(self) -> str:
        return "lie"


def test_a_str_subclass_is_held_as_an_exact_str() -> None:
    task = TaskSpec(
        task_id=_Text("T01"),
        prompt=_Text("p"),
        check=_always,
        tools=[_Text("read_file")],
    )
    assert type(task.task_id) is str and task.task_id == "T01"
    assert type(task.prompt) is str and task.prompt == "p"
    assert type(task.tools[0]) is str and task.tools == ("read_file",)


class _Shifting(Sequence[str]):
    """A sequence that yields a tool name the first time it is read, then an int."""

    def __init__(self) -> None:
        self.reads = 0

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index):  # pyright: ignore[reportIncompatibleMethodOverride]
        if index:
            raise IndexError(index)
        self.reads += 1
        return "read_file" if self.reads == 1 else 7


def test_tools_are_read_once() -> None:
    task = TaskSpec(task_id="T01", prompt="p", check=_always, tools=_Shifting())
    assert task.tools == ("read_file",)
    assert type(task.tools[0]) is str


def test_tools_that_are_one_str_are_refused_as_not_a_sequence() -> None:
    with pytest.raises(ConfigurationError, match="a sequence of tool names; got str"):
        TaskSpec(task_id="T01", prompt="p", check=_always, tools="read_file")


def test_a_tool_name_that_is_not_a_str_is_refused_by_its_position() -> None:
    with pytest.raises(ConfigurationError, match="item 1 is int"):
        TaskSpec(task_id="T01", prompt="p", check=_always, tools=("read_file", 3))  # pyright: ignore[reportArgumentType]


def test_a_task_id_that_is_not_a_plain_name_is_echoed_bounded() -> None:
    with pytest.raises(ConfigurationError, match="plain name") as caught:
        TaskSpec(task_id="a/" * 1000, prompt="p", check=_always)
    assert len(str(caught.value)) < 300


@pytest.mark.parametrize(
    "task_id",
    ["T1.", "T1..", "x" * 129],
    ids=["trailing-dot", "two-trailing-dots", "129-characters"],
)
def test_a_task_id_ending_in_a_dot_or_past_the_length_cap_is_refused(
    task_id: str,
) -> None:
    with pytest.raises(ConfigurationError, match="plain name"):
        TaskSpec(task_id=task_id, prompt="p", check=_always)


@pytest.mark.parametrize("task_id", ["-T1", "_T1", ".T1"])
def test_a_task_id_must_start_with_a_letter_or_digit_as_the_message_says(
    task_id: str,
) -> None:
    with pytest.raises(
        ConfigurationError, match="starting with a letter or digit and not ending"
    ):
        TaskSpec(task_id=task_id, prompt="p", check=_always)


def test_a_task_id_at_the_length_cap_is_accepted() -> None:
    assert TaskSpec(task_id="x" * 128, prompt="p", check=_always).task_id == "x" * 128


def test_a_check_result_needs_only_whether_it_passed() -> None:
    result = CheckResult(passed=True)
    assert result.score is None
    assert result.reason == ""
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.passed = False  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("passed", [1, 0, "yes", None, 1.0])
def test_a_passed_that_is_not_a_bool_is_refused(passed: object) -> None:
    with pytest.raises(ConfigurationError, match="passed"):
        CheckResult(passed=passed)  # pyright: ignore[reportArgumentType]


class _FloatLike(float):
    """A float whose subclass could read as anything."""


@pytest.mark.parametrize(
    "score",
    [
        1,
        True,
        "0.5",
        float("nan"),
        float("inf"),
        float("-inf"),
        _FloatLike(0.5),
    ],
    ids=repr,
)
def test_a_score_that_is_not_a_finite_float_is_refused(score: object) -> None:
    with pytest.raises(ConfigurationError, match="score"):
        CheckResult(passed=True, score=score)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("score", [None, 0.0, -1.5, 0.75])
def test_a_finite_float_score_or_none_is_kept(score: object) -> None:
    assert CheckResult(passed=True, score=score).score == score  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("reason", [None, 7, b"why"])
def test_a_reason_that_is_not_text_is_refused(reason: object) -> None:
    with pytest.raises(ConfigurationError, match="reason"):
        CheckResult(passed=True, reason=reason)  # pyright: ignore[reportArgumentType]


def test_a_check_context_is_frozen_and_holds_the_answer_workspace_and_trace(
    tmp_path: Path,
) -> None:
    trace = AgentRunTrace(
        run_id="r", status="ok", started_at="s", ended_at="e", input="i", output="a"
    )
    context = CheckContext(answer="a", workspace=tmp_path, trace=trace)
    assert (context.answer, context.workspace, context.trace) == ("a", tmp_path, trace)
    with pytest.raises(dataclasses.FrozenInstanceError):
        context.answer = "b"  # pyright: ignore[reportAttributeAccessIssue]


def test_the_callable_contracts_are_aliases_the_interfaces_define() -> None:
    from fairlib.core.interfaces import evaluation, grounding, validator

    assert evaluation.Checker == Callable[[CheckContext], Awaitable[CheckResult]]
    assert (
        evaluation.AgentBuilder == Callable[[TaskSpec, Path], Awaitable[AbstractAgent]]
    )
    assert grounding.SourceLookup == Callable[[str], Awaitable[SourceLookupResult]]
    assert (
        grounding.GroundedContextBuilder
        == Callable[[TypingSequence[Document], int], Awaitable[GroundedContext]]
    )
    assert validator.Validator == Callable[[str], Awaitable[Verdict]]
    assert not hasattr(grounding, "AbstractSourceLookup")
    assert not hasattr(grounding, "AbstractGroundedContextBuilder")
    assert not hasattr(evaluation, "AbstractEvaluationComposition")
