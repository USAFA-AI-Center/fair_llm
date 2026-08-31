"""CodeExecutionTool runs each submission in its own working directory."""

import asyncio
import os

import pytest

from fairlib.modules.action.tools.code_execution_tool import (
    CodeExecutionInput,
    CodeExecutionTool,
)


def _submission(tag: str) -> CodeExecutionInput:
    return CodeExecutionInput(
        student_code=f"TAG = {tag!r}\n",
        test_code=f"from student_code import TAG\n\n\ndef test_tag():\n    assert TAG == {tag!r}\n",
    )


@pytest.mark.asyncio
async def test_concurrent_submissions_are_graded_against_their_own_tests(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    tool = CodeExecutionTool()
    first, second = await asyncio.gather(
        tool.acall(_submission("FAST")), tool.acall(_submission("SLOW"))
    )
    assert "1 passed" in first.render(), first.render()
    assert "1 passed" in second.render(), second.render()
    # Nothing is written where the process runs.
    assert os.listdir(tmp_path) == []


@pytest.mark.asyncio
async def test_a_failing_test_is_reported_in_the_observation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = CodeExecutionTool()
    result = await tool.acall(
        CodeExecutionInput(
            student_code="def add(a, b):\n    return a - b\n",
            test_code="from student_code import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        )
    )
    assert "1 failed" in result.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_code",
    [
        "from temp_student_code import TAG\n\n\ndef test_tag():\n    assert TAG == 'X'\n",
        "import temp_student_code\n\n\ndef test_tag():\n    assert temp_student_code.TAG == 'X'\n",
        "import temp_student_code as legacy\n\n\ndef test_tag():\n    assert legacy.TAG == 'X'\n",
    ],
)
async def test_the_legacy_module_name_resolves_to_the_submission(
    tmp_path, monkeypatch, test_code
):
    monkeypatch.chdir(tmp_path)
    result = await CodeExecutionTool().acall(
        CodeExecutionInput(student_code="TAG = 'X'\n", test_code=test_code)
    )
    assert "1 passed" in result.render(), result.render()


@pytest.mark.asyncio
async def test_test_text_is_never_edited(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = await CodeExecutionTool().acall(
        CodeExecutionInput(
            student_code="NAME = 'from temp_student_code'\n",
            test_code="from student_code import NAME\n\n\ndef test_name():\n    assert NAME == 'from temp_student_code'\n",
        )
    )
    assert "1 passed" in result.render(), result.render()
