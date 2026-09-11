"""CodeExecutionTool refuses host pytest; isolation is required."""

import pytest

from fairlib.core.errors import ConfigurationError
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
async def test_code_execution_tool_refuses_without_isolation():
    tool = CodeExecutionTool()
    with pytest.raises(ConfigurationError, match="isolation"):
        await tool.acall(_submission("FAST"))


@pytest.mark.asyncio
async def test_failing_submission_also_refuses_without_isolation():
    tool = CodeExecutionTool()
    with pytest.raises(ConfigurationError, match="isolation"):
        await tool.acall(
            CodeExecutionInput(
                student_code="def add(a, b):\n    return a - b\n",
                test_code=(
                    "from student_code import add\n\n\n"
                    "def test_add():\n    assert add(1, 2) == 3\n"
                ),
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_code",
    [
        "from temp_student_code import TAG\n\n\ndef test_tag():\n    assert TAG == 'X'\n",
        "import temp_student_code\n\n\ndef test_tag():\n    assert temp_student_code.TAG == 'X'\n",
        "import temp_student_code as legacy\n\n\ndef test_tag():\n    assert legacy.TAG == 'X'\n",
    ],
)
async def test_legacy_module_names_still_refuse_without_isolation(test_code):
    with pytest.raises(ConfigurationError, match="isolation"):
        await CodeExecutionTool().acall(
            CodeExecutionInput(student_code="TAG = 'X'\n", test_code=test_code)
        )


@pytest.mark.asyncio
async def test_test_text_path_refuses_without_isolation():
    with pytest.raises(ConfigurationError, match="isolation"):
        await CodeExecutionTool().acall(
            CodeExecutionInput(
                student_code="NAME = 'from temp_student_code'\n",
                test_code=(
                    "from student_code import NAME\n\n\n"
                    "def test_name():\n"
                    "    assert NAME == 'from temp_student_code'\n"
                ),
            )
        )
