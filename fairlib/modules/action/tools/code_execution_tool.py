# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Fails closed unless a real isolation boundary is configured. The historical
host-pytest subprocess is not a sandbox and is never offered as one.
"""

import asyncio

from pydantic import BaseModel, Field

from fairlib import AbstractTool
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.log import get_logger

logger = get_logger(__name__)


class CodeExecutionInput(BaseModel):
    """The student code and the test code to run it against."""

    student_code: str = Field(description="The student's Python source under test.")
    test_code: str = Field(
        description="The pytest test module to run against the student code."
    )


def sandbox_code_execution(code: str, tests: str) -> str:
    """Refuse to run student code on the host.

    A real sandbox (container or microVM) must replace this function behind
    the same name. The previous host-pytest path is removed.
    """
    logger.error(
        "CodeExecutionTool refused host pytest: no isolated sandbox is configured."
    )
    raise ConfigurationError(
        "CodeExecutionTool refuses to run without a real isolation boundary; "
        "host pytest is not a sandbox."
    )


class CodeExecutionTool(AbstractTool):
    """A tool that runs student code against unit tests only under isolation."""

    name = "run_code_with_tests"
    description = (
        "Runs a student's Python code against pytest unit tests when a real "
        "isolation boundary is configured. Refuses host execution."
    )
    input_schema = CodeExecutionInput
    output_schema = TextResult
    side_effect = SideEffect.MUTATING
    required_capability = "code_execution"

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """Refuse host execution; a sandbox backend must replace the runner."""
        result = await asyncio.to_thread(
            sandbox_code_execution, tool_input.student_code, tool_input.test_code
        )
        return TextResult(result=result)
