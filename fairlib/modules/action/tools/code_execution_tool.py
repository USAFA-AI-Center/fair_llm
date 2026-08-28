# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Runs student code against a pytest test module. sandbox_code_execution is a
placeholder that uses a plain subprocess, which does not isolate untrusted
code from the host; production use needs a real sandbox (a container or
microVM) behind the same function. Do not deploy this tool as-is.
"""

import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib import AbstractTool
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
    """Run student code against tests in a subprocess. Not a secure sandbox."""
    logger.warning(
        "Executing code in a NON-SECURE sandbox. For demonstration purposes only."
    )
    temp_student_code_file = Path("temp_student_code.py")
    temp_tests_file = Path("temp_tests.py")
    try:
        temp_student_code_file.write_text(code, encoding="utf-8")

        # The tests are expected to import from student_code; point that at the temp module.
        modified_test_code = tests.replace(
            "from student_code", "from temp_student_code"
        )
        temp_tests_file.write_text(modified_test_code, encoding="utf-8")

        command = [sys.executable, "-m", "pytest", str(temp_tests_file)]

        result = subprocess.run(command, capture_output=True, text=True, timeout=30)

        return f"Pytest Output:\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    except subprocess.TimeoutExpired:
        logger.error("Code execution timed out after 30 seconds.")
        return "Error: Code execution timed out after 30 seconds. The code may contain an infinite loop."
    except FileNotFoundError:
        logger.error(
            "Pytest not found. Please ensure 'pytest' is installed in the execution environment ('pip install pytest')."
        )
        return (
            "Error: The 'pytest' library is not installed or not in the system's PATH."
        )
    except Exception as e:
        logger.error(
            f"Sandbox execution failed with an unexpected error: {e}", exc_info=True
        )
        return f"Error: An unexpected error occurred during code execution: {e}"
    finally:
        if temp_student_code_file.exists():
            temp_student_code_file.unlink()
        if temp_tests_file.exists():
            temp_tests_file.unlink()


class CodeExecutionTool(AbstractTool):
    """A tool that allows an agent to execute student code against unit tests."""

    name = "run_code_with_tests"
    description = "Executes a student's Python code against pytest unit tests in a sandbox and returns the results."
    input_schema = CodeExecutionInput
    output_schema = TextResult
    # Writes temp files and spawns a subprocess, so it mutates local state.
    side_effect = SideEffect.MUTATING
    required_capability = "code_execution"

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """Run the student code against the tests and return the runner output as a TextResult."""
        result = sandbox_code_execution(tool_input.student_code, tool_input.test_code)
        return TextResult(result=result)
