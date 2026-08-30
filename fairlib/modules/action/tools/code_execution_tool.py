# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

Runs student code against a pytest test module. sandbox_code_execution is a
placeholder that uses a plain subprocess, which does not isolate untrusted
code from the host; production use needs a real sandbox (a container or
microVM) behind the same function. Do not deploy this tool as-is.
"""

import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from fairlib import AbstractTool
from fairlib.core.interfaces.tools import SideEffect, TextResult, ToolOutput
from fairlib.core.limits import exception_text
from fairlib.core.log import get_logger

logger = get_logger(__name__)


class CodeExecutionInput(BaseModel):
    """The student code and the test code to run it against."""

    student_code: str = Field(description="The student's Python source under test.")
    test_code: str = Field(
        description="The pytest test module to run against the student code."
    )


def sandbox_code_execution(code: str, tests: str) -> str:
    """Run student code against tests with pytest in a subprocess. Not a secure sandbox.

    Each call gets its own temporary directory as the working directory, so
    concurrent calls never see each other's modules and nothing is written
    where the process runs. The submission is the module student_code, and
    the older name temp_student_code is an alias module for it, so a test
    written against either name resolves to the submission.
    """
    logger.warning(
        "Executing code in a NON-SECURE sandbox. For demonstration purposes only."
    )
    try:
        with tempfile.TemporaryDirectory(prefix="fairlib_code_execution_") as workdir:
            root = Path(workdir)
            (root / "student_code.py").write_text(code, encoding="utf-8")
            (root / "test_submission.py").write_text(tests, encoding="utf-8")
            # The older module name resolves to the same submission; the
            # test text itself is never edited.
            (root / "temp_student_code.py").write_text(
                "import sys\n\nimport student_code\n\n"
                "sys.modules[__name__] = student_code\n",
                encoding="utf-8",
            )
            command = [sys.executable, "-m", "pytest", "test_submission.py"]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=30, cwd=workdir
            )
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
            f"Sandbox execution failed with an unexpected error: {exception_text(e)}",
            exc_info=True,
        )
        return (
            "Error: An unexpected error occurred during code execution: "
            f"{exception_text(e)}"
        )


class CodeExecutionTool(AbstractTool[CodeExecutionInput]):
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
        # The runner is a blocking subprocess; a thread keeps the event loop
        # free for everything else on it while the tests run.
        result = await asyncio.to_thread(
            sandbox_code_execution, tool_input.student_code, tool_input.test_code
        )
        return TextResult(result=result)
