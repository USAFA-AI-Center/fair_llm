# fairlib.modules.action/tools/code_execution_tool.py
"""
Code execution tool.

This module provides a tool for executing student code against a set of unit
tests. It is a critical component for assessing the correctness of programming
assignments.

CRITICAL SECURITY WARNING - sandboxing required.

The function sandbox_code_execution in this module is a non-secure placeholder.
It uses Python's built-in subprocess module, which does not provide sufficient
isolation to safely run untrusted code. A malicious submission could escape the
subprocess and harm the host system.

For any real-world or production use, this function must be replaced with a
robust sandboxing technology. Options include:

- Docker containers: run each submission in a new, ephemeral, network-isolated
  container.
- MicroVMs (gVisor, Firecracker): provide stronger kernel-level isolation.
- Third-party secure code execution APIs.

Do not use this tool in a production environment as-is.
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
    test_code: str = Field(description="The pytest test module to run against the student code.")

def sandbox_code_execution(code: str, tests: str) -> str:
    """
    Executes student code against unit tests in a sandboxed environment.
    WARNING: THIS IS A NON-SECURE PLACEHOLDER IMPLEMENTATION.
    """
    logger.warning("Executing code in a NON-SECURE sandbox. For demonstration purposes only.")
    temp_student_code_file = Path("temp_student_code.py")
    temp_tests_file = Path("temp_tests.py")
    try:
        # Write student code and test code to temporary files. This is a common
        # pattern for command-line test runners like pytest.
        temp_student_code_file.write_text(code, encoding='utf-8')
        
        # Modify the test file to import from the temp student file name.
        # This assumes a convention in the test file, e.g., from student_code import ...
        # which we replace with from temp_student_code import ...
        modified_test_code = tests.replace("from student_code", "from temp_student_code")
        temp_tests_file.write_text(modified_test_code, encoding='utf-8')
        
        # Construct the command to run pytest.
        command = [sys.executable, "-m", "pytest", str(temp_tests_file)]
        
        # Execute the command in a subprocess with a timeout.
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        
        # Return the formatted output from the test runner.
        return f"Pytest Output:\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    except subprocess.TimeoutExpired:
        logger.error("Code execution timed out after 30 seconds.")
        return "Error: Code execution timed out after 30 seconds. The code may contain an infinite loop."
    except FileNotFoundError:
        logger.error("Pytest not found. Please ensure 'pytest' is installed in the execution environment ('pip install pytest').")
        return "Error: The 'pytest' library is not installed or not in the system's PATH."
    except Exception as e:
        logger.error(f"Sandbox execution failed with an unexpected error: {e}", exc_info=True)
        return f"Error: An unexpected error occurred during code execution: {e}"
    finally:
        # A crucial step: ensure temporary files are always deleted, even if an error occurs.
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
    # Names the capability this tool needs; enforcement arrives with the
    # default-deny capability model (a later task).
    required_capability = "code_execution"

    async def acall(self, tool_input: CodeExecutionInput) -> ToolOutput:
        """
        Runs the sandboxed execution over the validated input.

        Returns:
            A TextResult carrying the output from the code execution sandbox.
        """
        # This delegation is where the actual code execution happens.
        result = sandbox_code_execution(tool_input.student_code, tool_input.test_code)
        return TextResult(result=result)