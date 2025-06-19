# demo_committee_of_agents_coding_autograder.py
"""
================================================================================
        Multi-Agent AI Programming Assignment Autograder
================================================================================

** Purpose: **
This script provides a framework for auto-grading student programming assignments.
It evaluates submissions based on correctness (by running unit tests), code
quality, style, and the logical soundness of the implemented solution.

**Who is this for?**
This tool is designed for computer science instructors and TAs who need to
grade programming assignments and want an AI-assisted workflow to handle the
repetitive aspects of code review, such as running tests and checking for
style, while also getting a high-level analysis of the student's approach.

--------------------------------------------------------------------------------

** IMPORTANT SECURITY WARNING: CODE EXECUTION **
This tool includes a `CodeRunner` agent that executes student-submitted code
to run unit tests. Executing untrusted code from any source is **EXTREMELY
DANGEROUS** and poses a significant security risk.

The `sandbox_code_execution` function in this demo script is a **NON-SECURE
PLACEHOLDER**. It uses a simple Python subprocess, which **DOES NOT** provide
adequate isolation. For any real-world application, this function **MUST** be
replaced with a robust, secure sandboxing technology like:
  - **Docker Containers:** Running each submission in an isolated container.
  - **gVisor or Firecracker:** Providing a secure kernel-level sandbox.
  - **A dedicated, secure third-party code execution service.**

**DO NOT RUN THIS SCRIPT IN A PRODUCTION ENVIRONMENT WITHOUT A PROPER SANDBOX.**

--------------------------------------------------------------------------------

** How It Works: A "Code Review Committee" of AI Agents **

1.  **GradingManager (The Senior Developer/Tech Lead):**
    -   Orchestrates the entire code review process for each submission.
    -   Delegates specific analysis tasks to its specialized team members.

2.  **CodeRunner (The QA Engineer) - OPTIONAL:**
    -   If enabled, this agent runs the student's code against unit tests.
    -   This is the most critical agent for correctness, but it can be disabled
        for assignments where only static analysis is needed.

3.  **StaticAnalyzer (The Linter & Style Cop):**
    -   Reviews the code without running it. It checks for style guides
        (e.g., PEP 8), complexity, and comment quality.

4.  **LogicAndEfficiency (The Principal Architect):**
    -   Performs a conceptual review of the student's approach. Is the
        algorithm efficient? Is the logic sound?

5.  **RubricAligner (The TA):**
    -   Synthesizes all reports to fill out a structured JSON grade, ensuring
        every rubric criterion is scored with a clear justification.

--------------------------------------------------------------------------------

** How to Use This Tool **

** Step 1: Prepare Your Folders **
  - `submissions/`: Place all student code files (e.g., `student1.py`) here.
  - `tests/` (Optional): Place the unit test file here if you plan to run tests.
  - `reports/`: This is where the output grade reports will be saved.

** Step 2: Run from the Terminal **

** To run WITH test execution: **
```bash
python demo_programming_autograder.py --submissions submissions/ --tests tests/test_assignment1.py --rubric rubric.txt --output reports/
```

**To run WITHOUT test execution (static analysis only):**
```bash
python demo_programming_autograder.py --submissions submissions/ --rubric rubric.txt --output reports/ --no-run
```
Note: The `--tests` argument is not needed when using `--no-run`.
================================================================================
"""
import asyncio
import json
import logging
import argparse
import subprocess
import sys
from pathlib import Path
from pydantic import ValidationError

# --- Step 1: Import shared utilities and framework components ---
from utils.autograder_utils import (
    DocumentLoader,
    FinalGrade,
    create_agent,
    format_report
)
from fairlib import (
    settings,
    OpenAIAdapter,
    HierarchicalAgentRunner,
    ManagerPlanner,
    AbstractTool
)
from core.interfaces.llm import AbstractChatModel

logger = logging.getLogger(__name__)

# --- Step 2: Define Specialized Tools for Code Grading ---

def sandbox_code_execution(code: str, tests: str) -> str:
    """
    Executes student code against unit tests in a sandboxed environment.
    **WARNING: THIS IS A NON-SECURE PLACEHOLDER IMPLEMENTATION.**
    """
    logger.warning("Executing code in a NON-SECURE sandbox. For demonstration purposes only.")
    temp_student_code_file = None
    temp_tests_file = None
    try:
        # Create temporary files for the student's code and the tests
        temp_student_code_file = Path("temp_student_code.py")
        temp_tests_file = Path("temp_tests.py")
        
        temp_student_code_file.write_text(code, encoding='utf-8')
        
        # We need to modify the test file to import from the temp student file
        # Assumes a convention like `from student_code import ...` in the test file.
        modified_test_code = tests.replace("from student_code", "from temp_student_code")
        temp_tests_file.write_text(modified_test_code, encoding='utf-8')

        # Run pytest in a subprocess
        command = [sys.executable, "-m", "pytest", str(temp_tests_file)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        
        return f"Pytest Output:\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    except subprocess.TimeoutExpired:
        logger.error("Code execution timed out.")
        return "Error: Code execution timed out after 30 seconds."
    except FileNotFoundError:
        logger.error("Pytest not found. Please ensure 'pytest' is installed in your environment ('pip install pytest').")
        return "Error: Pytest is not installed or not in the system's PATH."
    except Exception as e:
        logger.error(f"Sandbox execution failed: {e}", exc_info=True)
        return f"Error: An unexpected error occurred during code execution: {e}"
    finally:
        # Ensure temporary files are cleaned up even if an error occurs
        if temp_student_code_file and temp_student_code_file.exists():
            temp_student_code_file.unlink()
        if temp_tests_file and temp_tests_file.exists():
            temp_tests_file.unlink()


class CodeExecutionTool(AbstractTool):
    """A tool for the CodeRunner agent to execute code against unit tests."""
    name = "run_code_with_tests"
    description = "Executes a student's Python code against a set of pytest unit tests in a secure sandbox and returns the results."
    
    def use(self, tool_input: str) -> str:
        """Executes the sandboxed code runner."""
        try:
            data = json.loads(tool_input)
            student_code = data['student_code']
            test_code = data['test_code']
            return sandbox_code_execution(student_code, test_code)
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Invalid input for CodeExecutionTool: {e}")
            return f"Error: Invalid input format for tool. Expected JSON with 'student_code' and 'test_code' keys. Details: {e}"

class GradeFromRubricTool(AbstractTool):
    """A tool for the RubricAligner to generate the final structured grade for code."""
    name = "grade_code_from_rubric"
    description = "Generates a structured JSON grade for a programming assignment."
    
    EXTRACTION_PROMPT_TEMPLATE = """
You are a teaching assistant filling out a JSON grading form for a programming assignment. Your response MUST be ONLY the JSON object.

**Grading Rubric:**
{rubric}

**Test Results (from CodeRunner):**
{test_results}

**Static Analysis (from StaticAnalyzer):**
{static_analysis}

**Logic & Efficiency Review (from LogicAndEfficiency):**
{logic_review}

**JSON Schema to Generate:**
```json
{schema}
```

**Full Code Submission to Grade:**
---
{code}
---

Your JSON Output:
"""
    def __init__(self, llm: AbstractChatModel):
        self.llm = llm

    def use(self, tool_input: str) -> str:
        """Executes the structured JSON generation for the code grade."""
        logger.info("RubricAligner is generating the final structured grade for the code.")
        try:
            input_data = json.loads(tool_input)
            prompt = self.EXTRACTION_PROMPT_TEMPLATE.format(
                schema=json.dumps(FinalGrade.model_json_schema(), indent=2),
                **input_data
            )
            response_text = self.llm.chat([{"role": "system", "content": prompt}])
            if response_text.strip().startswith("```json"):
                response_text = response_text.strip()[7:-3]
            validated_grade = FinalGrade.model_validate_json(response_text)
            return validated_grade.model_dump_json(indent=2)
        except Exception as e:
            logger.error(f"Failed to generate structured grade for code: {e}", exc_info=True)
            return f"Error: Could not generate valid grade JSON. Details: {e}"

# --- Step 3: Main Code Grading Orchestration ---
async def grade_single_submission(submission_doc, test_code, rubric, run_tests: bool):
    """Orchestrates the multi-agent grading process for a single code submission."""
    submission_text = submission_doc.page_content
    submission_filename = Path(submission_doc.metadata.get("source", "unknown_submission")).name
    logger.info(f"--- Starting code grading for: {submission_filename} (Run tests: {run_tests}) ---")

    llm = OpenAIAdapter(
        api_key=settings.api_keys.openai_api_key,
        model_name=settings.models.get("openai_gpt4", {"model_name": "gpt-4o"}).model_name
    )

    # --- Define the "Code Review Committee" ---
    # Agents are created dynamically based on whether execution is needed.
    static_analyzer = create_agent(
        llm,
        "A senior developer. Analyze the code for style, clarity, comments, and complexity. Do not run it."
    )
    logic_reviewer = create_agent(
        llm,
        "A principal software architect. Review the code for its algorithmic approach, logic, and efficiency."
    )
    rubric_aligner = create_agent(
        llm,
        "A teaching assistant. Use the 'grade_code_from_rubric' tool to generate the final grade.",
        [GradeFromRubricTool(llm)]
    )
    
    workers = {
        "StaticAnalyzer": static_analyzer,
        "LogicAndEfficiency": logic_reviewer,
        "RubricAligner": rubric_aligner
    }
    
    # Conditionally add the CodeRunner agent to the team
    if run_tests:
        code_runner = create_agent(
            llm,
            "A QA Engineer. Use the 'run_code_with_tests' tool to execute student code against unit tests.",
            [CodeExecutionTool()]
        )
        workers["CodeRunner"] = code_runner
    
    manager_agent = create_agent(llm, "The lead developer managing the code review.")
    manager_agent.planner = ManagerPlanner(llm, workers)

    team_runner = HierarchicalAgentRunner(manager_agent, workers, max_steps=8)
    
    # --- Dynamically construct the manager's prompt ---
    # The workflow instructions change based on whether the CodeRunner is active.
    workflow_steps = [
        "1. Delegate to the `StaticAnalyzer` and `LogicAndEfficiency` agents for their reviews."
    ]
    if run_tests:
        # Insert the execution step at the beginning if enabled.
        workflow_steps.insert(0, "1. Delegate to the `CodeRunner` to execute the code against the tests.")
        # Renumber subsequent steps
        workflow_steps[1] = "2. " + workflow_steps[1][3:]
        workflow_steps.append("3. Synthesize all results.")
        workflow_steps.append("4. Delegate to the `RubricAligner` with all information to get the final grade.")
    else:
        workflow_steps.append("2. Synthesize their reviews.")
        workflow_steps.append("3. Delegate to the `RubricAligner` with the reviews to get the final grade.")
    
    workflow_steps.append("5. Present the structured grade as your final answer.")
    
    manager_prompt = f"""
Please coordinate your team to grade the following student programming assignment.

**Workflow:**
{"\n".join(workflow_steps)}

**Rubric:**
{rubric}

**Unit Tests (for context, not execution unless CodeRunner is used):**
```python
{test_code if run_tests else "N/A - Execution is disabled."}
```

**Student Code Submission:**
```python
{submission_text}
```
"""
    
    try:
        final_evaluation = await team_runner.arun(manager_prompt)
        logger.info(f"Successfully completed grading for {submission_filename}")
        return final_evaluation
    except Exception as e:
        logger.error(f"Agent run failed for {submission_filename}: {e}", exc_info=True)
        return json.dumps({"error": f"Failed to grade submission {submission_filename}. Reason: {e}"})

async def main(submissions_dir, rubric_path, output_dir, tests_path=None, run_tests=True):
    """Main function to run the batch grading process for code."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    rubric_content = DocumentLoader.load_file_content(Path(rubric_path))
    if not rubric_content:
        logger.critical(f"Could not load rubric from '{rubric_path}'. Exiting.")
        return

    test_code_content = None
    if run_tests:
        if not tests_path:
            logger.critical("--tests argument is required when running with execution. Exiting.")
            return
        test_code_content = DocumentLoader.load_file_content(Path(tests_path))
        if not test_code_content:
            logger.critical(f"Could not load unit tests from '{tests_path}'. Exiting.")
            return

    student_submissions = DocumentLoader.load_directory(submissions_dir)
    if not student_submissions:
        logger.warning(f"No submissions found in '{submissions_dir}'. Exiting.")
        return

    for submission in student_submissions:
        try:
            grade_json = await grade_single_submission(submission, test_code_content, rubric_content, run_tests)
            original_filename = Path(submission.metadata["source"]).stem
            report_filepath = output_path / f"{original_filename}_grade_report.txt"
            report_content = format_report(grade_json, Path(submission.metadata["source"]).name)
            with open(report_filepath, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info(f"✅ Grade report saved to: {report_filepath}")
        except Exception as e:
            logger.error(f"A critical error occurred while processing {submission.metadata.get('source', 'a submission')}. Skipping. Error: {e}", exc_info=True)
    
    logger.info("\n--- Programming Grading Batch Complete ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent AI Programming Autograder")
    parser.add_argument("--submissions", type=str, required=True, help="Directory with student code submissions.")
    parser.add_argument("--rubric", type=str, required=True, help="Path to the grading rubric .txt file.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save grade reports.")
    parser.add_argument("--tests", type=str, help="Path to the pytest unit tests file. Required unless --no-run is specified.")
    parser.add_argument("--no-run", action="store_true", help="Disable code execution. The grader will only perform static analysis.")
    args = parser.parse_args()
    
    run_tests_flag = not args.no_run

    # Create dummy files and folders for demonstration if they don't exist
    Path(args.submissions).mkdir(exist_ok=True)
    Path(args.output).mkdir(exist_ok=True)

    if not list(Path(args.submissions).glob('*')):
        (Path(args.submissions) / "student1_assignment.py").write_text("def add(a, b):\n    return a + b\n")
    
    if run_tests_flag and args.tests and not Path(args.tests).exists():
        (Path(args.tests)).write_text("from temp_student_code import add\n\ndef test_add():\n    assert add(2, 3) == 5\n\ndef test_add_negative():\n    assert add(-1, -1) == -2\n")

    if not Path(args.rubric).exists():
        (Path(args.rubric)).write_text("- Correctness (10 pts): Passes all unit tests.\n- Style (5 pts): Follows PEP 8.")

    # Run the main async function
    asyncio.run(main(args.submissions, args.rubric, args.output, args.tests, run_tests_flag))