<!-- guide: ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Multi-Agent Collaboration: The "Committee of Agents"", "Technical Implementation:"; ch04 "The Expert's Guide - Building a Self-Diagnosing Agent", sections "A Better Grounding Point: Start from the Autograder Committees", "What fairlib Already Gives You for This Design"; ch06 "The Prompt Engineering Workbench - Advanced Techniques", section "Assembling Complex Prompts with PromptBuilder"; ch12 "Installing fairlib and Running the Demos", sections "demo_committee_of_agents_essay_autograder.py", "demo_committee_of_agents_coding_autograder.py" -->

# How to grade with a committee of agents

Grade with a committee when one model should not play every role.
Each worker reviews a submission from one angle, and a manager combines the reviews into a grade against your rubric.
The grade is a validated `FinalGrade`, not free text.

## 1. Fill a case folder

Put the submission `solution.py`, the rubric `rubric.txt` and the test results `reviews/test_results.txt` in one case folder.
Every tool of the committee reads the case folder by relative path.
The reviews go into `reviews/` as well.

## 2. Build the reviewers

Each reviewer is an ordinary worker with a narrow role and a `ReadFileTool` rooted at the case folder.
`create_worker` is the helper from [How to build a team](build-a-team.md#1-build-each-worker):

```python
from pathlib import Path

from fairlib import ReadFileTool, SideEffect, WorkerAgentTool

case = Path("case")
static_analyzer = create_worker(
    llm, [ReadFileTool(case)], "A senior developer who reviews a file's style."
)
logic_reviewer = create_worker(
    llm, [ReadFileTool(case)], "An architect who reviews a file's logic."
)
committee = [
    WorkerAgentTool(
        static_analyzer,
        name="static_analyzer",
        description=(  # (1)!
            "Review a file of the case folder for style. "
            "The review is filed as reviews/static_analysis.txt."
        ),
        side_effect=SideEffect.READ_ONLY,  # (2)!
    ),
    WorkerAgentTool(
        logic_reviewer,
        name="logic_reviewer",
        description=(
            "Review a file of the case folder for its logic. "
            "The review is filed as reviews/logic_review.txt."
        ),
        side_effect=SideEffect.READ_ONLY,
    ),
]
```

1.  The description tells the manager where the review is filed, so it can pass that path to the grading tool.
2.  A reviewer changes nothing, so both reviews may run in one turn, side by side.

## 3. Add the grading tool and the manager

`GradeCodeFromRubricTool` reads the rubric, the code, the test results and the reviews from the case folder.
It asks its model to combine them into a grade:

```python
from fairlib import GradeCodeFromRubricTool, build_worker_manager

committee.append(GradeCodeFromRubricTool(llm, case))
manager = build_worker_manager(llm, committee, max_actions_per_turn=2)
```

The manager's model calls it as `grade_code_from_rubric`, with the path of each file.
For essays, `GradeEssayFromRubricTool` takes the same place.

## 4. File each review and keep the grade

A worker returns its review as text, and the grading tool reads files.
Subscribe to `ToolCallPostEvent` and save each review from the call's typed output:

```python
from fairlib import GradeResult, ToolCallPostEvent, WorkerSummaryResult

REVIEW_FILES = {
    "static_analyzer": "reviews/static_analysis.txt",
    "logic_reviewer": "reviews/logic_review.txt",
}
grades = []


def file_result(event: ToolCallPostEvent) -> None:
    if (
        isinstance(event.output, WorkerSummaryResult)
        and event.tool_name in REVIEW_FILES
    ):
        (case / REVIEW_FILES[event.tool_name]).write_text(event.output.summary)
    elif isinstance(event.output, GradeResult):
        grades.append(event.output.grade)  # (1)!


manager.events.subscribe(ToolCallPostEvent, file_result)
print(await manager.arun("Grade the submission in the case folder."))
```

1.  A `GradeResult` holds the validated `FinalGrade`.
    Read the grade from the typed output, never from the text the model read.

## The result

The manager delegates both reviews in one turn, then grades:

```python
grade = grades[0]
print(grade.final_score)
for item in grade.graded_criteria:
    print(item.criterion, item.score, item.max_score)
```

```text
9
Correctness 6 6
Style 3 4
```

`final_score` is the sum of the criterion scores.
The grader writes each criterion's score and justification and the `overall_feedback`, never the total.
A score outside 0 to `max_score` fails validation, and the tool asks its model again.

??? note "Run the student's tests in a confined child"
    You write `reviews/test_results.txt` by hand in step 1.
    A `code_runner` worker can run the tests and write it instead.
    A `code_runner` worker holds `CodeExecutionTool(case, wall_seconds=...)`, which runs a pytest file of the case folder.
    Student code is untrusted, so the worker's executor holds a `SecurityManager` and a `CapabilityBag`.
    Each test run then happens in an isolated child, and a submission that loops forever is reported as timed out.
    [How to give an agent file access](give-file-access.md#4-let-it-run-code-in-a-confined-child) shows the manager it needs.
    Keep its `WorkerAgentTool` at the default `EXTERNAL`, so it runs alone.

## See also

- Concept: [Tools](../concepts/tools.md), for typed outputs, and [Security](../concepts/security.md#where-a-tool-runs), for the isolated child.
- How-to: [Build a team](build-a-team.md), for workers and the manager.
- Demos in `demos/autograders/`:
    - [`demo_committee_of_agents_coding_autograder.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/autograders/demo_committee_of_agents_coding_autograder.py): a code runner, a static analyzer and a logic reviewer, then `GradeCodeFromRubricTool`;
    - [`demo_committee_of_agents_essay_autograder.py`](https://github.com/USAFA-AI-Center/fair_llm/blob/main/demos/autograders/demo_committee_of_agents_essay_autograder.py): a fact checker over course materials, a style checker and a content analyst, then `GradeEssayFromRubricTool`.
- Guide: chapter "Advanced Capabilities - From Single Agents to Collaborative Systems", section "Multi-Agent Collaboration: The Committee of Agents"; chapter "The Expert's Guide - Building a Self-Diagnosing Agent", section "What fairlib Already Gives You for This Design".
