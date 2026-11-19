<!-- guide: ch13 "Installing fairlib and Running the Demos", sections "What Each Demo Family Needs", "Structured Output and Evaluation Demos", "demo_committee_of_agents_essay_autograder.py", "demo_committee_of_agents_coding_autograder.py", "A Good Learning Order Through the Repository"; ch03 "Advanced Capabilities - From Single Agents to Collaborative Systems", sections "Multi-Agent Collaboration: The ``Committee of Agents''", "Technical Implementation:", "Practical Security Considerations"; ch04 "The Expert's Guide - Building a Self-Diagnosing Agent", section "A Better Grounding Point: Start from the Autograder Committees"; code from demos/autograders/autograder_common.py, demos/autograders/demo_committee_of_agents_essay_autograder.py, demos/autograders/demo_committee_of_agents_coding_autograder.py -->

# Autograders

The autograders treat grading as a team job.
A manager agent delegates to specialist reviewers, each a worker agent with one focused job.
Then a grading tool combines their reviews into a typed grade against a rubric.
This tutorial reads the two committees and the helper file they share.
The essay committee checks facts against course materials.
The coding committee runs the student's tests in a confined child process.
In the [learning path](index.md) the autograders come near the end, once the earlier ideas feel familiar.
They combine a team of agents, retrieval, typed output and a security manager.
Read [Multi-agent teams](multi-agent.md) first, and see [Grade with a committee of agents](../how-to/grade-with-agents.md) for the short recipe.

## Before you start

| Demo | Extras | Needs | Default model |
|---|---|---|---|
| `demo_committee_of_agents_essay_autograder.py` | `local`, `rag` (add `documents` to grade `.docx` or `.pdf` essays) | a GPU with about 30 GB | `Qwen/Qwen2.5-14B-Instruct` |
| `demo_committee_of_agents_coding_autograder.py` | `local`, and `pytest` | a GPU with about 30 GB; Linux x86_64 with Landlock ABI 4 or later and seccomp | `Qwen/Qwen2.5-14B-Instruct` |

On a host without that sandbox, the coding committee's test run is refused, and the report says so.

Install the extras as [Install](../get-started/install.md#choose-extras) shows.
To run a demo on another model, set `FAIR_LLM_DEMO_MODEL`, as [Provider keys](../get-started/provider-keys.md#models-for-the-demos) shows.

## The shared helper

Both committees import `autograder_common.py` from beside them.
It builds a seat, prints what each seat and the manager's scheduler do, and files each review into the case folder.

<!-- fmt: off -->

??? example "demos/autograders/autograder_common.py"

    ```python title="demos/autograders/autograder_common.py"
    --8<-- "demos/autograders/autograder_common.py"
    ```

<!-- fmt: on -->

### What to look for

- **A seat is a SimpleAgent.** `create_agent` builds one seat: a registry of its tools, a `ReActPlanner` with the seat's role, and a `ToolExecutor`. A seat that runs code also gets a security manager.
- **Labelled output.** `watch_seat` subscribes to one seat's bus and labels each line with the seat's name. It prints each tool call and its result, each `PlannerParseErrorEvent` and each `LoopGuardTrippedEvent`.
- **The schedule.** `show_schedule` prints each `ToolBatchScheduledEvent` of the manager: how the executor grouped one turn's calls, `PARALLEL` or `sequential`, with each group's side effect.
- **Filing from typed output.** `CaseClerk.file_result` reads the typed `output` of each `ToolCallPostEvent`. A `WorkerSummaryResult` from a reviewer is saved as that seat's file in the case folder. A `GradeResult` from the grading tool is kept as the grade. Nothing is parsed out of the text the model read.
- **The score.** `score_line` prints the grade's `final_score` out of the sum of each criterion's `max_score`. `format_report` writes the overall feedback and one line per criterion.

## Grade essays

For each essay, a manager delegates to three reviewers.
`fact_checker` checks claims against course materials, `clarity_style_checker` reviews the writing, and `content_analyst` judges the argument.
Then the manager calls `GradeEssayFromRubricTool`.

<!-- fmt: off -->

??? example "demos/autograders/demo_committee_of_agents_essay_autograder.py"

    ```python title="demos/autograders/demo_committee_of_agents_essay_autograder.py"
    --8<-- "demos/autograders/demo_committee_of_agents_essay_autograder.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/autograders/demo_committee_of_agents_essay_autograder.py
```

With no arguments it grades three built-in essays against built-in course materials.
`--help` lists the flags that grade your own files.

### What to look for

- **A case folder per essay.** `write_case_folder` writes `essay.txt` and `rubric.txt` into a temporary folder. Every tool is rooted there and reads files by relative path, so no tool input carries the essay itself. The committee sees only labels such as `Essay 1`, so a file name cannot bias a reviewer.
- **Course materials to search.** `setup_knowledge_base` chunks the materials with `DocumentProcessor` and embeds them into an in-memory `ChromaDBVectorStore` with a `SentenceTransformerEmbedder`. The fact checker gets a `ReadFileTool` and a `RAGQueryTool` over a `SimpleRetriever`. It sits on the committee only when course materials are given.
- **Reviews in parallel.** Each reviewer's `WorkerAgentTool` declares `side_effect=SideEffect.READ_ONLY`. So when the manager delegates the fact check and the style review in one turn, `show_schedule` prints them as one `PARALLEL` group. The content analyst runs after them and reads their reviews.
- **The grade.** `GradeEssayFromRubricTool(llm, case)` reads the files `GRADE_INPUT` names and asks its model for a grade. It returns a `GradeResult` holding a validated `FinalGrade`, whose total is computed from the criterion scores. The tool declares `SideEffect.EXTERNAL`, so it runs alone.
- **The manager's prompt.** `build_committee` gives the manager a `PromptBuilder` with a role and worked examples of its turns. Each example is built from `Action`, `Observation`, `ToolCallBatch` and `FinalAnswer` values, so the planner renders it in the reply format.
- **The output.** One `FINAL SCORE` line per essay, and one report each in `demos/autograders/outputs/essay_autograder/`.

## Grade code

The coding committee applies the same idea to code.
`code_runner` runs the assignment's tests, `static_analyzer` reviews style, and `logic_reviewer` reviews the approach.
Then the manager calls `GradeCodeFromRubricTool`.

<!-- fmt: off -->

??? example "demos/autograders/demo_committee_of_agents_coding_autograder.py"

    ```python title="demos/autograders/demo_committee_of_agents_coding_autograder.py"
    --8<-- "demos/autograders/demo_committee_of_agents_coding_autograder.py"
    ```

<!-- fmt: on -->

Run it from the repository root:

```bash
python demos/autograders/demo_committee_of_agents_coding_autograder.py
```

With no arguments it grades three built-in submissions.
`--no-run` leaves the test run out, and `--help` lists the other flags.

### What to look for

- **Tests in a confined child.** The code runner's tool is `CodeExecutionTool(case, wall_seconds=GRADING_WALL_SECONDS)`. Its executor holds `SecurityManager.from_settings` with a bag from `CapabilityBag.for_tools`, which grants the tool, the case folder and the model. Each test run happens in an isolated child, and `on_bounded_run` prints its `BoundedRunEvent` with the level it reached. A submission that loops forever is reported as timed out after 60 seconds.
- **The test report is filed whole.** `file_test_report` saves the run's typed `CodeTestReport` as `reviews/test_results.txt`. A refused run files the refusal the model read. With `--no-run`, `write_case_folder` writes that file itself, saying the tests did not run.
- **A barrier, then a parallel pair.** The code runner keeps `WorkerAgentTool`'s default side effect, `EXTERNAL`, so the scheduler runs it alone. The two reviewers declare `READ_ONLY`, so when the manager delegates both in one turn, `show_schedule` prints them as one `PARALLEL` group.
- **The grade.** `GradeCodeFromRubricTool(llm, case)` reads the five files of `GRADE_INPUT` and returns a `GradeResult` holding a validated `FinalGrade`. `CaseClerk` keeps it as the grade.
- **The output.** One `FINAL SCORE` line per submission, and one report each in `demos/autograders/outputs/coding_autograder/`.

## Try this next

1. Change a reviewer's role in `build_committee`, and see how its review and the grade shift.
2. Point `--course-materials` at your own course notes, and grade your own essays with `--essays` and `--rubric`.
3. Run the coding committee with `--no-run`, and compare the grade it gives without the test results.
