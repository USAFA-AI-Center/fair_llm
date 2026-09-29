"""The evaluation grid: a shipped proving instrument for how models read fairlib.

It runs a typed task set with deterministic checkers across routes (chat
models configured as aliases in a settings document), planners and named
settings conditions, records every model call's request, usage and the
events that followed it as JSONL, and renders the per-cell table. It is
pytest-free and imports no model at package import, so a test, a notebook
or the command line (python -m fairlib.evaluation) can drive it. Concrete
construction lives in fairlib.evaluation.composition; the runner and the
report are typed against fairlib's contracts.
"""

from fairlib.evaluation.conditions import (
    CONDITIONS,
    Condition,
    applied,
    condition_by_name,
)
from fairlib.evaluation.report import (
    CellSummary,
    load_cells,
    render_diff,
    render_summary,
    write_report,
)
from fairlib.evaluation.runner import (
    CellResult,
    EvaluationComposition,
    TaskResult,
    cell_directory,
    run_cell,
)
from fairlib.evaluation.tasks import (
    FIXTURES_DIR,
    TASKS,
    TaskCategory,
    TaskSpec,
    copy_fixtures,
    select_tasks,
    task_by_id,
)

__all__ = [
    "CONDITIONS",
    "FIXTURES_DIR",
    "TASKS",
    "CellResult",
    "CellSummary",
    "Condition",
    "EvaluationComposition",
    "TaskCategory",
    "TaskResult",
    "TaskSpec",
    "applied",
    "cell_directory",
    "condition_by_name",
    "copy_fixtures",
    "load_cells",
    "render_diff",
    "render_summary",
    "run_cell",
    "select_tasks",
    "task_by_id",
    "write_report",
]
