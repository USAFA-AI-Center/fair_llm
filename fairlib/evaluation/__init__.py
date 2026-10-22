# <NOT_REVIEWED>
"""The evaluation grid and the load instrument: shipped proving instruments.

The grid runs a typed task set with deterministic checkers across routes (chat
models configured as aliases in a settings document), planners and named
settings conditions, records every model call's request, usage and the
events that followed it as JSONL, and renders the per-cell table. It is
pytest-free and imports no model at package import, so a test, a notebook
or the command line (python -m fairlib.evaluation) can drive it. Concrete
construction lives in fairlib.evaluation.composition; the runner and the
report are typed against fairlib's contracts. fairlib.evaluation.load
measures one chat model under concurrent calls (run_load, LoadProfile,
LoadReport) against a recorded baseline.
"""

from fairlib.evaluation.conditions import CONDITIONS, Condition, condition_by_name
from fairlib.evaluation.load import LoadProfile, LoadReport, run_load
from fairlib.evaluation.report import write_report
from fairlib.evaluation.runner import CellResult, TaskResult, run_cell
from fairlib.evaluation.tasks import TASKS, select_tasks, task_by_id

__all__ = [
    "CONDITIONS",
    "TASKS",
    "CellResult",
    "Condition",
    "LoadProfile",
    "LoadReport",
    "TaskResult",
    "condition_by_name",
    "run_cell",
    "run_load",
    "select_tasks",
    "task_by_id",
    "write_report",
]
