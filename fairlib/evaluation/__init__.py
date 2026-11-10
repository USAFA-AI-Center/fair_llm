# <NOT_REVIEWED>
# fairlib/evaluation/__init__.py
"""Evaluate an agent on a set of tasks, and measure a chat model under load.

An adopter evaluates their own agent with three pieces. They write an
AgentBuilder, an async callable whose (task, workspace) call returns a new
agent for every run of a task; they declare their tasks as TaskSpec records,
each with a prompt and a Checker, an async callable that reads a CheckContext
and answers a CheckResult after the run; and they pass both to
arun_cell(builder, tasks, out_dir=..., label=...), which runs every
task in a fresh workspace, counts the typed events on the agent's own bus,
and writes the evidence as JSONL under out_dir. write_report(out_dir) then
writes the SUMMARY table, one row per label and condition. A variant is a second
builder, or a settings_overlay around the call, under its own label.

The grid is one such builder: routes (chat models configured as aliases
in a settings document) times planners times named settings conditions,
over a packaged task set with deterministic checkers. Its concrete
construction lives in fairlib.evaluation.composition, and the command line
(python -m fairlib.evaluation) drives it. The package is pytest-free and
imports no model at package import. fairlib.evaluation.load measures one
chat model under concurrent calls (run_load, LoadProfile, LoadReport)
against a recorded baseline.
"""

from fairlib.core.interfaces.evaluation import AgentBuilder, Checker
from fairlib.core.types import CheckContext, CheckResult
from fairlib.evaluation.conditions import CONDITIONS, Condition, condition_by_name
from fairlib.evaluation.load import LoadProfile, LoadReport, run_load
from fairlib.evaluation.report import write_report
from fairlib.evaluation.runner import CellResult, TaskResult, arun_cell
from fairlib.evaluation.tasks import TASKS, select_tasks, task_by_id

__all__ = [
    "CONDITIONS",
    "TASKS",
    "AgentBuilder",
    "CellResult",
    "CheckContext",
    "CheckResult",
    "Checker",
    "Condition",
    "LoadProfile",
    "LoadReport",
    "TaskResult",
    "arun_cell",
    "condition_by_name",
    "run_load",
    "select_tasks",
    "task_by_id",
    "write_report",
]
