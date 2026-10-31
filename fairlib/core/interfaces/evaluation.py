# <NOT_REVIEWED>
"""The evaluation contracts: what decides a run, and what builds the agent.

A TaskSpec, in fairlib.core.types, is the adopter's declaration of a task: the
prompt the agent receives, the checker that decides success after the run, the
tool names the task may use, and the fixture tree its workspace starts from. An
AbstractEvaluationComposition builds the agent for each run of a task. The
evaluation runner reads both; nothing here runs a model.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from fairlib.core.types import TaskSpec

if TYPE_CHECKING:
    from fairlib.core.base_agent import BaseAgent

__all__ = ["AbstractEvaluationComposition", "Checker"]

Checker = Callable[[str, Path], bool]
"""Decides one run's success from its final answer and its workspace."""


class AbstractEvaluationComposition(abc.ABC):
    """Builds the agent an evaluation runs, once for every run of a task.

    The evaluation runner (fairlib.evaluation.runner.arun_cell) calls
    build_agent once per run of a task, a re-run after an operational
    provider failure included, each time over a fresh workspace: a copy of
    the task's fixtures, or an empty directory when it has none.

    Every implementation keeps three rules. Each call returns a new agent,
    so a run never sees another run's memory; the runner refuses an agent
    it was given before in the same cell. Tools that touch files are rooted
    at workspace, the directory the task's checker reads after the run. The
    agent's run publishes on agent.events (BaseAgent.events): the runner
    counts the typed events on that bus and arun_with_trace records them,
    so an agent with no bus is refused.

    For each run the runner calls build_agent and runs the agent once with
    arun_with_trace(task.prompt); when the run returns, it reads the answer
    from the trace's output and calls the task's checker over that answer
    and the workspace. The workspace is a temporary directory, removed once
    the run and the checker are done. A result that is not a BaseAgent is
    refused, and so is an agent the runner was given before in the same
    cell or one with no bus. A FairlibError or an ImportError build_agent
    raises propagates as it is; any other exception it raises is wrapped
    in a ConfigurationError naming its type and text. Either way the cell
    stops.

    A variant is a second implementation, or a settings_overlay entered
    around the runner's call; the runner itself never applies one. The
    overlay is process-global, so run variants one after another, never as
    concurrent cells.
    """

    @abc.abstractmethod
    def build_agent(self, task: TaskSpec, workspace: Path) -> BaseAgent:
        """A new agent for one run of task, its file tools rooted at workspace.

        task is the declaration the run is for; an implementation may read
        its tools. workspace is the run's fresh directory, already populated.

        Raises:
            ConfigurationError: When the implementation cannot build an agent
                for task; the runner propagates it and the cell stops. The
                runner raises it too, wrapping any exception raised here that
                is not a FairlibError or an ImportError.
        """
        ...
