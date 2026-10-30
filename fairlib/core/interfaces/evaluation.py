# <NOT_REVIEWED>
"""The evaluation contracts: the task an agent runs, and what builds the agent.

A TaskSpec is the adopter's declaration of a task: the prompt the agent
receives, the checker that decides success after the run, the tool names
the task may use, and the fixture tree its workspace starts from. An
AbstractEvaluationComposition builds the agent for each run of a task. The
evaluation runner reads both; nothing here runs a model.
"""

from __future__ import annotations

import abc
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import bounded, exact_isinstance, exact_str, type_name

if TYPE_CHECKING:
    from fairlib.core.base_agent import BaseAgent

__all__ = ["AbstractEvaluationComposition", "Checker", "TaskSpec"]

Checker = Callable[[str, Path], bool]
"""Decides one run's success from its final answer and its workspace."""


_PLAIN_NAME_CHARS = 128
"""The longest plain name: one path component, well inside every file system's limit."""


def _plain_name(value: object, what: str) -> str:
    """value as an exact str when it is a plain name, refused otherwise.

    A plain name is 1 to 128 letters, digits, '.', '-' and '_', starting
    with a letter or digit and not ending with '.'. It names an evidence
    file or directory, so it is stricter than core.sandbox.is_plain_name,
    which allows '|', whitespace, newlines and a leading dot; a trailing
    dot is refused because some file systems drop it, so two names would
    share a path.

    Raises:
        ConfigurationError: When value is not a str or not a plain name; the
            message names what and a bounded echo of value.
    """
    name = exact_str(value) if exact_isinstance(value, str) else None
    if (
        name is None
        or len(name) > _PLAIN_NAME_CHARS
        or not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9_-])?", name)
    ):
        shown = type_name(value) if name is None else bounded(repr(name), 80)
        raise ConfigurationError(
            f"{what} must be a plain name (1 to {_PLAIN_NAME_CHARS} letters, "
            "digits, '.', '-' and '_', starting with a letter or digit and not "
            f"ending with '.'); got {shown}."
        )
    return name


@dataclass(frozen=True, kw_only=True)
class TaskSpec:
    """One task an agent is evaluated on.

    The checker runs once per run, synchronously, after the run ends, and
    the agent never sees it. It reads the final answer and the run's
    workspace. The workspace is untrusted when the checker reads it: the
    agent's tools wrote it, so a checked path may have become a link, a
    directory or a pipe.

    The fixture tree is the adopter's declaration, not something an agent
    writes. The runner copies it into a fresh workspace for every run, and
    refuses a tree holding a link or anything but regular files and
    directories before any agent is built. fixtures itself, and any
    directory above it, may be a link: it is resolved first, and only the
    tree under it must hold no link.

    Attributes:
        task_id: A plain name (1 to 128 letters, digits, '.', '-' and
            '_', starting with a letter or digit and not ending with '.'),
            unique within a cell: evidence is keyed by it.
        prompt: The user request the agent receives.
        check: Decides success from the final answer and the workspace.
        tools: The tool names the task may use, held as a tuple; a
            composition reads them to build the task's agent.
        fixtures: The directory each run's workspace is copied from, or
            None for a workspace that starts empty.

    Raises:
        ConfigurationError: When a field does not have the type above, or
            task_id is not a plain name.
    """

    task_id: str
    prompt: str
    check: Checker
    tools: Sequence[str] = ()
    fixtures: Optional[Path] = None

    def __post_init__(self) -> None:
        # Held as an exact str: it names evidence files and table rows.
        object.__setattr__(
            self, "task_id", _plain_name(self.task_id, "An evaluation task_id")
        )
        if not exact_isinstance(self.prompt, str):
            raise ConfigurationError(
                f"Task {self.task_id} needs a str prompt; got {type_name(self.prompt)}."
            )
        object.__setattr__(self, "prompt", exact_str(self.prompt))
        if not callable(self.check):
            raise ConfigurationError(
                f"Task {self.task_id} needs a callable check; got "
                f"{type_name(self.check)}."
            )
        if exact_isinstance(self.tools, str) or not exact_isinstance(
            self.tools, Sequence
        ):
            raise ConfigurationError(
                f"Task {self.task_id} needs tools as a sequence of tool names; got "
                f"{type_name(self.tools)}."
            )
        # Read once: a sequence may yield different items on a second read.
        names = tuple(self.tools)
        for index, name in enumerate(names):
            if not exact_isinstance(name, str):
                raise ConfigurationError(
                    f"Task {self.task_id} needs tools as a sequence of tool names; "
                    f"item {index} is {type_name(name)}."
                )
        object.__setattr__(self, "tools", tuple(exact_str(name) for name in names))
        if self.fixtures is not None and not exact_isinstance(self.fixtures, Path):
            raise ConfigurationError(
                f"Task {self.task_id} needs fixtures as a Path or None; got "
                f"{type_name(self.fixtures)}."
            )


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
