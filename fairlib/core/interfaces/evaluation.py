# <NOT_REVIEWED>
"""The evaluation declarations: one task an agent is evaluated on, and its checker.

A TaskSpec is the adopter's declaration of a task: the prompt the agent
receives, the checker that decides success after the run, the tool names
the task may use, and the fixture tree its workspace starts from. The
evaluation runner reads these fields; nothing in the record runs a model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import bounded, exact_isinstance, exact_str, type_name

__all__ = ["Checker", "TaskSpec"]

Checker = Callable[[str, Path], bool]
"""Decides one run's success from its final answer and its workspace."""


def _plain_name(value: object, what: str) -> str:
    """value as an exact str when it is a plain name, refused otherwise.

    A plain name is letters, digits, '.', '-' and '_', not starting with
    '.'. It names an evidence file or directory, so it is stricter than
    core.sandbox.is_plain_name, which allows '|', whitespace, newlines and a
    leading dot.

    Raises:
        ConfigurationError: When value is not a str or not a plain name; the
            message names what and a bounded echo of value.
    """
    name = exact_str(value) if exact_isinstance(value, str) else None
    if name is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        shown = type_name(value) if name is None else bounded(repr(name), 80)
        raise ConfigurationError(
            f"{what} must be a plain name (letters, digits, '.', '-', '_', not "
            f"starting with '.'); got {shown}."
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
        task_id: A plain name (letters, digits, dot, dash, underscore; not
            starting with a dot), unique within a run: evidence is keyed by
            it.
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
