# <NOT_REVIEWED>
"""The evaluation contracts: what builds the agent, and what decides a run.

A TaskSpec, in fairlib.core.types, is the adopter's declaration of a task: the
prompt the agent receives, the checker that decides success after the run, the
tool names the task may use, and the fixture tree its workspace starts from. An
AgentBuilder builds the agent for each run of a task. The evaluation runner reads
both; nothing here runs a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Awaitable, Callable

from fairlib.core.interfaces.agent import AbstractAgent
from fairlib.core.types import CheckContext, CheckResult, TaskSpec

__all__ = ["AgentBuilder", "Checker"]

AgentBuilder = Callable[[TaskSpec, Path], Awaitable[AbstractAgent]]
"""An async callable that builds the agent for one run of a task.

task is the declaration the run is for, whose tools it may read. workspace is
the run's directory, already populated.

Every builder keeps three rules. Each call returns a new agent, so a run never
sees another run's memory. Tools that touch files are rooted at workspace, the
directory the task's checker reads after the run. The agent's run publishes on
agent.events (AbstractAgent.events), the bus its counts and its trace come from.

A builder that cannot build an agent for task refuses with a FairlibError, or an
ImportError for a missing optional dependency.
"""

Checker = Callable[[CheckContext], Awaitable[CheckResult]]
"""An async callable that decides one run's success after the run ends.

The agent never sees it. It reads the final answer, the run's workspace and the
run's trace from its CheckContext and returns a CheckResult. It must not stop on
what the workspace holds. The workspace is untrusted when the checker reads it:
the agent's tools wrote it, so a checked path may have become a link, a directory
or a pipe. It opens a checked path without following a link and without blocking,
and hands blocking work to a thread. Such a path reads as passed=False or a
refusal with a FairlibError.
"""
