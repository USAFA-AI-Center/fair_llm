# <NOT_REVIEWED>
# fairlib/core/interfaces/workspace.py
"""The workspace contract: where a bounded run executes."""

from __future__ import annotations

import abc
from typing import Optional, Sequence

from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)


class AbstractWorkspace(abc.ABC):
    """Where a bounded run executes: a declared isolation and one exec.

    At every level a run gets a clean environment and only descriptors 0, 1 and 2. Its
    stdin arrives whole, its stdout stays byte-exact and apart from its stderr, and what
    is kept of each is its head, at most 64 MiB. A process holding a pipe never holds
    the call. The whole process group is dead when exec returns, whatever ended it, and
    dead when the agent dies. At IsolationLevel.ISOLATED a run gets all that level
    promises: programs is an allowlist, not enforced below it, and each of paths is
    granted. A Python run, one whose code_modules is not empty, may also read the
    interpreter and the files it starts from, the fairlib package, /etc/ld.so.cache and
    each named module's files, execute the ELF loader and write /dev/null.

    A backend that lies cannot be caught at run time, so the suite's escape rows
    are what hold it.
    """

    @property
    @abc.abstractmethod
    def isolation(self) -> Isolation:
        """The levels this backend reaches, and whether it shares this host's filesystem.

        Implement it as a property that returns an Isolation. A class attribute
        also runs, but a type checker in standard mode refuses it. Where a level is
        missing you may say why in unavailable_reason, a short sentence a refusal
        quotes on one line; leave it empty when every level is reached. A tool
        needing a level not declared here is refused when it first becomes
        visible in a run, so declare every level the backend reaches.
        """

    @abc.abstractmethod
    async def exec(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[str],
        stdin: Optional[bytes],
        limits: ComputeBounds,
        required: IsolationLevel,
        confinement: ExecConfinement,
        label: str,
    ) -> ExecResult:
        """Run command to its end and report it, or refuse typed with nothing run.

        cwd None is a fresh directory you own and remove; refuse a missing cwd and,
        at ISOLATED, an ungranted one. stdin None is an immediate end of file. The
        wall clock in limits is timed_out, with the output read by then and exit_code
        None. An output bound raises ResourceBoundExceededError, and stdout_cap in
        confinement replaces limits.output_bytes for stdout alone. Refuse a bound you
        cannot hold; an unreachable level raises SandboxUnavailableError. label names
        the run in typed errors. A cancelled exec returns once the run has stopped.
        """
