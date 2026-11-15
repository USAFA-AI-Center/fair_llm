# <REVIEWED_APPROVED>
# fairlib/modules/security/local_workspace.py
"""LocalWorkspace: runs each command on this host in a child of its own.

The child starts on the launcher beside this module, confines itself to the
level required, attests it to the parent and becomes the command. That mechanism
is private to this backend: everything here reaches it through BoundedRunner.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from typing import Optional, Sequence

from fairlib.core.interfaces.workspace import AbstractWorkspace
from fairlib.core.sandbox import (
    ComputeBounds,
    ExecConfinement,
    ExecResult,
    Isolation,
    IsolationLevel,
)
from fairlib.modules.security.bounded_runner import BoundedRunner, bounded_pool

__all__ = ["LocalWorkspace"]


async def _stopped(running: "asyncio.Future[ExecResult]") -> None:
    """Wait out a run whose caller was cancelled, and take its outcome off the future.

    A further cancel changes nothing: the first is on its way to the caller, and
    the run is already being stopped.
    """
    while not running.done():
        try:
            await asyncio.wait({running})
        except asyncio.CancelledError:
            continue
    if not running.cancelled():
        running.exception()


class LocalWorkspace(AbstractWorkspace):
    """Runs each command on this host, in a fresh process group that dies with the call."""

    def __init__(self) -> None:
        self._runner = BoundedRunner()
        self._isolation = Isolation(
            levels=self._runner.available_levels(),
            fairlib_inside=True,
            unavailable_reason=self._runner.unavailable_reason(),
        )

    @property
    def isolation(self) -> Isolation:
        """The levels this host reaches; the filesystem is this host's."""
        return self._isolation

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
        """Run command on a pool thread, keeping the loop free.

        A cancelled await stops the run and returns once the process group is
        dead: a run still queued never starts, and one that started is waited
        out, so nothing of it outlives the call. See AbstractWorkspace.exec.
        """
        cancel = threading.Event()
        # The run reads the caller's context, the level a bounded child is
        # confined at, so the pool thread runs it in a copy of that context.
        pending = bounded_pool().submit(
            contextvars.copy_context().run,
            self._runner.run_command,
            command,
            bounds=limits,
            cwd=cwd,
            stdin=stdin,
            required=required,
            confinement=confinement,
            cancel=cancel,
            label=label,
        )
        running = asyncio.wrap_future(pending)
        try:
            await asyncio.wait({running})
        except asyncio.CancelledError:
            cancel.set()
            pending.cancel()
            await _stopped(running)
            raise
        return running.result()
