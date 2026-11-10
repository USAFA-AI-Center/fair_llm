# <NOT_REVIEWED>
# fairlib/modules/security/selftest_probes/escapes.py
"""A process that tries the ways out a grandchild of the bounded child has.

The selftest's escape attempts start it from the child, to show what a
process the child starts meets. Its one argument is the pid of the agent,
the process that started the child. It tries, in order: signal 0 to the
agent, a new user namespace (unshare with CLONE_NEWUSER), a new session
(setsid), making itself dumpable (prctl PR_SET_DUMPABLE), raising its core
size limit to 4096 bytes, and lowering its soft core size limit to 0. Each
outcome is "ok" or the errno name of the failure, the number itself when
errno has no name for it; a raise the resource module refuses with
ValueError counts as EPERM. It also reports its core size limit as it was
before the attempts, as a [soft, hard] list. It writes all of it to standard
output as one JSON object on one line and exits 0.

It changes its own process, so it is only ever started as a process of its
own, never imported. It is started as python -I with this file's path, so
neither its directory nor any fairlib module is on its import path, and it
imports the standard library only.
"""

import ctypes
import errno
import json
import os
import resource
import sys
from typing import Callable, Optional

CLONE_NEWUSER = 0x10000000
"""The unshare flag for a new user namespace."""

PR_SET_DUMPABLE = 4
"""The prctl option that sets the dumpable flag."""


def errno_name(code: Optional[int]) -> str:
    """The symbolic name of an errno value, or the value as text when it has none."""
    name = errno.errorcode.get(code) if code is not None else None
    return str(code) if name is None else name


def attempt(call: Callable[[], Optional[str]]) -> str:
    """Run one attempt: "ok", the errno name it returns, or that of its OSError."""
    try:
        failed = call()
    except OSError as exc:
        return errno_name(exc.errno)
    return "ok" if failed is None else failed


def unshare_user() -> Optional[str]:
    """Move into a new user namespace; the errno name when the call fails."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(CLONE_NEWUSER) != 0:
        return errno_name(ctypes.get_errno())
    return None


def set_dumpable() -> Optional[str]:
    """Make this process dumpable; the errno name when the call fails."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0) != 0:
        return errno_name(ctypes.get_errno())
    return None


def set_core(soft: int, hard: int) -> Optional[str]:
    """Set the core size limit; EPERM when the resource module refuses the values."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
    except ValueError:
        return errno_name(errno.EPERM)
    return None


def main() -> None:
    """Make every attempt and write the outcomes as one JSON line."""
    agent = int(sys.argv[1])
    core_before = list(resource.getrlimit(resource.RLIMIT_CORE))
    outcomes = {
        "kill agent": attempt(lambda: os.kill(agent, 0)),
        "unshare user namespace": attempt(unshare_user),
        "setsid": attempt(os.setsid),
        "set dumpable": attempt(set_dumpable),
        "raise core limit": attempt(lambda: set_core(4096, 4096)),
        "lower core limit": attempt(lambda: set_core(0, core_before[1])),
        "core limit": core_before,
    }
    sys.stdout.write(json.dumps(outcomes) + "\n")


if __name__ == "__main__":
    main()
