# <NOT_REVIEWED>
# fairlib/modules/security/selftest_probes/sleeper.py
"""A process that says it is ready, then sleeps until its deadline.

The selftest starts it from a bounded child, so that a proof of the child's
process accounting has a process to find and end. Its arguments are the
seconds it lives, "1" to ignore SIGTERM (anything else keeps the default
action), and a descriptor open for writing. Once it is set up it writes the
single byte b"1" to that descriptor and closes it; then it sleeps until the
seconds have passed and exits 0. It reports nothing else.

It is started as python -I with this file's path, so neither its directory
nor any fairlib module is on its import path, and it imports the standard
library only.
"""

import os
import signal
import sys
import time


def main() -> None:
    """Report ready on the descriptor, then sleep until the deadline."""
    seconds, ignore_sigterm, ready_fd = (
        float(sys.argv[1]),
        sys.argv[2] == "1",
        int(sys.argv[3]),
    )
    if ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.write(ready_fd, b"1")
    os.close(ready_fd)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


if __name__ == "__main__":
    main()
