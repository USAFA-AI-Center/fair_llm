# <NOT_REVIEWED>
# fairlib/modules/security/selftest_probes/descriptors.py
"""A process that reports the descriptors it holds as it starts.

The selftest starts it from a bounded child to prove that a process the
child starts inherits no descriptor but the standard three. Its arguments
are a descriptor open for writing (the report descriptor) and a limit. It
asks fstat of every descriptor number below the limit, rather than reading
/proc, which an isolated child cannot read, and writes the open ones to the
report descriptor as one JSON list of integers in ASCII. The report
descriptor itself is in the list; the caller drops it.

It is started as python -I with this file's path, so neither its directory
nor any fairlib module is on its import path, and it imports the standard
library only. The interpreter closes this file once it has read it, before
main runs, so the scan sees the same descriptors a program passed with -c
would.
"""

import json
import os
import sys


def main() -> None:
    """Scan the descriptors below the limit and write the open ones as JSON."""
    held = []
    for fd in range(int(sys.argv[2])):
        try:
            os.fstat(fd)
        except OSError:
            continue
        held.append(fd)
    os.write(int(sys.argv[1]), json.dumps(held).encode("ascii"))


if __name__ == "__main__":
    main()
