"""The one write rule for the files fairlib persists.

Session, checkpoint, trace, budget-ledger, work-queue and agent-config files
are written through write_text_atomic: the text goes to a fresh temporary
file in the target's directory, is flushed to disk, and replaces the target
in one rename, so a crash leaves either the previous file or the new one,
never a torn file. A store author writing a backend of their own uses the
same helper.
"""

from __future__ import annotations

import os
import stat
import uuid
from pathlib import Path

from fairlib.core.errors import ConfigurationError
from fairlib.core.limits import exception_text

__all__ = ["write_text_atomic"]

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _kept_mode(target: Path) -> int | None:
    """Return the permission bits of an existing regular file at target.

    A missing target, or anything that is not a regular file (a symlink
    included, which is never followed), counts as new and returns None.
    """
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return stat.S_IMODE(info.st_mode)


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry change to disk where the platform allows it."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_text_atomic(path: str | Path, text: str, *, mode: int = 0o600) -> Path:
    """Write text to path as UTF-8 so a crash never leaves a torn file.

    The text is written to a temporary file created exclusively in the
    target's directory (a symlink there is never followed), flushed and
    fsynced, then renamed over the target, and the directory is fsynced. A
    new file is created with mode (the process umask applies, as to any
    open); replacing an existing regular file keeps that file's permission
    bits. A symlink at the target is not written through: the link is
    replaced by a regular file and the file it named is left as it was. On
    any failure the temporary file is removed and the previous file stays
    in place. Returns the target path.

    Raises:
        ConfigurationError: When the text cannot be encoded as UTF-8 (a
            lone surrogate).
        OSError: When the directory cannot be written.
    """
    target = Path(path)
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ConfigurationError(
            f"Cannot write {target}: the text is not valid UTF-8 "
            f"({exception_text(exc)})."
        ) from exc
    kept = _kept_mode(target)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _NOFOLLOW, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if kept is not None:
            os.chmod(tmp, kept)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(target.parent)
    return target
