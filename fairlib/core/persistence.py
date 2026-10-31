# <NOT_REVIEWED>
"""The one read and write rule for the files fairlib persists.

Session, checkpoint, trace, budget-ledger, work-queue, agent-config and
FAISS mapping files are written through write_text_atomic: the text goes to
a fresh temporary file in the target's directory, is flushed to disk, and
replaces the target in one rename, so a crash leaves either the previous
file or the new one, never a torn file. The data a session, checkpoint,
trace, work-queue or FAISS mapping file holds is checked by
strict_json_data before it is written, so anything written reads back
equal, and read_json_document reads such a file back. A store author
writing a backend of their own uses the same helpers.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
import uuid
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, NamedTuple, Optional, Sequence, Set

from fairlib.core.errors import ConfigurationError
from fairlib.core.json_utils import MAX_JSON_DEPTH, MAX_QUOTED_KEY_CHARS, nests_too_deep
from fairlib.core.limits import (
    exact_isinstance,
    exact_str,
    exception_text,
    limit,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.text_hygiene import LONE_SURROGATE, log_safe

__all__ = [
    "checked_storage_id",
    "fsync_directory",
    "is_storage_id",
    "json_document_text",
    "read_json_document",
    "shown_file_names",
    "strict_json_data",
    "write_text_atomic",
]

logger = get_logger(__name__)

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_READ_CHUNK_BYTES = 1 << 16
_STORAGE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")
_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
# Ints this long are measured against the interpreter's limit on the digits
# of an int written as decimal text; shorter ones are always within it.
_LONG_INT_BITS = 10_000
# How many skipped file names a warning names, and the longest one shown.
_SHOWN_NAMES = 20
_SHOWN_NAME_CHARS = 255
# A directory fsync failing with one of these means the platform cannot
# sync a directory, which is not worth a warning.
_CANNOT_SYNC_A_DIRECTORY = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})
# Directories whose failed fsync was warned about; cleared when it is full.
_UNSYNCED_DIRECTORIES: set[str] = set()
_UNSYNCED_DIRECTORIES_MAX = 256


class _Path(NamedTuple):
    """One step of the key path to a value, linked to its parent."""

    parent: Optional["_Path"]
    step: object


def _rendered_path(path: Optional[_Path]) -> str:
    steps: list[str] = []
    while path is not None:
        step = path.step
        if type(step) is int:
            steps.append(f"[{step}]")
        elif _PLAIN_KEY.fullmatch(str(step)):
            steps.append(f".{step}")
        else:
            steps.append(f"[{json.dumps(str(step)[:MAX_QUOTED_KEY_CHARS])}]")
        path = path.parent
    return "$" + "".join(reversed(steps))


def strict_json_data(value: object, *, what: str) -> Any:
    """Return value rebuilt from its real storage as strict JSON data.

    The result holds only exact dict, list, str, int, float, bool and None,
    with str keys, finite floats and text that is valid UTF-8, nested no
    deeper than MAX_JSON_DEPTH (the value itself is level 1), so a writer
    can write it and read it back equal. Each value is classified by its
    real type and read through the base type's own methods (dict.items,
    list.copy, str.__str__, int.__int__, float.__float__), so none of the
    value's own methods runs, and a subclass of a JSON type is copied as the
    base value it stores. A list is copied as it stands at one moment. This
    is the verify half of convert-then-verify: a writer converts its own
    types first (plain_data writes an enum member as its value), then this
    refuses anything left that JSON does not have.

    Args:
        value: The document to check.
        what: What the document is, named first in a refusal.

    Raises:
        ConfigurationError: Naming what and the key path, for a tuple, set,
            datetime, dataclass or any other type JSON does not have, a key
            that is not a str, two keys that store the same text, a float
            that is not finite, an int too long to write as decimal text, a
            lone surrogate in a key or a str, or nesting too deep.
    """
    return _strict(value, what, None, 1)


def _strict(value: object, what: str, path: Optional[_Path], depth: int) -> Any:
    if value is None or exact_isinstance(value, bool):
        return value
    if exact_isinstance(value, str):
        text = exact_str(value)
        if LONE_SURROGATE.search(text):
            raise ConfigurationError(
                f"{what} holds text with a lone surrogate at {_rendered_path(path)}, "
                "which is not valid UTF-8."
            )
        return text
    if exact_isinstance(value, int):
        number = int.__int__(value)
        if number.bit_length() > _LONG_INT_BITS:
            try:
                int.__repr__(number)
            except ValueError as exc:
                raise ConfigurationError(
                    f"{what} holds an int too long to write as decimal text at "
                    f"{_rendered_path(path)}."
                ) from exc
        return number
    if exact_isinstance(value, float):
        number = float.__float__(value)
        if not math.isfinite(number):
            raise ConfigurationError(
                f"{what} holds the non-finite float {number!r} at "
                f"{_rendered_path(path)}; JSON numbers are finite."
            )
        return number
    if not exact_isinstance(value, (list, dict)):
        raise ConfigurationError(
            f"{what} holds {type_name(value)} at {_rendered_path(path)}, which is "
            "not JSON data (dict, list, str, int, float, bool or None)."
        )
    if depth > MAX_JSON_DEPTH:
        raise ConfigurationError(
            f"{what} nests deeper than {MAX_JSON_DEPTH} levels at "
            f"{_rendered_path(path)}."
        )
    if exact_isinstance(value, list):
        return [
            _strict(item, what, _Path(path, index), depth + 1)
            for index, item in enumerate(list.copy(value))
        ]
    copied: dict[str, Any] = {}
    for key, item in dict.items(value):  # type: ignore[arg-type]
        if not exact_isinstance(key, str):
            raise ConfigurationError(
                f"{what} has a key of type {type_name(key)} at "
                f"{_rendered_path(path)}; JSON keys are str."
            )
        text = exact_str(key)
        if LONE_SURROGATE.search(text):
            raise ConfigurationError(
                f"{what} has a key with a lone surrogate at {_rendered_path(path)}, "
                "which is not valid UTF-8."
            )
        if text in copied:
            raise ConfigurationError(
                f"{what} holds two keys with the same text at "
                f"{_rendered_path(_Path(path, text))}."
            )
        copied[text] = _strict(item, what, _Path(path, text), depth + 1)
    return copied


def read_only_containers(value: object, *, what: str) -> Any:
    """Return value with every dict as a read-only mapping and every list as a tuple.

    Anything that is not a dict, list or tuple is kept as it is, so the result
    is only as frozen as the values it holds.

    Args:
        value: The data to copy.
        what: What the data is, named first in a refusal.

    Raises:
        ConfigurationError: Naming what, when a container holds itself,
            directly or through another, or nests too deep to copy.
    """
    try:
        return _read_only(value, what, set())
    except RecursionError as exc:
        raise ConfigurationError(f"{what} nests too deep to copy.") from exc


def _read_only(value: Any, what: str, active: Set[int]) -> Any:
    if not exact_isinstance(value, (dict, list, tuple)):
        return value
    if id(value) in active:
        raise ConfigurationError(f"{what} holds a container that contains itself.")
    active.add(id(value))
    try:
        if exact_isinstance(value, dict):
            return MappingProxyType(
                {key: _read_only(item, what, active) for key, item in value.items()}
            )
        return tuple([_read_only(item, what, active) for item in value])
    finally:
        active.discard(id(value))


def plain_containers(value: object, *, what: str) -> Any:
    """Return value with read-only mappings and dicts as dicts and tuples and lists as lists.

    Anything else is kept as it is.

    Args:
        value: The data to copy.
        what: What the data is, named first in a refusal.

    Raises:
        ConfigurationError: Naming what, when value holds itself or nests too
            deep to copy.
    """
    try:
        return _plain(value)
    except RecursionError as exc:
        raise ConfigurationError(f"{what} holds itself or nests too deep.") from exc


def _plain(value: Any) -> Any:
    if exact_isinstance(value, (dict, MappingProxyType)):
        return {key: _plain(item) for key, item in value.items()}
    if exact_isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def json_document_text(value: Any) -> str:
    """Return the stable text of a strict JSON document: sorted keys, indent 2, ASCII.

    value is the result of strict_json_data, which holds no value the
    encoder refuses.
    """
    return json.dumps(value, allow_nan=False, sort_keys=True, indent=2)


def _refusing_repeated_keys(
    where: str,
) -> Callable[[list[tuple[str, Any]]], dict[str, Any]]:
    def build(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ConfigurationError(
                    f"{where} repeats the key "
                    f"{json.dumps(key[:MAX_QUOTED_KEY_CHARS])}, so which value "
                    "it means is ambiguous."
                )
            result[key] = item
        return result

    return build


def read_json_document(path: str | Path, *, what: str) -> Any:
    """Read a persisted JSON file fairlib or a 0.6.4 writer wrote.

    The bytes are decoded as strict UTF-8 and parsed as one JSON value. NaN,
    Infinity and -Infinity are accepted, because earlier writers wrote them
    (the next save of such a value refuses it, see strict_json_data). The
    shape of the value is the caller's to check. When
    limits.persistence.max_document_bytes is set, at most one byte past it
    is read, and a longer file is refused; 0, the default, reads the whole
    file.

    Args:
        path: The file to read.
        what: What the file is, named with the path in a refusal.

    Raises:
        ConfigurationError: Naming the file, when it is longer than
            limits.persistence.max_document_bytes, not valid UTF-8 or not
            one JSON value, repeats a key in an object, holds a number too
            long to read, or nests deeper than MAX_JSON_DEPTH.
        OSError: When the file cannot be read (FileNotFoundError included).
    """
    target = Path(path)
    where = f"{what} {target}"
    with open(target, "rb") as handle:
        raw = _read_capped(handle.fileno(), where)
    return _parse_document(raw, where)


def _read_json_document_no_follow(
    path: str | Path, *, what: str, dir_fd: Optional[int] = None
) -> Any:
    """Read a persisted JSON file as read_json_document does, never through a link.

    The file is opened by _open_regular_no_follow, so a symbolic link at
    the path, or anything that is not a regular file, is refused before a
    byte is read. The day ledger, its deferred side files and the work
    queue's claim markers are read this way: a link planted at one of those
    paths never makes fairlib read, or later replace, the file it names.
    With dir_fd, path is a name inside the directory that descriptor holds
    open, so the directory is not looked up by path again.

    Raises:
        ConfigurationError: As read_json_document does, and when the path is
            a symbolic link or not a regular file.
        OSError: When the file cannot be opened or read (FileNotFoundError
            included).
    """
    target = Path(path)
    where = f"{what} {target}"
    fd = _open_regular_no_follow(target, where, dir_fd=dir_fd)
    try:
        raw = _read_capped(fd, where)
    finally:
        os.close(fd)
    return _parse_document(raw, where)


def _open_regular_no_follow(
    target: Path, where: str, *, dir_fd: Optional[int] = None
) -> int:
    """Open target for reading without following a link; return the descriptor.

    One open with O_NOFOLLOW, never a check of the path followed by an open
    of it, so a link swapped in between cannot be followed. The open does
    not block, so a FIFO planted at the path cannot stall it, and the
    descriptor is checked to be a regular file before it is returned.

    Raises:
        ConfigurationError: Naming the file, when it is a symbolic link (the
            open fails with ELOOP) or not a regular file.
        OSError: When the open fails otherwise (FileNotFoundError included).
    """
    try:
        fd = os.open(
            target, os.O_RDONLY | _NOFOLLOW | _CLOEXEC | _NONBLOCK, dir_fd=dir_fd
        )
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ConfigurationError(
                f"{where} is a symbolic link, which is never followed."
            ) from exc
        raise
    try:
        regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except BaseException:
        os.close(fd)
        raise
    if not regular:
        os.close(fd)
        raise ConfigurationError(f"{where} is not a regular file.")
    return fd


def _read_capped(fd: int, where: str) -> bytes:
    """Read fd to its end, refusing more than limits.persistence.max_document_bytes.

    With the cap set, at most one byte past it is read before the refusal;
    0 reads everything.
    """
    cap = limit("limits", "persistence", "max_document_bytes")
    chunks: list[bytes] = []
    taken = 0
    while True:
        want = (
            _READ_CHUNK_BYTES if cap == 0 else min(_READ_CHUNK_BYTES, cap + 1 - taken)
        )
        if want <= 0:
            break
        chunk = os.read(fd, want)
        if not chunk:
            break
        chunks.append(chunk)
        taken += len(chunk)
    if cap and taken > cap:
        raise ConfigurationError(
            f"{where} is longer than limits.persistence.max_document_bytes "
            f"({cap} bytes)."
        )
    return b"".join(chunks)


def _parse_document(raw: bytes, where: str) -> Any:
    """Decode raw as strict UTF-8 and parse it as one JSON value (see read_json_document)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(
            f"{where} is not valid UTF-8: {exception_text(exc)}"
        ) from exc
    decoder = json.JSONDecoder(object_pairs_hook=_refusing_repeated_keys(where))
    try:
        value = decoder.decode(text)
    except RecursionError as exc:
        raise ConfigurationError(f"{where} nests too deep to read.") from exc
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"{where} is not one JSON value: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}."
        ) from exc
    except ValueError as exc:
        # The decoder's only other ValueError is the interpreter's limit on
        # the digits of an int it converts.
        raise ConfigurationError(f"{where} holds a number too long to read.") from exc
    if nests_too_deep(value):
        raise ConfigurationError(f"{where} nests deeper than {MAX_JSON_DEPTH} levels.")
    return value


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


def fsync_directory(directory: Path) -> None:
    """Flush a directory entry change to disk where the platform allows it.

    Nothing is raised. A directory that cannot be opened, or a platform that
    cannot sync a directory, is left as it is. A sync that fails otherwise
    (an I/O error) logs a warning, since the rename it should make durable
    may not survive a power loss: at most once per directory until 256
    directories have warned, when the record starts over.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in _CANNOT_SYNC_A_DIRECTORY:
            _warn_unsynced_directory(directory, exc)
    finally:
        os.close(dir_fd)


def _fsync_directory_confirmed(directory: Path) -> bool:
    """Flush a directory entry change and report whether it is known durable.

    True when the sync succeeded or the platform cannot sync a directory
    (the errnos fsync_directory treats the same way); False when the
    directory cannot be opened or the sync fails otherwise, which logs the
    same bounded warning fsync_directory logs. Nothing is raised. A caller
    that removes a file only once a rename is durable acts on True alone.
    """
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError as exc:
        _warn_unsynced_directory(directory, exc)
        return False
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno in _CANNOT_SYNC_A_DIRECTORY:
            return True
        _warn_unsynced_directory(directory, exc)
        return False
    finally:
        os.close(dir_fd)
    return True


def _warn_unsynced_directory(directory: Path, exc: OSError) -> None:
    key = str(directory)
    if key in _UNSYNCED_DIRECTORIES:
        return
    if len(_UNSYNCED_DIRECTORIES) >= _UNSYNCED_DIRECTORIES_MAX:
        _UNSYNCED_DIRECTORIES.clear()
    _UNSYNCED_DIRECTORIES.add(key)
    logger.warning(
        "Could not fsync directory %s, so a file renamed into it may not "
        "survive a power loss: %s",
        log_safe(key),
        exception_text(exc),
    )


def checked_storage_id(value: object, *, what: str) -> str:
    """Return value when it is an id a file store may name a file by.

    An id is 1 to 128 characters of A-Z, a-z, 0-9, underscore, dot and
    hyphen, and does not start with a dot, so it never names a hidden file,
    "." or "..", and two different ids never name one file (on a filesystem
    that ignores case, ids that differ only in case still share one).

    Raises:
        ConfigurationError: Naming the id and the alphabet, for anything
            else (an id that is not a str included).
    """
    if not exact_isinstance(value, str):
        raise ConfigurationError(f"{what} must be a str, not {type_name(value)}.")
    text = exact_str(value)
    if not _STORAGE_ID.fullmatch(text):
        raise ConfigurationError(
            f"{what} {json.dumps(text[:MAX_QUOTED_KEY_CHARS])} is outside the id "
            "alphabet: 1 to 128 characters of A-Z a-z 0-9 _ . - not starting "
            "with a dot (rename a stored file into the alphabet to load it)."
        )
    return text


def shown_file_names(names: Sequence[str]) -> str:
    """Render stored file names for one log line, a note or an event field.

    Each name is collapsed to one visible line (log_safe) and bounded to 255
    characters, so a name holding a newline never starts a second log line;
    the first 20 are joined with commas and the rest are counted.
    """
    shown = ", ".join(
        log_safe(name, _SHOWN_NAME_CHARS) for name in names[:_SHOWN_NAMES]
    )
    more = len(names) - _SHOWN_NAMES
    return f"{shown}, and {more} more" if more > 0 else shown


def is_storage_id(value: object) -> bool:
    """Whether value is an id checked_storage_id accepts; nothing is raised."""
    return exact_isinstance(value, str) and bool(
        _STORAGE_ID.fullmatch(exact_str(value))
    )


def write_text_atomic(
    path: str | Path, text: str, *, mode: int = 0o600, sync_directory: bool = True
) -> Path:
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

    sync_directory False skips the directory fsync, so the rename is not yet
    durable when this returns: the caller makes it durable with
    fsync_directory(path.parent). A writer that renames under a lock it
    shares with other processes passes False and syncs the directory after
    releasing the lock, so the lock is not held across the directory fsync.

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
            # The kept mode is set before any data is written, so the text
            # is never readable more widely than the file it replaces.
            if kept is not None:
                os.fchmod(handle.fileno(), kept)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # The write's own failure is the one that propagates.
            pass
        raise
    if sync_directory:
        fsync_directory(target.parent)
    return target
