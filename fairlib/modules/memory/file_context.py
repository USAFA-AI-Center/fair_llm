# <REVIEWED_APPROVED>
# fairlib/modules/memory/file_context.py
"""A context provider that reads named files afresh for every model request.

Paths are trusted configuration, the caller's, never model output. With root
set, a path that resolves outside it is refused, and a path that is not a
regular file is refused before it is read. Reads are byte-capped
before they are decoded, so a huge file cannot exhaust the agent process,
and they run off the event loop. File content is untrusted: the bounded body
is stripped of invisible characters and any compaction banner spelled
inside it is neutralized before it is framed, so a poisoned file can
neither smuggle a zero-width payload into the request nor forge a framework
boundary.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import stat
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.context_provider import ContextProvider
from fairlib.core.limits import exact_isinstance, type_name
from fairlib.core.message import Message
from fairlib.modules.memory._compaction_text import (
    FILE_BANNER_CLOSE,
    FILE_BANNER_OPEN_PREFIX,
    cut_marker,
    scrub_untrusted_body,
)

if TYPE_CHECKING:
    from fairlib.core.session_log import TranscriptView

# Each end of a file over the byte cap reads four bytes per character, which
# holds that end's characters whole. This margin above that, split between the
# two ends, keeps the byte cap at max_chars * 4 + 64.
_EDGE_SLACK_BYTES = 32

# A pipe opened without O_NONBLOCK waits for a writer; with it, the open
# returns at once and the descriptor's type is checked before any read.
# O_BINARY keeps a Windows read byte for byte.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def _decode_whole_chars(data: bytes) -> str:
    """data decoded as UTF-8, less a character cut short at its end.

    Invalid UTF-8 anywhere else raises UnicodeDecodeError.
    """
    return codecs.getincrementaldecoder("utf-8")().decode(data, final=False)


class FileContextProvider(ContextProvider):
    """Answers one user message per file, each read as it stands at the request.

    Each message frames the file's name and its bounded, cleaned body
    between banners that mark it as untrusted file content. A file it cannot
    open or decode as UTF-8 fails the request: the OSError or
    UnicodeDecodeError propagates, and an agent raises it as
    ContextProviderError naming this provider. A path that resolves outside
    root, or that is not a regular file (a pipe, a device or a directory),
    raises ConfigurationError before anything is read.

    Args:
        paths: The files to read, in the order their messages go. A relative
            path resolves against root when root is set, otherwise against
            the process's working directory.
        max_chars_per_file: The characters kept of a file's body; a longer
            file keeps its head and its tail around the marker
            ...[N bytes not shown]..., which names the bytes left out. A
            file over the byte cap (four bytes per character plus a margin)
            is read at its two ends only, and its count comes from the
            file's size. None reads
            limits.memory.max_file_chars; 0 keeps the whole file.
        root: The directory every path must resolve under, when set.
        id: The provider's name on its events and its errors.

    Raises:
        ConfigurationError: When paths is a single path, the cap is
            negative, or id is not a non-empty str.
    """

    def __init__(
        self,
        paths: Iterable[Union[str, Path]],
        *,
        max_chars_per_file: Optional[int] = None,
        root: Optional[Union[str, Path]] = None,
        id: str = "files",
    ) -> None:
        from fairlib.core.config import resolve_setting

        if exact_isinstance(paths, (str, bytes, Path)):
            raise ConfigurationError(
                "FileContextProvider takes a list of paths; got one "
                f"{type_name(paths)}."
            )
        if not exact_isinstance(id, str) or not id:
            raise ConfigurationError(
                f"FileContextProvider's id must be a non-empty str; got {type_name(id)}."
            )
        max_chars = int(
            resolve_setting(max_chars_per_file, "limits", "memory", "max_file_chars")
            or 0
        )
        if max_chars < 0:
            raise ConfigurationError("max_chars_per_file must be >= 0 (0 = unlimited)")
        self._id = id
        self._root: Optional[Path] = Path(root).resolve() if root is not None else None
        self._paths: Tuple[Path, ...] = tuple(Path(p) for p in paths)
        self._max_chars = max_chars
        # Byte cap slightly above the char budget (UTF-8 worst case is 4 bytes
        # per char); a file over it is read at its head and its tail only, and
        # a file under it is cut to max_chars after decoding. 0 reads the
        # whole file.
        self._max_bytes = max_chars * 4 + 2 * _EDGE_SLACK_BYTES if max_chars else 0

    @property
    def id(self) -> str:
        """The name given at construction, "files" by default."""
        return self._id

    async def provide(
        self, view: TranscriptView, request: Optional[Message]
    ) -> Sequence[Message]:
        """Read every file off the event loop and answer one message for each."""
        return await asyncio.to_thread(self._read_all)

    def _read_all(self) -> List[Message]:
        """One framed message per path, in order."""
        messages: List[Message] = []
        for path in self._paths:
            body = scrub_untrusted_body(self._read(self._resolve(path)))
            messages.append(
                Message.user(
                    f"{FILE_BANNER_OPEN_PREFIX} {path.name} ---\n"
                    f"{body}\n"
                    f"{FILE_BANNER_CLOSE}"
                )
            )
        return messages

    def _resolve(self, path: Path) -> Path:
        """path resolved, under root when root is set.

        Raises:
            ConfigurationError: When path resolves outside root.
        """
        if self._root is None:
            return path.resolve()
        resolved = (self._root / path).resolve()
        if not resolved.is_relative_to(self._root):
            raise ConfigurationError(
                f"FileContextProvider '{self._id}' reads under {self._root}; "
                f"{path.name} resolves outside it."
            )
        return resolved

    def _read(self, resolved: Path) -> str:
        """The file's body within the caps, its cut marked.

        The path is opened without blocking and the opened descriptor, not
        the path, must be a regular file, so a pipe, a device or a directory
        is refused before anything is read and nothing can be swapped in
        between a check and the open.

        Raises:
            ConfigurationError: When the path is not a regular file.
        """
        fd = os.open(resolved, _OPEN_FLAGS)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ConfigurationError(
                    f"FileContextProvider '{self._id}' reads regular files; "
                    f"{resolved.name} is not a regular file."
                )
            fh = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            raw_bytes = fh.read(self._max_bytes + 1 if self._max_bytes else -1)
            if self._max_bytes and len(raw_bytes) > self._max_bytes:
                return self._read_over_cap(fh, raw_bytes)
        body = raw_bytes.decode("utf-8")
        if not self._max_chars or len(body) <= self._max_chars:
            return body
        head_chars = self._max_chars // 2
        tail_chars = self._max_chars - head_chars
        head = body[:head_chars]
        tail = body[-tail_chars:] if tail_chars else ""
        omitted = len(raw_bytes) - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
        return head + cut_marker(omitted, "bytes") + tail

    def _read_over_cap(self, fh: BinaryIO, head_bytes: bytes) -> str:
        """The head and tail of a file larger than the byte cap, with the cut marked.

        head_bytes is the bounded read of the file's start. The tail is read
        after a seek, so the read stays bounded however large the file is. The
        marker names the bytes left out, measured from the file's size. A
        character cut where the head read stops or where the tail read starts
        is dropped whole. A body that is not UTF-8, a file that ends inside a
        character among them, raises UnicodeDecodeError.
        """
        head_chars = self._max_chars // 2
        tail_chars = self._max_chars - head_chars
        head_budget = head_chars * 4 + _EDGE_SLACK_BYTES
        tail_budget = tail_chars * 4 + _EDGE_SLACK_BYTES
        size = max(os.fstat(fh.fileno()).st_size, len(head_bytes))
        fh.seek(max(size - tail_budget, head_budget))
        tail_bytes = fh.read(tail_budget)
        # A tail that starts inside a character drops its continuation bytes.
        skip = 0
        while skip < min(3, len(tail_bytes)) and tail_bytes[skip] & 0xC0 == 0x80:
            skip += 1
        head = _decode_whole_chars(head_bytes[:head_budget])[:head_chars]
        tail = tail_bytes[skip:].decode("utf-8")
        tail = tail[-tail_chars:] if tail_chars else ""
        omitted = size - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
        return head + cut_marker(omitted, "bytes") + tail
