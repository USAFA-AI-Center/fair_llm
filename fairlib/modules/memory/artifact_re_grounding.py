# <NOT_REVIEWED>
# fairlib.modules.memory/artifact_re_grounding.py
"""
Concrete artifact re-grounders for post-compaction refresh.

PathArtifactReGrounder re-reads registered filesystem paths and returns
pinned user-role messages so SummarizingMemory can inject fresh ground truth
after a destructive compaction instead of trusting the summary alone. User role
keeps untrusted file bytes out of the system-prompt channel, and it is the
only role the message-role contract accepts for a message injected after the
conversation begins.

Paths are trusted configuration (caller-owned). When root= is set, resolved
paths outside that root are skipped. Reads are byte-capped before decode so
a huge file cannot DoS the agent process. File content is untrusted: the
bounded body is invisible-stripped and any compaction banner spelled inside
it is neutralized before it is framed, so a poisoned file can neither smuggle
a zero-width payload into a pinned message nor forge a framework boundary.
"""

from __future__ import annotations

import codecs
import os
from pathlib import Path
from typing import BinaryIO, Iterable, List, Optional, Sequence, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.limits import exception_text
from fairlib.core.log import get_logger
from fairlib.core.message import RE_GROUND_MARKER_KEY, Message
from fairlib.modules.memory._compaction_text import (
    RE_GROUND_BANNER_CLOSE,
    RE_GROUND_BANNER_OPEN_PREFIX,
    scrub_untrusted_body,
)

_logger = get_logger(__name__)

# Each end of a file over the byte cap reads four bytes per character, which
# holds that end's characters whole. This margin above that, split between the
# two ends, keeps the byte cap at max_chars * 4 + 64.
_EDGE_SLACK_BYTES = 32


def _decode_whole_chars(data: bytes) -> str:
    """data decoded as UTF-8, less a character cut short at its end.

    Invalid UTF-8 anywhere else raises UnicodeDecodeError.
    """
    return codecs.getincrementaldecoder("utf-8")().decode(data, final=False)


class PathArtifactReGrounder(AbstractArtifactReGrounder):
    """
    Re-reads registered paths and returns one pinned user message per file.

    Routine IO failures (missing file, permission denied, decode errors,
    path-outside-root) are logged and skipped; they must not abort compaction.
    Only the paths that successfully refresh appear in the returned sequence.

    Args:
        paths: Files to re-read after compaction (trusted config, not model
            output). Relative paths resolve against root when root is set,
            otherwise against the process cwd.
        max_chars_per_file: Max characters kept in the injected body; a
            longer file keeps its head and its tail around a marker naming
            the bytes left out, [truncated N bytes]. A file over the byte cap
            (four bytes per character plus a margin) is read at its two ends
            only, and its count comes from the file's size.
        root: Optional confinement root. When set, resolved paths must stay
            under this directory or the path is skipped.
    """

    def __init__(
        self,
        paths: Iterable[Union[str, Path]],
        *,
        max_chars_per_file: Optional[int] = None,
        root: Optional[Union[str, Path]] = None,
    ) -> None:
        from fairlib.core.config import resolve_setting

        max_chars = int(
            resolve_setting(
                max_chars_per_file, "limits", "memory", "max_artifact_chars"
            )
            or 0
        )
        if max_chars < 0:
            raise ConfigurationError("max_chars_per_file must be >= 0 (0 = unlimited)")
        self._root: Optional[Path] = Path(root).resolve() if root is not None else None
        self._paths: List[Path] = [Path(p) for p in paths]
        self._max_chars = max_chars
        # Byte cap slightly above the char budget (UTF-8 worst case is 4 bytes
        # per char); a file over it is read at its head and its tail only, and
        # a file under it is cut to max_chars after decoding. 0 reads the
        # whole file.
        self._max_bytes = max_chars * 4 + 2 * _EDGE_SLACK_BYTES if max_chars else 0

    def _resolve(self, path: Path) -> Optional[Path]:
        """Resolve path; enforce optional root confinement."""
        try:
            if self._root is not None and not path.is_absolute():
                resolved = (self._root / path).resolve()
            else:
                resolved = path.resolve()
        except OSError as exc:
            _logger.warning(
                "Artifact re-ground skipped for %s (resolve): %s",
                path,
                exception_text(exc),
            )
            return None
        if self._root is not None:
            try:
                resolved.relative_to(self._root)
            except ValueError:
                _logger.warning(
                    "Artifact re-ground skipped for %s: outside root %s",
                    path.name,
                    self._root,
                )
                return None
        return resolved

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
        return f"{head}...[truncated {omitted} bytes]...{tail}"

    def refresh(self) -> Sequence[Message]:
        refreshed: List[Message] = []
        for path in self._paths:
            resolved = self._resolve(path)
            if resolved is None:
                continue
            try:
                with resolved.open("rb") as fh:
                    raw_bytes = fh.read(self._max_bytes + 1 if self._max_bytes else -1)
                    over_cap = (
                        bool(self._max_bytes) and len(raw_bytes) > self._max_bytes
                    )
                    body = (
                        self._read_over_cap(fh, raw_bytes)
                        if over_cap
                        else raw_bytes.decode("utf-8")
                    )
            except OSError as exc:
                _logger.warning(
                    "Artifact re-ground skipped for %s: %s",
                    path.name,
                    exception_text(exc),
                )
                continue
            except UnicodeDecodeError as exc:
                _logger.warning(
                    "Artifact re-ground skipped for %s (decode): %s",
                    path.name,
                    exception_text(exc),
                )
                continue
            if not over_cap and self._max_chars and len(body) > self._max_chars:
                head_chars = self._max_chars // 2
                tail_chars = self._max_chars - head_chars
                head = body[:head_chars]
                tail = body[-tail_chars:] if tail_chars else ""
                omitted = (
                    len(raw_bytes)
                    - len(head.encode("utf-8"))
                    - len(tail.encode("utf-8"))
                )
                body = f"{head}...[truncated {omitted} bytes]...{tail}"
            # The body is already bounded by the byte and char caps above, so
            # the invisible-strip scan is bounded too. Banner neutralization
            # runs after the strip so a zero-width-split banner is caught.
            body = scrub_untrusted_body(body)
            display = path.name
            refreshed.append(
                Message(
                    role="user",
                    content=(
                        f"{RE_GROUND_BANNER_OPEN_PREFIX} (untrusted file content): {display} ---\n"
                        f"{body}\n"
                        f"{RE_GROUND_BANNER_CLOSE}"
                    ),
                    importance="pinned",
                    metadata={RE_GROUND_MARKER_KEY: True},
                )
            )
        return refreshed
