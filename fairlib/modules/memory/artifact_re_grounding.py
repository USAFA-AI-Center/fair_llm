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

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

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
        max_chars_per_file: Max characters kept in the injected body
            (head+tail when truncated).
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
        # per char); the decoded string is cut to max_chars afterwards. 0 reads
        # the whole file.
        self._max_bytes = max_chars * 4 + 64 if max_chars else 0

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

    def refresh(self) -> Sequence[Message]:
        refreshed: List[Message] = []
        for path in self._paths:
            resolved = self._resolve(path)
            if resolved is None:
                continue
            try:
                with resolved.open("rb") as fh:
                    raw_bytes = fh.read(self._max_bytes + 1 if self._max_bytes else -1)
            except OSError as exc:
                _logger.warning(
                    "Artifact re-ground skipped for %s: %s",
                    path.name,
                    exception_text(exc),
                )
                continue
            truncated_on_read = (
                bool(self._max_bytes) and len(raw_bytes) > self._max_bytes
            )
            if truncated_on_read:
                raw_bytes = raw_bytes[: self._max_bytes]
                # Back up to the last valid UTF-8 start byte so a cut mid-character
                # degrades to truncated text instead of skipping the whole file.
                while raw_bytes:
                    try:
                        raw_bytes.decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        raw_bytes = raw_bytes[:-1]
                body = raw_bytes.decode("utf-8", errors="ignore")
            else:
                try:
                    body = raw_bytes.decode("utf-8")
                except UnicodeDecodeError as exc:
                    _logger.warning(
                        "Artifact re-ground skipped for %s (decode): %s",
                        path.name,
                        exception_text(exc),
                    )
                    continue
            if truncated_on_read or (self._max_chars and len(body) > self._max_chars):
                if truncated_on_read:
                    # Read was byte-capped; keep the head and mark the cut at the end.
                    keep = min(self._max_chars, len(body))
                    omitted = max(1, len(body) - keep) if len(body) > keep else 1
                    body = f"{body[:keep]}...[truncated {omitted}+ chars]..."
                else:
                    keep = min(self._max_chars, len(body))
                    head = keep // 2
                    tail = keep - head
                    omitted = max(0, len(body) - keep)
                    body = (
                        f"{body[:head]}"
                        f"...[truncated {omitted}+ chars]..."
                        f"{body[-tail:] if tail else ''}"
                    )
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
