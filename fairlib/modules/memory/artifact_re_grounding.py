# fairlib.modules.memory/artifact_re_grounding.py
"""
Concrete artifact re-grounders for post-compaction refresh.

PathArtifactReGrounder re-reads registered filesystem paths and returns
pinned user messages so SummarizingMemory can inject fresh ground truth
after a destructive compaction instead of trusting the summary alone.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Sequence, Union

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.memory import AbstractArtifactReGrounder
from fairlib.core.message import Message

_logger = logging.getLogger(__name__)

# Default per-file character budget for the re-injected message body. Large
# artifacts are truncated with an ASCII marker so compaction cannot blow
# the context window with a single file read.
_DEFAULT_MAX_CHARS = 8000


class PathArtifactReGrounder(AbstractArtifactReGrounder):
    """
    Re-reads registered paths and returns one pinned user message per file.

    Routine IO failures (missing file, permission denied, decode errors)
    are logged and skipped; they must not abort compaction. Only the
    paths that successfully refresh appear in the returned sequence.
    """

    def __init__(
        self,
        paths: Iterable[Union[str, Path]],
        *,
        max_chars_per_file: int = _DEFAULT_MAX_CHARS,
    ) -> None:
        if max_chars_per_file < 1:
            raise ConfigurationError("max_chars_per_file must be >= 1")
        self._paths: List[Path] = [Path(p) for p in paths]
        self._max_chars = max_chars_per_file

    def refresh(self) -> Sequence[Message]:
        refreshed: List[Message] = []
        for path in self._paths:
            try:
                raw = path.read_text(encoding="utf-8")
            except OSError as exc:
                _logger.warning(
                    "Artifact re-ground skipped for %s: %s",
                    path,
                    exc,
                )
                continue
            except UnicodeDecodeError as exc:
                _logger.warning(
                    "Artifact re-ground skipped for %s (decode): %s",
                    path,
                    exc,
                )
                continue
            body = raw
            if len(body) > self._max_chars:
                head = self._max_chars // 2
                tail = self._max_chars - head
                omitted = len(body) - self._max_chars
                body = (
                    f"{body[:head]}"
                    f"...[truncated {omitted} chars]..."
                    f"{body[-tail:]}"
                )
            refreshed.append(
                Message(
                    role="user",
                    content=(
                        f"--- Re-grounded artifact: {path} ---\n"
                        f"{body}\n"
                        f"--- End re-grounded artifact ---"
                    ),
                    importance="pinned",
                )
            )
        return refreshed
