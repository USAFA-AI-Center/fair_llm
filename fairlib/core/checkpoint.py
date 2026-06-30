"""Lightweight agent checkpoints anchored to message-history positions.

A checkpoint stores *where* in an agent's in-memory history to resume from, not a
copy of the messages themselves.  Rewinding is therefore a list truncation and is
safe to create often.  Crash recovery that needs message copies lives in the
session store, which is intentionally a separate concern.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Self
from uuid import uuid4

from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.checkpoint import AbstractCheckpoint

CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AgentCheckpoint(AbstractCheckpoint):
    """Versioned, JSON-serializable checkpoint for an agent instance."""

    history_length: int
    checkpoint_id: str = field(default_factory=lambda: uuid4().hex)
    version: int = CHECKPOINT_VERSION
    created_at: str = field(default_factory=_utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Write this checkpoint as stable JSON and return the path."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Load the current or an older checkpoint shape.

        Version 0 was the prototype shape used in demos: a bare position mapping
        of the form {"position": N}. The migration maps that position to
        history_length and stamps the current version while preserving metadata
        when present.
        """

        raw = dict(data)
        version = int(raw.get("version", 0))
        if version == 0:
            raw = {
                "version": CHECKPOINT_VERSION,
                "history_length": int(raw.get("history_length", raw.get("position", 0))),
                "checkpoint_id": str(raw.get("checkpoint_id", uuid4().hex)),
                "created_at": str(raw.get("created_at", _utc_now())),
                "metadata": dict(raw.get("metadata", {})),
            }
        elif version != CHECKPOINT_VERSION:
            raise ConfigurationError(f"Unsupported checkpoint version: {version}.")
        return cls(
            history_length=int(raw["history_length"]),
            checkpoint_id=str(raw.get("checkpoint_id", uuid4().hex)),
            version=int(raw.get("version", CHECKPOINT_VERSION)),
            created_at=str(raw.get("created_at", _utc_now())),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a checkpoint from disk."""

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["AgentCheckpoint", "CHECKPOINT_VERSION"]
